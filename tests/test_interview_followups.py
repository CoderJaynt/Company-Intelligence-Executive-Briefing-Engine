"""Unit tests for Step 3 follow-up fixes (input hygiene, clarification, quality rules, grounding, housekeeping)."""

from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from app.config import Settings
from app.db import create_db_engine, init_db
from app.interview.areas import ALL_AREA_KEYS, COVERAGE_AREAS
from app.interview.engine import InterviewEngine
from app.interview.similarity import find_ungrounded_claims, is_non_informative_answer, is_skip_command
from app.llm.client import LLMClient
from app.models import (
    Company,
    Document,
    FounderFact,
    InterviewQA,
    InterviewSession,
    ProfileFact,
    ProfileRevision,
    ResearchRun,
)
from app.research.pipeline import _ensure_company
from scripts.delete_company import delete_company_records
from scripts.run_interview import COMMAND_HELP, _print_coverage, _print_history, _print_question


def _make_db(tmp_path: Path):
    db_path = tmp_path / "followup_test.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    session_factory = init_db(engine)
    return engine, session_factory


def _seed_profile(session, name: str = "MeetUniversity", url: str = "https://www.meetuniversity.com"):
    comp = Company(name=name, website_url=url, domain="meetuniversity.com")
    session.add(comp)
    session.flush()
    facts = [
        ProfileFact(
            company_id=comp.id,
            field="business_overview",
            value="Meet University was founded by an Ivy League alumnus to provide technology-driven guidance for students in India.",
            status="verified",
            source_url=f"{url}/about",
            evidence_snippet="Ivy League alumnus to provide technology-driven guidance",
        ),
        ProfileFact(
            company_id=comp.id,
            field="key_unknowns_to_ask_founder",
            value="Fee structure and university partnerships.",
            status="unknown",
        ),
    ]
    for pf in facts:
        session.add(pf)
    session.commit()
    return comp, facts


class FakeCompletions:
    def __init__(self, handler: Callable[[list[dict[str, str]], int], str]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        idx = len(self.calls)
        self.calls.append(kwargs)
        content = self._handler(kwargs["messages"], idx)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=None,
        )


def _make_llm(session_factory, handler, min_words: int = 4):
    completions = FakeCompletions(handler)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    settings = Settings(
        gemini_api_key="test-key",
        llm_max_input_chars=24000,
        interview_min_answer_words=min_words,
    )
    client = LLMClient(
        settings=settings,
        session_factory=session_factory,
        gemini_client=fake,
        sleep_fn=lambda _: None,
        max_api_retries=0,
        max_validation_retries=1,
    )
    return client, completions, settings


def _plan_json() -> str:
    return json.dumps(
        {
            "area_plans": [
                {
                    "area": a.key,
                    "focus_angle": f"Understand {a.label} for this business.",
                    "website_known_summary": "Partial coverage.",
                }
                for a in COVERAGE_AREAS
            ],
            "recommended_order": list(ALL_AREA_KEYS),
        }
    )


def _target_area(user_msg: str) -> str:
    for line in user_msg.splitlines():
        if line.startswith("TARGET_AREA:") or line.startswith("NEXT_TARGET_AREA:"):
            return line.split(":", 1)[1].strip().split(" ", 1)[0].strip()
    return ALL_AREA_KEYS[0]


@pytest.mark.parametrize("phrase", ["skip", "/skip", "PASS", "  skip this ", "Skip It"])
def test_skip_phrases_trigger_skip_and_unknown_slash_rejected(tmp_path: Path, phrase: str) -> None:
    assert is_skip_command(phrase) is True
    _, session_factory = _make_db(tmp_path)

    def handler(messages, idx):
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        area = _target_area(messages[-1]["content"])
        return json.dumps(
            {
                "question_text": f"What drives your {area.replace('_', ' ')} strategy?",
                "why_we_ask": "Understanding your strategy helps build an accurate profile.",
                "example_answer": "Illustrative example (not real data): We focus on advisory retainers.",
                "target_area": area,
                "grounding_fact_ids": [],
                "is_followup": False,
            }
        )

    with session_factory() as session:
        comp, _ = _seed_profile(session)
        llm, completions, settings = _make_llm(session_factory, handler)
        engine = InterviewEngine(session=session, llm_client=llm, settings=settings)
        engine.start_session(comp.id)
        engine.get_current_question()

        # Unknown slash command must raise and never be saved as an answer.
        with pytest.raises(ValueError, match="Unknown command"):
            engine.submit_answer("/foobar")
        assert session.query(InterviewQA).filter_by(status="answered").count() == 0

        calls_before = len(completions.calls)
        res = engine.submit_answer(phrase)
        assert len(completions.calls) == calls_before + 1  # Only Q2 gen, no extraction call
        assert res["state"]["area_status"]["business_lines_revenue"] == "skipped"
        assert res["question"]["target_area"] == "top_customer_segments"


@pytest.mark.parametrize("bad_input", ["idk", "not sure", "i know", "yes", "no", "ok", "later", "n/a", "too short"])
def test_non_informative_answers_return_needs_clarification_without_llm_or_budget(
    tmp_path: Path, bad_input: str
) -> None:
    _, session_factory = _make_db(tmp_path)

    def handler(messages, idx):
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        area = _target_area(messages[-1]["content"])
        return json.dumps(
            {
                "question_text": f"How does your {area.replace('_', ' ')} model work?",
                "why_we_ask": "Understanding your revenue model clarifies key priorities.",
                "example_answer": "Illustrative example (not real data): We charge flat advisory fees.",
                "target_area": area,
                "grounding_fact_ids": [],
                "is_followup": False,
            }
        )

    with session_factory() as session:
        comp, _ = _seed_profile(session)
        llm, completions, settings = _make_llm(session_factory, handler, min_words=4)
        engine = InterviewEngine(session=session, llm_client=llm, settings=settings)
        engine.start_session(comp.id)
        q1 = engine.get_current_question()

        calls_before = len(completions.calls)
        res = engine.submit_answer(bad_input)
        assert res["needs_clarification"] is True
        assert res["completed"] is False
        assert res["question"]["id"] == q1["id"]
        assert len(completions.calls) == calls_before  # No LLM call
        assert res["state"]["questions_asked"] == 1
        assert res["state"]["questions_answered"] == 0

        # Option (c): submit as is -> saves answer, marks is_vague=True, leaves area uncovered!
        res_force = engine.submit_answer(bad_input, force_submit=True)
        q1_row = session.query(InterviewQA).filter_by(id=q1["id"]).one()
        assert q1_row.status == "answered"
        assert q1_row.is_vague is True
        assert q1_row.answer_text == bad_input
        assert res_force["state"]["area_status"]["business_lines_revenue"] == "uncovered"
        assert res_force["question"]["target_area"] == "top_customer_segments"

        # All 4 status counts always sum to question_limit (10).
        st = res_force["state"]
        assert (
            st["covered_count"]
            + st["partially_covered_count"]
            + st["skipped_count"]
            + st["uncovered_count"]
            == st["question_limit"]
        )


def test_min_answer_words_setting_and_no_covered_without_verified_fact(tmp_path: Path) -> None:
    _, session_factory = _make_db(tmp_path)

    def handler(messages, idx):
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        if "TASK A" not in messages[0]["content"]:
            area = _target_area(messages[-1]["content"])
            return json.dumps(
                {
                    "question_text": f"What defines your {area.replace('_', ' ')}?",
                    "why_we_ask": "Understanding your operations helps tailor your profile.",
                    "example_answer": "Illustrative example (not real data): We focus on advisory packages.",
                    "target_area": area,
                    "grounding_fact_ids": [],
                    "is_followup": False,
                }
            )
        # LLM returns is_vague=False but 0 verified facts -> area must NOT become 'covered'!
        return json.dumps(
            {
                "extraction": {"facts": [], "areas_covered": ["business_lines_revenue"], "is_vague": False, "conflicts": []},
                "next_question": {
                    "question_text": "Which student segments drive most enrollments?",
                    "why_we_ask": "Knowing your core audience shapes market analysis.",
                    "example_answer": "Illustrative example (not real data): Mostly postgraduate applicants.",
                    "target_area": "top_customer_segments",
                    "grounding_fact_ids": [],
                    "is_followup": False,
                },
            }
        )

    with session_factory() as session:
        comp, _ = _seed_profile(session)
        llm, _, settings = _make_llm(session_factory, handler, min_words=2)
        engine = InterviewEngine(session=session, llm_client=llm, settings=settings)
        engine.start_session(comp.id)
        engine.get_current_question()

        # 2 words passes when min_words=2 and not a filler
        res = engine.submit_answer("Advisory fees")
        assert res["needs_clarification"] is False
        assert res["state"]["area_status"]["business_lines_revenue"] != "covered"


def test_question_quality_rules_reject_bad_why_length_double_question_and_example_claims(
    tmp_path: Path,
) -> None:
    _, session_factory = _make_db(tmp_path)
    attempt = {"n": 0}

    def handler(messages, idx):
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        attempt["n"] += 1
        if attempt["n"] == 1:
            # Violates why_we_ask ("the founder", "previous answer"), >40 words, 2 '?', and example_answer with 40% + HubSpot!
            return json.dumps(
                {
                    "question_text": (
                        "What are all of the core revenue streams across your counseling and test prep divisions "
                        "and how do those profit margins compare year over year across every single region and "
                        "partner segment you serve today and what major operational changes do you expect soon? And why?"
                    ),
                    "why_we_ask": "The founder gave a previous answer that was too vague to analyze.",
                    "example_answer": "We earn 40% from HubSpot referrals.",
                    "target_area": "business_lines_revenue",
                    "grounding_fact_ids": [],
                    "is_followup": False,
                }
            )
        return json.dumps(
            {
                "question_text": "How is your revenue divided between counseling packages and test prep?",
                "why_we_ask": "Understanding your revenue mix clarifies which business lines drive growth.",
                "example_answer": "Most of our revenue comes from counseling packages alongside seasonal test prep.",
                "target_area": "business_lines_revenue",
                "grounding_fact_ids": [],
                "is_followup": False,
            }
        )

    with session_factory() as session:
        comp, _ = _seed_profile(session)
        llm, completions, settings = _make_llm(session_factory, handler)
        engine = InterviewEngine(session=session, llm_client=llm, settings=settings)
        engine.start_session(comp.id)
        q1 = engine.get_current_question()

        assert "How is your revenue divided" in q1["question_text"]
        assert q1["example_answer"].startswith("Illustrative example (not real data):")
        # Check regeneration feedback caught all 4 violations
        regen_prompt = completions.calls[2]["messages"][-1]["content"]
        assert "exceeding the maximum of 40 words" in regen_prompt
        assert "question marks" in regen_prompt
        assert "mentions 'the founder'" in regen_prompt
        assert "example_answer contains ungrounded" in regen_prompt


def test_grounding_validator_handles_ivy_leagues_hyphenated_words_and_invented_company(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    corpus = "Meet University was founded by an Ivy League alumnus to provide technology-driven guidance."

    # 1. "Ivy League's", "League", and lowercase hyphenated "technology-driven" / "cost-saving" must PASS.
    clean_q = "How does Ivy League's coaching compare with other League programs in technology-driven cost-saving guidance?"
    assert find_ungrounded_claims(clean_q, allowed_corpus=corpus, company_name="MeetUniversity") == []

    # 2. Genuinely invented company name must be REJECTED with exact offending token.
    bad_q = "How do you compete against CrimsonPrepAcademy in India?"
    flagged = find_ungrounded_claims(bad_q, allowed_corpus=corpus, company_name="MeetUniversity")
    assert any("CrimsonPrepAcademy" in item for item in flagged)

    # Verify full engine regeneration feedback & INFO log include exact offending token.
    _, session_factory = _make_db(tmp_path)
    attempt = {"n": 0}

    def handler(messages, idx):
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        attempt["n"] += 1
        if attempt["n"] == 1:
            return json.dumps(
                {
                    "question_text": "How does Ivy League's positioning compare against CrimsonPrepAcademy?",
                    "why_we_ask": "Understanding your competitive position helps benchmark your strengths.",
                    "example_answer": "Families choose us for personalized mentor guidance.",
                    "target_area": "business_lines_revenue",
                    "grounding_fact_ids": [],
                    "is_followup": False,
                }
            )
        return json.dumps(
            {
                "question_text": "How does Ivy League's mentoring program fit into your core revenue model?",
                "why_we_ask": "Understanding your mentoring revenue helps clarify key business lines.",
                "example_answer": "Mentoring packages account for our primary recurring revenue.",
                "target_area": "business_lines_revenue",
                "grounding_fact_ids": [],
                "is_followup": False,
            }
        )

    with session_factory() as session:
        comp, _ = _seed_profile(session)
        llm, completions, settings = _make_llm(session_factory, handler)
        engine = InterviewEngine(session=session, llm_client=llm, settings=settings)
        engine.start_session(comp.id)
        q1 = engine.get_current_question()

        assert "Ivy League's mentoring program" in q1["question_text"]
        regen_prompt = completions.calls[2]["messages"][-1]["content"]
        assert "CrimsonPrepAcademy" in regen_prompt
        assert "ungrounded entity 'Ivy'" not in regen_prompt
        assert "ungrounded entity 'League'" not in regen_prompt
        assert any(
            rec.levelno == logging.INFO and "CrimsonPrepAcademy" in rec.message
            for rec in caplog.records
        )


def test_history_and_cli_progress_formatting(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, session_factory = _make_db(tmp_path)

    def handler(messages, idx):
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        area = _target_area(messages[-1]["content"])
        return json.dumps(
            {
                "question_text": f"What drives your {area.replace('_', ' ')}?",
                "why_we_ask": "Understanding your priorities sharpens the company profile.",
                "example_answer": "We focus on core advisory packages.",
                "target_area": area,
                "grounding_fact_ids": [],
                "is_followup": False,
            }
        )

    with session_factory() as session:
        comp, _ = _seed_profile(session)
        llm, _, settings = _make_llm(session_factory, handler)
        engine = InterviewEngine(session=session, llm_client=llm, settings=settings)
        engine.start_session(comp.id)
        q1 = engine.get_current_question()
        engine.skip_current_question()

        history = engine.get_qa_history()
        assert len(history) == 2
        assert history[0]["id"] == q1["id"]
        assert history[0]["status"] == "skipped"

        state = engine.get_state()
        _print_coverage(state)
        _print_history(history)
        _print_question(engine.get_current_question(), state)
        captured = capsys.readouterr().out
        assert "covered=" in captured
        assert "partially_covered=" in captured
        assert "skipped=" in captured
        assert "uncovered=" in captured
        assert f"qa_id={q1['id']}" in captured
        assert "/history" in COMMAND_HELP


def test_delete_company_dry_run_and_confirm_and_duplicate_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    _, session_factory = _make_db(tmp_path)

    with session_factory() as session:
        comp, _ = _seed_profile(session)
        # Add rows in every child table
        session.add(
            Document(
                company_id=comp.id,
                url="https://www.meetuniversity.com/about",
                title="About",
                text="About text",
                content_hash="abc",
                status="ok",
                source_type="company_site",
            )
        )
        session.add(ResearchRun(company_id=comp.id, status="completed", pages_fetched=1))
        iv_sess = InterviewSession(company_id=comp.id, status="in_progress", question_limit=10, plan_json={})
        session.add(iv_sess)
        session.flush()
        qa = InterviewQA(
            session_id=iv_sess.id,
            order_index=1,
            question_text="Q1?",
            why_we_ask="Why?",
            example_answer="Example",
            target_area="business_lines_revenue",
            status="answered",
            answer_text="Advisory services.",
        )
        session.add(qa)
        session.flush()
        session.add(
            FounderFact(
                company_id=comp.id,
                session_id=iv_sess.id,
                qa_id=qa.id,
                category="business_line",
                value="Advisory",
                supporting_quote="Advisory services",
            )
        )
        session.add(
            ProfileRevision(
                company_id=comp.id,
                entity_type="interview_answer",
                entity_id=qa.id,
                field="answer_text",
                old_value="Old",
                new_value="Advisory services.",
            )
        )
        session.commit()

        # Test duplicate warnings in _ensure_company
        _ensure_company(session, "MeetUniversity Alias", "https://www.meetuniversity.com")
        _ensure_company(session, "MeetUniversity", "https://otherdomain.example.com")
        warn_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert any("already exists" in m and "domain" in m for m in warn_msgs)
        assert any("different domain" in m for m in warn_msgs)

        # Dry run must keep everything intact
        comp_id = comp.id
        dry_counts = delete_company_records(session, comp_id, dry_run=True)
        assert dry_counts["documents"] == 1
        assert dry_counts["founder_facts"] == 1
        assert session.query(Company).filter_by(id=comp_id).count() == 1

        # Confirm deletion removes company and all related rows
        del_counts = delete_company_records(session, comp_id, dry_run=False)
        assert del_counts["interview_qa"] == 1
        assert session.query(Company).filter_by(id=comp_id).count() == 0
        assert session.query(Document).filter_by(company_id=comp_id).count() == 0
        assert session.query(ProfileFact).filter_by(company_id=comp_id).count() == 0
        assert session.query(ResearchRun).filter_by(company_id=comp_id).count() == 0
        assert session.query(InterviewSession).filter_by(company_id=comp_id).count() == 0
        assert session.query(FounderFact).filter_by(company_id=comp_id).count() == 0
        assert session.query(ProfileRevision).filter_by(company_id=comp_id).count() == 0
