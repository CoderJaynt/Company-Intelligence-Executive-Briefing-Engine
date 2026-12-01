"""Tests for LLM fallback models, wait caps, Groq last resort, latency logs, outage recovery, copied examples, and why_we_ask rules."""

from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest
from pydantic import BaseModel
from sqlalchemy import inspect, text

from app.config import Settings
from app.db import create_db_engine, init_db
from app.interview.areas import ALL_AREA_KEYS, COVERAGE_AREAS
from app.interview.engine import InterviewEngine, InterviewTemporarilyUnavailable
from app.interview.similarity import validate_why_we_ask
from app.llm.client import LLMClient, LLMRateLimitError
from app.models import Company, FounderFact, InterviewQA, InterviewSession, ProfileFact
from scripts.run_interview import _recover_from_outage


class _TinySchema(BaseModel):
    ok: bool


class _HttpStatusError(Exception):
    def __init__(self, status_code: int, message: str = "error", retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        headers = {"retry-after": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


def _make_db(tmp_path: Path):
    db_path = tmp_path / "resilience.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    session_factory = init_db(engine)
    return engine, session_factory


def _seed_profile(session, name: str = "MeetUniversity", url: str = "https://www.meetuniversity.com"):
    comp = Company(name=name, website_url=url, domain="meetuniversity.com")
    session.add(comp)
    session.flush()
    pf = ProfileFact(
        company_id=comp.id,
        field="business_overview",
        value="Meet University offers technology-driven study abroad guidance for students in India.",
        status="verified",
        source_url=f"{url}/about",
        evidence_snippet="technology-driven study abroad guidance",
    )
    session.add(pf)
    session.commit()
    return comp, [pf]


def _plan_json() -> str:
    return json.dumps(
        {
            "area_plans": [
                {
                    "area": a.key,
                    "focus_angle": f"Understand {a.label} for this company.",
                    "website_known_summary": "Partial.",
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


class _ModelTrackingCompletions:
    def __init__(self, handler: Callable[[str, list[dict[str, str]], int], str]) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        idx = len(self.calls)
        self.calls.append(kwargs)
        content = self._handler(kwargs["model"], kwargs["messages"], idx)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


# ---------------------------------------------------------------------------
# 1. Fallback models, 503 switch after 2 attempts, 429 vs 503, wait cap, Groq
# ---------------------------------------------------------------------------


def test_503_switches_after_2_attempts_then_falls_back_to_groq_and_logs_latency(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    _, session_factory = _make_db(tmp_path)

    def gemini_handler(model: str, messages: list[dict[str, str]], idx: int) -> str:
        # Both primary and fallback Gemini models fail with 503 overload
        raise _HttpStatusError(503, f"503 UNAVAILABLE on {model}")

    def groq_handler(model: str, messages: list[dict[str, str]], idx: int) -> str:
        return '{"ok": true}'

    gemini_comp = _ModelTrackingCompletions(gemini_handler)
    groq_comp = _ModelTrackingCompletions(groq_handler)
    sleeps: list[float] = []

    client = LLMClient(
        settings=Settings(
            gemini_api_key="test-key",
            gemini_model_main="gemini-primary",
            llm_model_fallbacks="gemini-backup-1",
            groq_api_key="groq-test-key",
            groq_model_main="llama-backup",
            llm_max_total_wait_seconds=60.0,
        ),
        session_factory=session_factory,
        gemini_client=SimpleNamespace(chat=SimpleNamespace(completions=gemini_comp)),
        fallback_groq_client=SimpleNamespace(chat=SimpleNamespace(completions=groq_comp)),
        sleep_fn=sleeps.append,
        max_api_retries=4,
        base_backoff_seconds=0.5,
    )

    res = client.complete_json("sys", "usr", _TinySchema, model="main")
    assert res == _TinySchema(ok=True)
    # Primary tried twice (503 -> switch after 2), Gemini backup tried twice (503 -> switch after 2), Groq once.
    assert [c["model"] for c in gemini_comp.calls] == [
        "gemini-primary",
        "gemini-primary",
        "gemini-backup-1",
        "gemini-backup-1",
    ]
    assert [c["model"] for c in groq_comp.calls] == ["llama-backup"]
    warn_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("switching quickly to fallback" in m and "gemini-backup-1" in m for m in warn_msgs)
    assert any("switching quickly to fallback" in m and "llama-backup" in m for m in warn_msgs)
    info_msgs = [r.message for r in caplog.records if r.levelno == logging.INFO]
    assert any("LLM call succeeded [provider=groq, model=llama-backup] in " in m for m in info_msgs)


def test_429_respects_total_wait_cap_and_distinguishes_quota_in_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    _, session_factory = _make_db(tmp_path)

    def handler(model: str, messages: list[dict[str, str]], idx: int) -> str:
        raise _HttpStatusError(429, "429 quota exceeded", retry_after="5")

    comp = _ModelTrackingCompletions(handler)
    sleeps: list[float] = []
    client = LLMClient(
        settings=Settings(
            gemini_api_key="test-key",
            llm_max_total_wait_seconds=3.0,
        ),
        session_factory=session_factory,
        gemini_client=SimpleNamespace(chat=SimpleNamespace(completions=comp)),
        sleep_fn=sleeps.append,
        max_api_retries=5,
        base_backoff_seconds=1.0,
    )

    with pytest.raises(LLMRateLimitError):
        client.complete_json("sys", "usr", _TinySchema)

    assert sum(sleeps) <= 3.0 + 1e-6
    warn_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Quota/rate-limit (429)" in m for m in warn_msgs)


def test_groq_fallback_not_used_when_api_key_unset(tmp_path: Path) -> None:
    _, session_factory = _make_db(tmp_path)

    def handler(model: str, messages: list[dict[str, str]], idx: int) -> str:
        raise _HttpStatusError(503, "overloaded")

    comp = _ModelTrackingCompletions(handler)
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key", groq_api_key=None),
        session_factory=session_factory,
        gemini_client=SimpleNamespace(chat=SimpleNamespace(completions=comp)),
        sleep_fn=lambda _: None,
        max_api_retries=1,
        base_backoff_seconds=0.1,
    )
    with pytest.raises(LLMRateLimitError):
        client.complete_json("sys", "usr", _TinySchema)
    assert all(c["model"] == "gemini-3.1-flash-lite" for c in comp.calls)


# ---------------------------------------------------------------------------
# 2. Graceful LLM outage & recovery for BOTH answer and skip paths
# ---------------------------------------------------------------------------


def test_outage_recovery_for_answer_and_skip_without_losing_or_duplicating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _, session_factory = _make_db(tmp_path)
    outage = {"fail": False}

    def handler(model: str, messages: list[dict[str, str]], idx: int) -> str:
        sys_p = messages[0]["content"]
        user_p = messages[-1]["content"]
        if "area_plans" in sys_p:
            return _plan_json()
        if outage["fail"]:
            raise _HttpStatusError(503, "503 Service Unavailable")
        area = _target_area(user_p)
        if "TASK A" not in sys_p:
            return json.dumps(
                {
                    "question_text": f"What drives your {area.replace('_', ' ')}?",
                    "why_we_ask": "We ask because understanding your business model clarifies key drivers.",
                    "example_answer": "Illustrative example (not real data): We charge annual advisory retainers.",
                    "target_area": area,
                    "grounding_fact_ids": [],
                    "is_followup": False,
                }
            )
        return json.dumps(
            {
                "extraction": {
                    "facts": [
                        {
                            "category": "business_line",
                            "value": "Student advisory packages",
                            "supporting_quote": "student advisory packages",
                        }
                    ],
                    "areas_covered": ["business_lines_revenue"],
                    "is_vague": False,
                    "conflicts": [],
                },
                "next_question": {
                    "question_text": "Which student segments convert best for you?",
                    "why_we_ask": "We ask because knowing your core segments helps map growth opportunities.",
                    "example_answer": "Illustrative example (not real data): Postgraduate engineering applicants.",
                    "target_area": "top_customer_segments",
                    "grounding_fact_ids": [],
                    "is_followup": False,
                },
            }
        )

    comp = _ModelTrackingCompletions(handler)
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key", llm_max_input_chars=24000),
        session_factory=session_factory,
        gemini_client=SimpleNamespace(chat=SimpleNamespace(completions=comp)),
        sleep_fn=lambda _: None,
        max_api_retries=0,
    )

    with session_factory() as session:
        company, _ = _seed_profile(session)
        engine = InterviewEngine(session=session, llm_client=client, settings=client.settings)
        engine.start_session(company.id)
        q1 = engine.get_current_question()
        assert q1["order_index"] == 1

        # 1) Answer path outage: answer committed before LLM failure -> InterviewTemporarilyUnavailable
        outage["fail"] = True
        with pytest.raises(InterviewTemporarilyUnavailable):
            engine.submit_answer("We primarily sell student advisory packages directly to families.")

        q1_row = session.query(InterviewQA).filter_by(id=q1["id"]).one()
        assert q1_row.status == "answered"
        assert q1_row.answer_text == "We primarily sell student advisory packages directly to families."
        assert engine.get_state()["status"] == "in_progress"

        # CLI outage recovery helper: Enter retries and recovers Q2 without duplicating Q1
        outage["fail"] = False
        monkeypatch.setattr("builtins.input", lambda _prompt="": "")
        q2 = _recover_from_outage(engine, non_interactive=False)
        captured = capsys.readouterr().out
        assert "The AI service is busy. Your answer was saved. Press Enter to retry, or type /quit to pause." in captured
        assert "Thinking..." in captured
        assert q2 is not None and q2["order_index"] == 2
        assert session.query(InterviewQA).count() == 2
        assert session.query(FounderFact).count() == 1

        # 2) Skip path outage: skip committed before LLM failure -> retry recovers Q3 without duplicating skip
        outage["fail"] = True
        with pytest.raises(InterviewTemporarilyUnavailable):
            engine.skip_current_question()

        q2_row = session.query(InterviewQA).filter_by(id=q2["id"]).one()
        assert q2_row.status == "skipped"
        assert engine.get_state()["status"] == "in_progress"

        outage["fail"] = False
        q3 = engine.get_current_question()
        assert q3 is not None and q3["order_index"] == 3
        assert q3["target_area"] == "customer_problems_unmet_needs"
        assert session.query(InterviewQA).count() == 3


# ---------------------------------------------------------------------------
# 3. Detect pasted example answers + DB migration for copied_from_example
# ---------------------------------------------------------------------------


def test_pasted_example_answer_detected_and_copied_flag_leaves_area_uncovered(tmp_path: Path) -> None:
    _, session_factory = _make_db(tmp_path)

    def handler(model: str, messages: list[dict[str, str]], idx: int) -> str:
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        area = _target_area(messages[-1]["content"])
        return json.dumps(
            {
                "question_text": f"What drives your {area.replace('_', ' ')}?",
                "why_we_ask": "We ask because understanding your revenue helps clarify priorities.",
                "example_answer": (
                    "Illustrative example (not real data): We earn recurring revenue from annual advisory subscriptions and workshops."
                ),
                "target_area": area,
                "grounding_fact_ids": [],
                "is_followup": False,
            }
        )

    comp = _ModelTrackingCompletions(handler)
    client = LLMClient(
        settings=Settings(
            gemini_api_key="test-key",
            example_answer_similarity_threshold=85.0,
            llm_max_input_chars=24000,
        ),
        session_factory=session_factory,
        gemini_client=SimpleNamespace(chat=SimpleNamespace(completions=comp)),
        sleep_fn=lambda _: None,
    )

    with session_factory() as session:
        company, _ = _seed_profile(session)
        engine = InterviewEngine(session=session, llm_client=client, settings=client.settings)
        engine.start_session(company.id)
        q1 = engine.get_current_question()

        calls_before = len(comp.calls)
        pasted = "We earn recurring revenue from annual advisory subscriptions and workshops."
        res_warn = engine.submit_answer(pasted)
        assert res_warn["needs_clarification"] is True
        assert res_warn["clarification_reason"] == "copied_example"
        assert "This looks like the example answer" in res_warn["clarification_message"]
        assert len(comp.calls) == calls_before  # No LLM call
        assert res_warn["state"]["questions_asked"] == 1

        # Submit as-is -> saves copied_from_example=True, 0 FounderFacts, area remains uncovered!
        res_force = engine.submit_answer(pasted, force_submit=True)
        q1_row = session.query(InterviewQA).filter_by(id=q1["id"]).one()
        assert q1_row.copied_from_example is True
        assert q1_row.is_vague is True
        assert session.query(FounderFact).filter_by(qa_id=q1["id"]).count() == 0
        assert res_force["state"]["area_status"]["business_lines_revenue"] == "uncovered"
        assert res_force["question"]["target_area"] == "top_customer_segments"


def test_ensure_schema_adds_copied_from_example_to_existing_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    engine = create_db_engine(f"sqlite:///{db_path}")
    # Simulate a pre-existing DB missing copied_from_example column
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE interview_qa ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id INTEGER NOT NULL, "
                "order_index INTEGER NOT NULL, "
                "question_text TEXT NOT NULL, "
                "why_we_ask TEXT NOT NULL, "
                "example_answer TEXT NOT NULL, "
                "target_area VARCHAR NOT NULL, "
                "grounding_fact_ids JSON NOT NULL, "
                "status VARCHAR NOT NULL, "
                "is_followup BOOLEAN NOT NULL, "
                "areas_covered_by_answer JSON NOT NULL, "
                "is_vague BOOLEAN NOT NULL, "
                "possibly_stale BOOLEAN NOT NULL, "
                "created_at DATETIME NOT NULL, "
                "updated_at DATETIME NOT NULL)"
            )
        )
    init_db(engine)
    cols = {c["name"] for c in inspect(engine).get_columns("interview_qa")}
    assert "copied_from_example" in cols


# ---------------------------------------------------------------------------
# 4. why_we_ask imperative & neutral opener validation
# ---------------------------------------------------------------------------


def test_why_we_ask_rejects_imperatives_and_requires_neutral_opener(tmp_path: Path) -> None:
    assert validate_why_we_ask("You need to clarify your pricing tiers.")
    assert validate_why_we_ask("You should explain how customers find you.")
    assert validate_why_we_ask("Tell us about your competitors.")
    assert validate_why_we_ask("Your pricing model is missing.")
    assert validate_why_we_ask("We ask because understanding your pricing clarifies unit economics.") == []

    _, session_factory = _make_db(tmp_path)
    attempt = {"n": 0}

    def handler(model: str, messages: list[dict[str, str]], idx: int) -> str:
        if "area_plans" in messages[0]["content"]:
            return _plan_json()
        attempt["n"] += 1
        if attempt["n"] == 1:
            return json.dumps(
                {
                    "question_text": "How are your counseling packages priced?",
                    "why_we_ask": "You need to share exact fee tiers.",
                    "example_answer": "We offer tiered counseling packages for students.",
                    "target_area": "business_lines_revenue",
                    "grounding_fact_ids": [],
                    "is_followup": False,
                }
            )
        return json.dumps(
            {
                "question_text": "How are your counseling packages priced?",
                "why_we_ask": "We ask because pricing details clarify your core revenue model.",
                "example_answer": "We offer tiered counseling packages for students.",
                "target_area": "business_lines_revenue",
                "grounding_fact_ids": [],
                "is_followup": False,
            }
        )

    comp = _ModelTrackingCompletions(handler)
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key", llm_max_input_chars=24000),
        session_factory=session_factory,
        gemini_client=SimpleNamespace(chat=SimpleNamespace(completions=comp)),
        sleep_fn=lambda _: None,
    )
    with session_factory() as session:
        company, _ = _seed_profile(session)
        engine = InterviewEngine(session=session, llm_client=client, settings=client.settings)
        engine.start_session(company.id)
        q1 = engine.get_current_question()
        assert q1["why_we_ask"].startswith("We ask because")
        assert len(comp.calls) == 3  # plan + rejected Q1 + regenerated Q1
