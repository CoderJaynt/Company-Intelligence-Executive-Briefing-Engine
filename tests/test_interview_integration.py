"""Integration test verifying live interview plans & questions diverge across industries."""

from __future__ import annotations

from pathlib import Path

import pytest
from rapidfuzz import fuzz

from app.config import get_settings
from app.db import create_db_engine, init_db
from app.interview.engine import InterviewEngine
from app.llm.client import LLMClient
from app.models import Company, ProfileFact


def _seed_diverse_companies(session):
    c1 = Company(
        name="AeroCold Logistics",
        website_url="https://aerocold.example.com",
        domain="aerocold.example.com",
    )
    c2 = Company(
        name="BrightPath Prep",
        website_url="https://brightpath.example.com",
        domain="brightpath.example.com",
    )
    session.add_all([c1, c2])
    session.flush()

    for pf in [
        ProfileFact(
            company_id=c1.id,
            field="business_overview",
            value="AeroCold Logistics manufactures IoT cold-chain sensors and fleet telemetry software for vaccine distribution.",
            status="verified",
            source_url="https://aerocold.example.com/about",
            evidence_snippet="IoT cold-chain sensors and fleet telemetry software for vaccine distribution",
        ),
        ProfileFact(
            company_id=c1.id,
            field="key_unknowns_to_ask_founder",
            value="Hardware vs SaaS revenue mix; pharma FDA compliance risks; cold-storage partner network.",
            status="unknown",
        ),
        ProfileFact(
            company_id=c2.id,
            field="business_overview",
            value="BrightPath Prep operates online test-prep bootcamps and 1-on-1 admissions coaching for high school students.",
            status="verified",
            source_url="https://brightpath.example.com/about",
            evidence_snippet="online test-prep bootcamps and 1-on-1 admissions coaching",
        ),
        ProfileFact(
            company_id=c2.id,
            field="key_unknowns_to_ask_founder",
            value="Student acquisition channels; tutor utilization and margins; seasonal enrollment swings.",
            status="unknown",
        ),
    ]:
        session.add(pf)
    session.commit()
    return c1, c2


@pytest.mark.integration
def test_live_questions_are_company_specific_across_industries(tmp_path: Path) -> None:
    settings = get_settings()
    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    if not key or key.strip().lower() == "your_key_here":
        pytest.skip("GEMINI_API_KEY not configured for live integration test.")

    db_path = tmp_path / "integration.db"
    engine_db = create_db_engine(f"sqlite:///{db_path}")
    session_factory = init_db(engine_db)
    llm_client = LLMClient(settings=settings, session_factory=session_factory)

    with session_factory() as session:
        c1, c2 = _seed_diverse_companies(session)

        def collect_first_3(company_id: int) -> list[str]:
            eng = InterviewEngine(session=session, llm_client=llm_client, settings=settings)
            eng.start_session(company_id)
            qs: list[str] = []
            q = eng.get_current_question()
            assert q is not None
            qs.append(q["question_text"])
            for _ in range(2):
                res = eng.skip_current_question()
                assert res["question"] is not None
                qs.append(res["question"]["question_text"])
            return qs

        qset_1 = collect_first_3(c1.id)
        qset_2 = collect_first_3(c2.id)

        # Question sets across very different industries must have low similarity.
        for q1, q2 in zip(qset_1, qset_2):
            sim = fuzz.token_set_ratio(q1.lower(), q2.lower())
            assert sim < 70.0, f"Questions too similar ({sim}): {q1!r} vs {q2!r}"

        joined_1 = " ".join(qset_1).lower()
        joined_2 = " ".join(qset_2).lower()
        assert any(tok in joined_1 for tok in ("aerocold", "cold", "sensor", "vaccine", "telemetry", "fda"))
        assert any(tok in joined_2 for tok in ("brightpath", "student", "prep", "bootcamp", "tutor", "admission"))
