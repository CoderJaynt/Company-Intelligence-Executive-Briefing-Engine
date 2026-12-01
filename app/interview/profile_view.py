"""Merged Company Intelligence Profile combining website facts, founder facts, conflicts, and gaps."""

from __future__ import annotations

import datetime as _dt
import json
import logging
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_session_factory
from app.interview.areas import (
    ALL_AREA_KEYS,
    AREA_BY_KEY,
    AREA_STATUS_PARTIAL,
    AREA_STATUS_SKIPPED,
    AREA_STATUS_UNCOVERED,
    compute_area_coverage,
)
from app.models import Company, FounderFact, InterviewQA, InterviewSession, ProfileFact, ProfileRevision

logger = logging.getLogger(__name__)

_PROFILE_ORIGIN_MAP = {
    "verified": "website_verified",
    "assumption": "website_assumption",
    "unknown": "unknown",
    "founder_edited": "founder_edited",
}


def _iso_or_none(dt_val: Optional[_dt.datetime]) -> Optional[str]:
    if dt_val is None:
        return None
    if dt_val.tzinfo is None:
        dt_val = dt_val.replace(tzinfo=_dt.timezone.utc)
    return dt_val.isoformat()


def _build_profile_payload(company_id: int, session: Session) -> dict[str, Any]:
    company = session.query(Company).filter_by(id=company_id).first()
    if company is None:
        raise ValueError(f"Company with id={company_id} not found.")

    profile_facts = (
        session.query(ProfileFact)
        .filter_by(company_id=company_id)
        .order_by(ProfileFact.id.asc())
        .all()
    )
    pf_by_id = {pf.id: pf for pf in profile_facts}

    website_facts: list[dict[str, Any]] = []
    unknown_fields: list[dict[str, Any]] = []
    for pf in profile_facts:
        origin = _PROFILE_ORIGIN_MAP.get(pf.status, "unknown")
        src_url = str(pf.source_url) if pf.source_url else None
        item = {
            "id": pf.id,
            "field": pf.field,
            "value": pf.value,
            "status": pf.status,
            "origin": origin,
            "source": {
                "type": "url",
                "url": src_url,
                "evidence_snippet": pf.evidence_snippet,
            },
            "last_updated": _iso_or_none(pf.updated_at),
        }
        website_facts.append(item)
        if pf.status == "unknown":
            unknown_fields.append(
                {
                    "id": pf.id,
                    "field": pf.field,
                    "value": pf.value,
                    "origin": "unknown",
                    "last_updated": _iso_or_none(pf.updated_at),
                }
            )

    # Prefer latest completed or in_progress interview session; fallback to latest overall.
    sessions = (
        session.query(InterviewSession)
        .filter_by(company_id=company_id)
        .order_by(InterviewSession.id.desc())
        .all()
    )
    active_sess: Optional[InterviewSession] = next(
        (s for s in sessions if s.status in ("completed", "in_progress")),
        sessions[0] if sessions else None,
    )

    qa_items: list[InterviewQA] = []
    founder_fact_rows: list[FounderFact] = []
    if active_sess is not None:
        qa_items = (
            session.query(InterviewQA)
            .filter_by(session_id=active_sess.id)
            .order_by(InterviewQA.order_index.asc(), InterviewQA.id.asc())
            .all()
        )
        founder_fact_rows = (
            session.query(FounderFact)
            .filter_by(session_id=active_sess.id, superseded=False)
            .order_by(FounderFact.id.asc())
            .all()
        )

    qa_by_id = {q.id: q for q in qa_items}
    founder_facts: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    for ff in founder_fact_rows:
        ff_updated = _iso_or_none(ff.created_at)
        founder_facts.append(
            {
                "id": ff.id,
                "category": ff.category,
                "value": ff.value,
                "origin": "founder_stated",
                "source": {
                    "type": "interview_qa",
                    "qa_id": ff.qa_id,
                    "session_id": ff.session_id,
                    "quote": ff.supporting_quote,
                },
                "conflicts_with_fact_id": ff.conflicts_with_fact_id,
                "conflict_note": ff.conflict_note,
                "last_updated": ff_updated,
            }
        )
        if ff.conflicts_with_fact_id is not None:
            pf = pf_by_id.get(ff.conflicts_with_fact_id)
            conflicts.append(
                {
                    "founder_fact_id": ff.id,
                    "founder_category": ff.category,
                    "founder_value": ff.value,
                    "founder_quote": ff.supporting_quote,
                    "qa_id": ff.qa_id,
                    "profile_fact_id": ff.conflicts_with_fact_id,
                    "profile_field": pf.field if pf else None,
                    "profile_value": pf.value if pf else None,
                    "profile_status": pf.status if pf else None,
                    "profile_source_url": str(pf.source_url) if (pf and pf.source_url) else None,
                    "conflict_note": ff.conflict_note,
                    "last_updated": ff_updated,
                }
            )

    coverage = compute_area_coverage(
        qa_items, min_answer_words=get_settings().interview_min_answer_words
    )
    coverage_details = {
        area_key: {
            "area": area_key,
            "label": AREA_BY_KEY[area_key].label,
            "status": coverage[area_key],
        }
        for area_key in ALL_AREA_KEYS
    }

    skipped_areas = [
        {"area": k, "label": AREA_BY_KEY[k].label, "status": AREA_STATUS_SKIPPED}
        for k in ALL_AREA_KEYS
        if coverage[k] == AREA_STATUS_SKIPPED
    ]
    uncovered_areas = [
        {"area": k, "label": AREA_BY_KEY[k].label, "status": AREA_STATUS_UNCOVERED}
        for k in ALL_AREA_KEYS
        if coverage[k] == AREA_STATUS_UNCOVERED
    ]
    partial_areas = [
        {"area": k, "label": AREA_BY_KEY[k].label, "status": AREA_STATUS_PARTIAL}
        for k in ALL_AREA_KEYS
        if coverage[k] == AREA_STATUS_PARTIAL
    ]

    qa_history = [
        {
            "qa_id": q.id,
            "order_index": q.order_index,
            "parent_qa_id": q.parent_qa_id,
            "target_area": q.target_area,
            "question_text": q.question_text,
            "answer_text": q.answer_text,
            "status": q.status,
            "is_followup": q.is_followup,
            "areas_covered_by_answer": list(q.areas_covered_by_answer or []),
            "is_vague": q.is_vague,
            "copied_from_example": bool(getattr(q, "copied_from_example", False)),
            "possibly_stale": q.possibly_stale,
            "last_updated": _iso_or_none(q.updated_at or q.answered_at or q.created_at),
        }
        for q in qa_items
    ]

    revisions = (
        session.query(ProfileRevision)
        .filter_by(company_id=company_id)
        .order_by(ProfileRevision.changed_at.asc(), ProfileRevision.id.asc())
        .all()
    )
    revision_history = [
        {
            "id": r.id,
            "entity_type": r.entity_type,
            "entity_id": r.entity_id,
            "field": r.field,
            "old_value": r.old_value,
            "new_value": r.new_value,
            "reason": r.reason,
            "changed_at": _iso_or_none(r.changed_at),
        }
        for r in revisions
    ]

    return {
        "company": {
            "id": company.id,
            "name": company.name,
            "domain": company.domain,
            "website_url": str(company.website_url),
        },
        "website_facts": website_facts,
        "founder_facts": founder_facts,
        "conflicts": conflicts,
        "interview": {
            "session_id": active_sess.id if active_sess else None,
            "status": active_sess.status if active_sess else "not_started",
            "questions_asked": len(qa_items),
            "question_limit": active_sess.question_limit if active_sess else 10,
            "coverage": coverage_details,
            "area_status": coverage,
            "qa_history": qa_history,
        },
        "gaps": {
            "unknown_profile_fields": unknown_fields,
            "skipped_areas": skipped_areas,
            "uncovered_areas": uncovered_areas,
            "partially_covered_areas": partial_areas,
        },
        "revision_history": revision_history,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }


def get_company_profile(
    company_id: int,
    session: Optional[Session] = None,
) -> dict[str, Any]:
    """Return the merged Company Intelligence Profile for company_id."""
    if session is not None:
        return _build_profile_payload(company_id, session)

    SessionFactory = get_session_factory()
    with SessionFactory() as db_session:
        return _build_profile_payload(company_id, db_session)


def export_company_profile_json(
    company_id: int,
    output_dir: str | Path = "output",
    session: Optional[Session] = None,
) -> Path:
    """Write merged company profile to output/<domain>_company_profile.json and return Path."""
    profile = get_company_profile(company_id, session=session)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    domain = str(profile["company"]["domain"]).strip() or f"company_{company_id}"
    out_path = out_dir / f"{domain}_company_profile.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(profile, fh, indent=2, default=str)
    logger.info("Merged company profile written to %s", out_path)
    return out_path
