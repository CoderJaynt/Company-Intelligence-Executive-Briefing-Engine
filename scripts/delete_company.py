"""CLI script to inspect or delete a company and all associated database records.

Usage:
    python -m scripts.delete_company --company-id 2
    python -m scripts.delete_company --company-id 2 --yes
"""

from __future__ import annotations

import argparse

from app.db import get_session_factory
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


def delete_company_records(session, company_id: int, dry_run: bool = True) -> dict[str, int | str]:
    """Count (or delete when dry_run=False) a company and all related rows."""
    company = session.query(Company).filter_by(id=company_id).first()
    if company is None:
        raise ValueError(f"Company with id={company_id} not found.")

    session_ids = [
        row.id for row in session.query(InterviewSession.id).filter_by(company_id=company_id).all()
    ]
    qa_count = (
        session.query(InterviewQA).filter(InterviewQA.session_id.in_(session_ids)).count()
        if session_ids
        else 0
    )

    counts: dict[str, int | str] = {
        "company_id": company.id,
        "company_name": company.name,
        "domain": company.domain,
        "documents": session.query(Document).filter_by(company_id=company_id).count(),
        "profile_facts": session.query(ProfileFact).filter_by(company_id=company_id).count(),
        "research_runs": session.query(ResearchRun).filter_by(company_id=company_id).count(),
        "interview_sessions": len(session_ids),
        "interview_qa": qa_count,
        "founder_facts": session.query(FounderFact).filter_by(company_id=company_id).count(),
        "profile_revisions": session.query(ProfileRevision).filter_by(company_id=company_id).count(),
    }

    if not dry_run:
        # Delete in explicit foreign-key safe order.
        session.query(ProfileRevision).filter_by(company_id=company_id).delete(synchronize_session=False)
        session.query(FounderFact).filter_by(company_id=company_id).delete(synchronize_session=False)
        if session_ids:
            session.query(InterviewQA).filter(
                InterviewQA.session_id.in_(session_ids)
            ).delete(synchronize_session=False)
        session.query(InterviewSession).filter_by(company_id=company_id).delete(synchronize_session=False)
        session.query(ProfileFact).filter_by(company_id=company_id).delete(synchronize_session=False)
        session.query(Document).filter_by(company_id=company_id).delete(synchronize_session=False)
        session.query(ResearchRun).filter_by(company_id=company_id).delete(synchronize_session=False)
        session.query(Company).filter_by(id=company_id).delete(synchronize_session=False)
        session.commit()

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview or permanently delete a company and all its related records."
    )
    parser.add_argument("--company-id", type=int, required=True, help="Company ID to delete")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm deletion. Without --yes, only prints what would be deleted.",
    )
    args = parser.parse_args()

    SessionFactory = get_session_factory()
    with SessionFactory() as session:
        try:
            summary = delete_company_records(session, args.company_id, dry_run=not args.yes)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    header = "=== DELETED Company & Related Records ===" if args.yes else "=== DRY RUN (pass --yes to delete) ==="
    print(f"\n{header}")
    print(f"Company: id={summary['company_id']} | name={summary['company_name']} | domain={summary['domain']}")
    print(f"  - documents:          {summary['documents']}")
    print(f"  - profile_facts:      {summary['profile_facts']}")
    print(f"  - research_runs:      {summary['research_runs']}")
    print(f"  - interview_sessions: {summary['interview_sessions']}")
    print(f"  - interview_qa:       {summary['interview_qa']}")
    print(f"  - founder_facts:      {summary['founder_facts']}")
    print(f"  - profile_revisions:  {summary['profile_revisions']}")


if __name__ == "__main__":
    main()
