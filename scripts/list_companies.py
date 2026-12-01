"""CLI script to list all companies with their research profile and interview status.

Usage:
    python -m scripts.list_companies
"""

from __future__ import annotations

from app.db import get_session_factory
from app.models import Company, InterviewQA, InterviewSession, ProfileFact


def main() -> None:
    SessionFactory = get_session_factory()
    with SessionFactory() as session:
        companies = session.query(Company).order_by(Company.id.asc()).all()
        if not companies:
            print("No companies found in database.")
            return

        print("\n=== Companies ===")
        for comp in companies:
            fact_count = session.query(ProfileFact).filter_by(company_id=comp.id).count()
            has_profile = fact_count > 0

            latest_iv = (
                session.query(InterviewSession)
                .filter_by(company_id=comp.id)
                .order_by(InterviewSession.id.desc())
                .first()
            )
            if latest_iv is not None:
                qa_count = session.query(InterviewQA).filter_by(session_id=latest_iv.id).count()
                iv_desc = f"yes (session_id={latest_iv.id}, status={latest_iv.status}, questions={qa_count}/{latest_iv.question_limit})"
            else:
                iv_desc = "no"

            print(
                f"- id={comp.id} | name={comp.name} | domain={comp.domain} | "
                f"research_profile={'yes' if has_profile else 'no'} ({fact_count} facts) | "
                f"interview={iv_desc}"
            )


if __name__ == "__main__":
    main()
