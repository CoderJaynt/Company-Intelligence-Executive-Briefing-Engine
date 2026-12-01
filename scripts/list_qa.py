"""CLI script to list Q&A rows (with qa_id) for a company's interview session(s).

Usage:
    python -m scripts.list_qa --company-id 1
"""

from __future__ import annotations

import argparse

from app.db import get_session_factory
from app.models import Company, InterviewQA, InterviewSession


def main() -> None:
    parser = argparse.ArgumentParser(
        description="List interview Q&As and qa_id values for a company.",
        epilog="Example: python -m scripts.edit_answer --company-id 1 --qa-id 2 --text \"Updated answer\"",
    )
    parser.add_argument("--company-id", type=int, required=True, help="Company ID")
    args = parser.parse_args()

    SessionFactory = get_session_factory()
    with SessionFactory() as session:
        company = session.query(Company).filter_by(id=args.company_id).first()
        if company is None:
            raise SystemExit(f"Company with id={args.company_id} not found.")

        sessions = (
            session.query(InterviewSession)
            .filter_by(company_id=args.company_id)
            .order_by(InterviewSession.id.asc())
            .all()
        )
        if not sessions:
            print(f"No interview sessions found for {company.name} (company_id={company.id}).")
            return

        print(f"\n=== Interview Q&A for {company.name} (company_id={company.id}) ===")
        for sess in sessions:
            print(f"\nSession #{sess.id} [status={sess.status}, limit={sess.question_limit}]")
            qas = (
                session.query(InterviewQA)
                .filter_by(session_id=sess.id)
                .order_by(InterviewQA.order_index.asc(), InterviewQA.id.asc())
                .all()
            )
            if not qas:
                print("  (no questions yet)")
                continue
            for qa in qas:
                if qa.status == "skipped":
                    preview = "SKIPPED"
                elif qa.answer_text:
                    preview = (
                        qa.answer_text
                        if len(qa.answer_text) <= 80
                        else qa.answer_text[:77] + "..."
                    )
                else:
                    preview = "(unanswered)"
                print(
                    f"  - qa_id={qa.id} | order={qa.order_index} | status={qa.status} | "
                    f"area={qa.target_area} | is_followup={qa.is_followup} | "
                    f"possibly_stale={qa.possibly_stale} | answer={preview}"
                )


if __name__ == "__main__":
    main()
