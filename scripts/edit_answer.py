"""CLI script to edit an interview answer, re-extract its facts, and flag stale Q&As.

Find the qa_id first with:
    python -m scripts.list_qa --company-id 1

Usage:
    python -m scripts.edit_answer --company-id 1 --qa-id 2 --text "Updated founder answer"
"""

from __future__ import annotations

import argparse
import logging

from app.config import check_llm_configured, get_settings
from app.db import get_session_factory
from app.interview.engine import InterviewEngine, InterviewTemporarilyUnavailable
from app.interview.profile_view import export_company_profile_json
from app.llm.client import LLMClient, LLMError
from app.models import InterviewQA, InterviewSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Edit an interview answer, re-extract its facts, and track staleness.",
        epilog=(
            "Find qa_id values first:\n"
            "  python -m scripts.list_qa --company-id 1\n"
            "Then edit an answer:\n"
            "  python -m scripts.edit_answer --company-id 1 --qa-id 2 --text \"We charge annual B2B subscriptions\""
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--company-id", type=int, required=True, help="Company ID")
    parser.add_argument(
        "--qa-id",
        type=int,
        required=True,
        help="InterviewQA ID to edit (look up with: python -m scripts.list_qa --company-id N)",
    )
    parser.add_argument("--text", required=True, help="New answer text")
    args = parser.parse_args()

    settings = get_settings()
    try:
        check_llm_configured(settings, require_llm=True)
    except Exception as exc:
        logger.error("Configuration check failed: %s", exc)
        raise SystemExit(1) from exc

    SessionFactory = get_session_factory()
    llm_client = LLMClient(settings=settings, session_factory=SessionFactory)

    with SessionFactory() as session:
        qa = session.query(InterviewQA).filter_by(id=args.qa_id).first()
        if qa is None:
            raise SystemExit(f"InterviewQA id={args.qa_id} not found.")
        sess = session.query(InterviewSession).filter_by(id=qa.session_id).one()
        if sess.company_id != args.company_id:
            raise SystemExit(
                f"InterviewQA id={args.qa_id} belongs to company_id={sess.company_id}, not {args.company_id}."
            )

        engine = InterviewEngine(session=session, llm_client=llm_client, settings=settings)
        print("Thinking...", flush=True)
        try:
            result = engine.edit_answer(qa_id=args.qa_id, new_text=args.text)
        except (InterviewTemporarilyUnavailable, LLMError) as exc:
            print(
                f"\nThe AI service is busy ({exc}). Your edited answer text and revision were saved; "
                "re-run this command to retry extraction."
            )
            raise SystemExit(1)
        out_path = export_company_profile_json(args.company_id, session=session)

    print("\n=== Answer Edited ===")
    print(f"Revision ID: {result['revision_id']}")
    print(f"QA ID: {result['qa_id']}")
    print(f"Old answer: {result['old_value']}")
    print(f"New answer: {result['new_value']}")
    print(f"Superseded founder fact IDs: {result['superseded_fact_ids']}")
    print(f"New founder fact IDs: {result['new_fact_ids']}")
    print(f"Later Q&A IDs marked possibly_stale: {result['possibly_stale_qa_ids']}")
    print(f"Updated merged profile written to {out_path}")


if __name__ == "__main__":
    main()
