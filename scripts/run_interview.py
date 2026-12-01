"""CLI entry point for running an adaptive founder interview.

Usage:
    python -m scripts.run_interview --company-id 1
    python -m scripts.run_interview --company-id 1 --answers-file answers.json
    python -m scripts.run_interview --company-id 1 --new
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from app.config import check_llm_configured, get_settings
from app.db import get_session_factory
from app.interview.areas import ALL_AREA_KEYS, AREA_BY_KEY
from app.interview.engine import InterviewEngine, InterviewTemporarilyUnavailable
from app.interview.profile_view import export_company_profile_json
from app.interview.similarity import is_skip_command
from app.llm.client import LLMClient, LLMError

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

KNOWN_COMMANDS = frozenset({"/skip", "/why", "/status", "/quit", "/history"})

COMMAND_HELP = (
    "Available commands:\n"
    "  /skip    - skip the current question (same as 'skip', 'pass', 'skip this', 'skip it')\n"
    "  /why     - show why this question is asked and which fact IDs ground it\n"
    "  /status  - show area coverage counts (covered, partially covered, skipped, uncovered)\n"
    "  /history - show all Q&As recorded in this interview session with qa_id\n"
    "  /quit    - save and pause the interview so you can resume later"
)


def _print_coverage(state: dict) -> None:
    area_status = state["area_status"]
    total = (
        state["covered_count"]
        + state["partially_covered_count"]
        + state["skipped_count"]
        + state["uncovered_count"]
    )
    print("\nArea coverage:")
    for key in ALL_AREA_KEYS:
        label = AREA_BY_KEY[key].label
        print(f"  - {label} ({key}): {area_status[key]}")
    print(
        f"Progress (asked {state['questions_asked']}/{state['question_limit']}, "
        f"areas {total}/{state['question_limit']}): "
        f"covered={state['covered_count']}, "
        f"partially_covered={state['partially_covered_count']}, "
        f"skipped={state['skipped_count']}, "
        f"uncovered={state['uncovered_count']} | "
        f"remaining={state['remaining_questions']}"
    )


def _print_history(history: list[dict]) -> None:
    if not history:
        print("\nNo questions asked yet in this session.")
        return
    print("\n=== Interview Q&A History ===")
    for item in history:
        ans = item.get("answer_text")
        if item["status"] == "skipped":
            preview = "SKIPPED"
        elif ans:
            preview = ans if len(ans) <= 80 else ans[:77] + "..."
        else:
            preview = "(unanswered)"
        print(
            f"- qa_id={item['id']} | Q{item['order_index']} | status={item['status']} | "
            f"area={item['target_area']} | followup={item['is_followup']} | "
            f"copied_example={item.get('copied_from_example', False)} | "
            f"possibly_stale={item['possibly_stale']}\n"
            f"  Q: {item['question_text']}\n"
            f"  A: {preview}"
        )


def _print_question(question: dict, state: dict) -> None:
    q_num = question["order_index"]
    q_lim = question["question_limit"]
    fu_tag = " [FOLLOW-UP]" if question.get("is_followup") else ""
    total = (
        state["covered_count"]
        + state["partially_covered_count"]
        + state["skipped_count"]
        + state["uncovered_count"]
    )
    print(f"\n=== Question {q_num} of {q_lim}{fu_tag} ===")
    print(f"Area: {question['target_area_label']} ({question['target_area']})")
    print(f"Question: {question['question_text']}")
    print(f"Why we ask: {question['why_we_ask']}")
    print(f"Example answer: {question['example_answer']}")
    print(
        f"Progress ({total}/{q_lim}): "
        f"covered={state['covered_count']}, "
        f"partially_covered={state['partially_covered_count']}, "
        f"skipped={state['skipped_count']}, "
        f"uncovered={state['uncovered_count']} | "
        f"Remaining budget: {state['remaining_questions']}"
    )


def _handle_clarification_interactive(
    engine: InterviewEngine,
    original_text: str,
    reason: str,
    message: str,
) -> dict | None:
    """Offer (a) add detail / rewrite, (b) skip, (c) submit as is. Returns result dict or None to re-prompt."""
    is_example = reason == "copied_example"
    if is_example:
        print(f"\n{message}")
        opt_a = "(a) Rewrite in your own words"
    else:
        print(f"\nThat looks very brief or non-informative ({message}).")
        opt_a = "(a) Add more detail"
    print("Choose an option:")
    print(f"  {opt_a}")
    print("  (b) Skip the question")
    print("  (c) Submit as is")
    while True:
        try:
            choice = input("Your choice [a/b/c]: ").strip().lower()
        except EOFError:
            return None
        if choice in ("a", "add", "detail", "more", "rewrite"):
            return None
        if choice in ("b", "skip"):
            print("Thinking...", flush=True)
            return engine.skip_current_question()
        if choice in ("c", "submit", "as is", "submit as is"):
            print("Thinking...", flush=True)
            return engine.submit_answer(original_text, force_submit=True)
        print("Please enter 'a', 'b', or 'c'.")


def _recover_from_outage(
    engine: InterviewEngine,
    non_interactive: bool,
) -> dict | None:
    """Prompt the founder to press Enter to retry or /quit to pause after an AI outage.

    Returns the recovered next question dict, or None if the session completed or user paused.
    """
    print(
        "\nThe AI service is busy. Your answer was saved. "
        "Press Enter to retry, or type /quit to pause."
    )
    if non_interactive:
        return None

    while True:
        try:
            cmd = input("Retry [Enter] or /quit: ").strip().lower()
        except EOFError:
            print("\nSession saved as in_progress. Run again without --new to resume.")
            return None
        if cmd == "/quit":
            print("\nSession saved as in_progress. Run again without --new to resume.")
            return None
        if cmd in ("", "retry", "/retry"):
            print("Thinking...", flush=True)
            try:
                return engine.get_current_question()
            except InterviewTemporarilyUnavailable:
                print(
                    "\nThe AI service is busy. Your answer was saved. "
                    "Press Enter to retry, or type /quit to pause."
                )
        else:
            print("Press Enter to retry, or type /quit to pause.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adaptive founder interview for a company.")
    parser.add_argument("--company-id", type=int, required=True, help="Target company ID")
    parser.add_argument(
        "--answers-file",
        type=str,
        default=None,
        help="Optional JSON file containing a list of answer strings ('SKIP' to skip).",
    )
    parser.add_argument(
        "--new",
        action="store_true",
        help="Abandon any existing in-progress interview session and start a new one.",
    )
    args = parser.parse_args()

    settings = get_settings()
    try:
        check_llm_configured(settings, require_llm=True)
    except Exception as exc:
        print(f"Configuration error: {exc}")
        raise SystemExit(1)

    answers_queue: list[str] | None = None
    if args.answers_file:
        ans_path = Path(args.answers_file)
        if not ans_path.exists():
            print(f"Error: Answers file not found: {ans_path}")
            raise SystemExit(1)
        try:
            raw_answers = json.loads(ans_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"Error: Invalid JSON in answers file: {exc}")
            raise SystemExit(1)
        if not isinstance(raw_answers, list) or not all(isinstance(x, str) for x in raw_answers):
            print("Error: --answers-file must contain a JSON list of strings.")
            raise SystemExit(1)
        answers_queue = raw_answers

    SessionFactory = get_session_factory()
    llm_client = LLMClient(settings=settings, session_factory=SessionFactory)

    with SessionFactory() as session:
        engine = InterviewEngine(session=session, llm_client=llm_client, settings=settings)
        print("Thinking...", flush=True)
        try:
            state = engine.start_session(company_id=args.company_id, force_new=args.new)
        except (InterviewTemporarilyUnavailable, LLMError) as exc:
            print(f"The AI service is currently unavailable: {exc}")
            raise SystemExit(1)
        except ValueError as exc:
            print(f"Error: {exc}")
            raise SystemExit(1)

        if state["status"] == "completed":
            print("Interview session is already completed.")
            _print_coverage(state)
            return

        print(
            f"\nInterview session #{state['session_id']} ready for company_id={args.company_id}."
        )
        if answers_queue is None:
            print(COMMAND_HELP)

        try:
            if state["questions_pending"] == 0:
                print("Thinking...", flush=True)
            current_q = engine.get_current_question()
        except InterviewTemporarilyUnavailable:
            current_q = _recover_from_outage(engine, non_interactive=answers_queue is not None)
            if current_q is None and engine.get_state()["status"] != "completed":
                raise SystemExit(1)

        while current_q is not None:
            state = engine.get_state()
            _print_question(current_q, state)

            if answers_queue is not None:
                if not answers_queue:
                    print("\nAnswers file exhausted; session paused and can be resumed later.")
                    _print_coverage(engine.get_state())
                    return
                raw_input = answers_queue.pop(0).strip()
                print(f"> [file] {raw_input}")
                if raw_input.startswith("/") and raw_input.lower() not in KNOWN_COMMANDS:
                    print(f"Unknown command '{raw_input}'. Ignoring.\n{COMMAND_HELP}")
                    continue
                print("Thinking...", flush=True)
                try:
                    if is_skip_command(raw_input):
                        result = engine.skip_current_question()
                    else:
                        result = engine.submit_answer(raw_input)
                        if result.get("needs_clarification"):
                            result = engine.submit_answer(raw_input, force_submit=True)
                except InterviewTemporarilyUnavailable:
                    _recover_from_outage(engine, non_interactive=True)
                    raise SystemExit(1)
            else:
                try:
                    user_text = input("\nYour answer (or /skip, /why, /status, /history, /quit): ").strip()
                except EOFError:
                    print("\nEOF received; saving session for resume.")
                    return

                if not user_text:
                    print("Please enter an answer, or use /skip or /quit.")
                    continue
                lower_text = user_text.lower()
                if lower_text.startswith("/") and lower_text not in KNOWN_COMMANDS:
                    print(f"Unknown command '{user_text}'.\n{COMMAND_HELP}")
                    continue
                if lower_text == "/quit":
                    print("\nSession saved as in_progress. Run again without --new to resume.")
                    return
                if lower_text == "/why":
                    print(f"Why we ask: {current_q['why_we_ask']}")
                    print(f"Grounding fact IDs: {current_q['grounding_fact_ids']}")
                    continue
                if lower_text == "/status":
                    _print_coverage(engine.get_state())
                    continue
                if lower_text == "/history":
                    _print_history(engine.get_qa_history())
                    continue

                try:
                    if is_skip_command(user_text):
                        print("Thinking...", flush=True)
                        result = engine.skip_current_question()
                    else:
                        print("Thinking...", flush=True)
                        result = engine.submit_answer(user_text)
                        if result.get("needs_clarification"):
                            clarified = _handle_clarification_interactive(
                                engine,
                                user_text,
                                result.get("clarification_reason") or "too brief",
                                result.get("clarification_message")
                                or result.get("clarification_reason")
                                or "too brief",
                            )
                            if clarified is None:
                                continue
                            result = clarified
                except InterviewTemporarilyUnavailable:
                    recovered_q = _recover_from_outage(engine, non_interactive=False)
                    if recovered_q is None:
                        if engine.get_state()["status"] == "completed":
                            break
                        return
                    current_q = recovered_q
                    continue
                except ValueError as exc:
                    print(f"Input error: {exc}")
                    continue

            if result["completed"]:
                break
            current_q = result["question"]

        final_state = engine.get_state()
        print("\n=== Interview Completed ===")
        _print_coverage(final_state)
        out_path = export_company_profile_json(args.company_id, session=session)
        print(f"\nMerged profile written to {out_path}")


if __name__ == "__main__":
    main()
