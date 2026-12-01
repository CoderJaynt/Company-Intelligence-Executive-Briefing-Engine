"""Hybrid adaptive interview engine: code controls state/rules, LLM writes wording/extraction."""

from __future__ import annotations

import datetime as _dt
import logging
import time
from typing import Any, Optional, Sequence

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.interview.areas import (
    ALL_AREA_KEYS,
    AREA_BY_KEY,
    AREA_STATUS_COVERED,
    AREA_STATUS_PARTIAL,
    AREA_STATUS_SKIPPED,
    AREA_STATUS_UNCOVERED,
    AreaStatus,
    compute_area_coverage,
)
from app.interview.extraction import (
    EnforcedExtraction,
    enforce_extraction_safety,
    extract_from_answer_standalone,
)
from app.interview.planner import build_interview_plan, format_profile_facts_for_prompt
from app.interview.questions import (
    QUESTION_ONLY_SYSTEM_PROMPT,
    build_allowed_corpus,
    build_combined_turn_prompts,
    build_first_question_prompts,
    format_coverage_status,
    format_founder_facts,
    format_plan_for_prompt,
    format_qa_history,
    normalize_example_answer,
    regenerate_question_with_feedback,
    validate_candidate_question,
)
from app.interview.similarity import is_copied_from_example, is_non_informative_answer, is_skip_command
from app.llm.client import LLMClient, LLMError, LLMRateLimitError
from app.models import Company, FounderFact, InterviewQA, InterviewSession, ProfileFact, ProfileRevision
from app.schemas import GeneratedQuestion, InterviewTurnResponse

logger = logging.getLogger(__name__)


class InterviewTemporarilyUnavailable(LLMError):
    """Raised when the LLM service fails mid-interview after saving user input."""


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


class InterviewEngine:
    """Orchestrates adaptive founder interviews with strict code-enforced guardrails."""

    def __init__(
        self,
        session: Session,
        llm_client: LLMClient,
        settings: Optional[Settings] = None,
        similarity_threshold: float = 80.0,
    ) -> None:
        self.session = session
        self.llm_client = llm_client
        self.settings = settings or get_settings()
        self.similarity_threshold = similarity_threshold
        self._active_session_id: Optional[int] = None

    # ------------------------------------------------------------------
    # Internal lookup helpers
    # ------------------------------------------------------------------

    def _get_session_or_raise(self, session_id: Optional[int] = None) -> InterviewSession:
        sid = session_id if session_id is not None else self._active_session_id
        if sid is None:
            raise ValueError("No active interview session. Call start_session(company_id) first.")
        row = self.session.query(InterviewSession).filter_by(id=sid).first()
        if row is None:
            raise ValueError(f"InterviewSession id={sid} not found.")
        return row

    def _get_ordered_qa(self, session_id: int) -> list[InterviewQA]:
        return (
            self.session.query(InterviewQA)
            .filter_by(session_id=session_id)
            .order_by(InterviewQA.order_index.asc(), InterviewQA.id.asc())
            .all()
        )

    def _get_profile_facts(self, company_id: int) -> list[ProfileFact]:
        return (
            self.session.query(ProfileFact)
            .filter_by(company_id=company_id)
            .order_by(ProfileFact.id.asc())
            .all()
        )

    def _get_founder_facts(self, session_id: int) -> list[FounderFact]:
        return (
            self.session.query(FounderFact)
            .filter_by(session_id=session_id)
            .order_by(FounderFact.id.asc())
            .all()
        )

    @staticmethod
    def _plan_order(interview_session: InterviewSession) -> list[str]:
        plan = interview_session.plan_json or {}
        order = [a for a in plan.get("recommended_order", []) if a in AREA_BY_KEY]
        for key in ALL_AREA_KEYS:
            if key not in order:
                order.append(key)
        return order

    @staticmethod
    def _append_session_note(interview_session: InterviewSession, note: str) -> None:
        existing = (interview_session.notes or "").strip()
        interview_session.notes = f"{existing}\n{note}".strip() if existing else note

    @staticmethod
    def _verified_values_for_area(profile_facts: Sequence[ProfileFact], area_key: str) -> list[str]:
        spec = AREA_BY_KEY.get(area_key)
        if spec is None:
            return []
        related = set(spec.related_profile_fields)
        return [
            pf.value
            for pf in profile_facts
            if pf.field in related and pf.status in ("verified", "founder_edited") and pf.value
        ]

    @staticmethod
    def _serialize_qa(qa: InterviewQA, question_limit: int) -> dict[str, Any]:
        area_spec = AREA_BY_KEY.get(qa.target_area)
        return {
            "id": qa.id,
            "session_id": qa.session_id,
            "order_index": qa.order_index,
            "question_number": qa.order_index,
            "question_limit": question_limit,
            "parent_qa_id": qa.parent_qa_id,
            "question_text": qa.question_text,
            "why_we_ask": qa.why_we_ask,
            "example_answer": qa.example_answer,
            "target_area": qa.target_area,
            "target_area_label": area_spec.label if area_spec else qa.target_area,
            "grounding_fact_ids": list(qa.grounding_fact_ids or []),
            "answer_text": qa.answer_text,
            "status": qa.status,
            "is_followup": qa.is_followup,
            "areas_covered_by_answer": list(qa.areas_covered_by_answer or []),
            "is_vague": qa.is_vague,
            "copied_from_example": bool(qa.copied_from_example),
            "possibly_stale": qa.possibly_stale,
        }

    # ------------------------------------------------------------------
    # Public API: session start / resume / state
    # ------------------------------------------------------------------

    def start_session(
        self,
        company_id: int,
        force_new: bool = False,
        question_limit: int = 10,
    ) -> dict[str, Any]:
        """Start a new interview session or resume an existing in_progress session."""
        turn_t0 = time.perf_counter()
        company = self.session.query(Company).filter_by(id=company_id).first()
        if company is None:
            raise ValueError(f"Company with id={company_id} does not exist.")

        profile_facts = self._get_profile_facts(company_id)
        if not profile_facts:
            raise ValueError(
                f"Company id={company_id} ({company.name}) has no stored research profile. "
                "Run Step 2 research first."
            )

        in_progress = (
            self.session.query(InterviewSession)
            .filter_by(company_id=company_id, status="in_progress")
            .order_by(InterviewSession.id.desc())
            .all()
        )

        if in_progress and not force_new:
            existing = in_progress[0]
            if not existing.plan_json:
                try:
                    existing.plan_json = build_interview_plan(company, profile_facts, self.llm_client)
                except (LLMRateLimitError, LLMError) as exc:
                    self.session.rollback()
                    raise InterviewTemporarilyUnavailable(
                        f"AI service unavailable while generating interview plan: {exc}"
                    ) from exc
                self.session.commit()
            self._active_session_id = existing.id
            logger.info(
                "Resuming in_progress interview session %s for company %s (%.2fs)",
                existing.id,
                company.name,
                time.perf_counter() - turn_t0,
            )
            return self.get_state(existing.id)

        if in_progress and force_new:
            now = _utc_now()
            for old_sess in in_progress:
                old_sess.status = "abandoned"
                old_sess.completed_at = now
            self.session.commit()

        try:
            plan_json = build_interview_plan(company, profile_facts, self.llm_client)
        except (LLMRateLimitError, LLMError) as exc:
            self.session.rollback()
            raise InterviewTemporarilyUnavailable(
                f"AI service unavailable while generating interview plan: {exc}"
            ) from exc

        new_session = InterviewSession(
            company_id=company_id,
            status="in_progress",
            started_at=_utc_now(),
            question_limit=question_limit,
            plan_json=plan_json,
        )
        self.session.add(new_session)
        self.session.commit()
        self._active_session_id = new_session.id
        logger.info(
            "Started new interview session %s for company %s in %.2fs",
            new_session.id,
            company.name,
            time.perf_counter() - turn_t0,
        )
        return self.get_state(new_session.id)

    def get_state(self, session_id: Optional[int] = None) -> dict[str, Any]:
        """Return session counts, per-area coverage, remaining questions, and flags."""
        sess = self._get_session_or_raise(session_id)
        qa_items = self._get_ordered_qa(sess.id)
        founder_facts = self._get_founder_facts(sess.id)
        coverage = compute_area_coverage(
            qa_items, min_answer_words=self.settings.interview_min_answer_words
        )

        asked_count = len(qa_items)
        answered_count = sum(1 for q in qa_items if q.status == "answered")
        skipped_count = sum(1 for q in qa_items if q.status == "skipped")
        pending_count = sum(1 for q in qa_items if q.status == "asked")
        remaining_questions = max(0, sess.question_limit - asked_count)

        uncovered = [a for a, st in coverage.items() if st == AREA_STATUS_UNCOVERED]
        covered = [a for a, st in coverage.items() if st == AREA_STATUS_COVERED]
        skipped = [a for a, st in coverage.items() if st == AREA_STATUS_SKIPPED]
        partial = [a for a, st in coverage.items() if st == AREA_STATUS_PARTIAL]
        pending_q = next((q for q in qa_items if q.status == "asked"), None)
        if pending_q is not None and not pending_q.is_followup and pending_q.target_area in uncovered:
            effective_uncovered = max(0, len(uncovered) - 1)
        else:
            effective_uncovered = len(uncovered)
        slack = max(0, remaining_questions - effective_uncovered)

        return {
            "session_id": sess.id,
            "company_id": sess.company_id,
            "status": sess.status,
            "question_limit": sess.question_limit,
            "questions_asked": asked_count,
            "questions_answered": answered_count,
            "questions_skipped": skipped_count,
            "questions_pending": pending_count,
            "remaining_questions": remaining_questions,
            "slack": slack,
            "area_status": coverage,
            "total_areas": len(ALL_AREA_KEYS),
            "covered_count": len(covered),
            "partially_covered_count": len(partial),
            "skipped_count": len(skipped),
            "uncovered_count": len(uncovered),
            "active_founder_facts_count": sum(1 for f in founder_facts if not f.superseded),
            "conflicts_count": sum(
                1 for f in founder_facts if not f.superseded and f.conflicts_with_fact_id is not None
            ),
            "has_stale_qa": any(q.possibly_stale for q in qa_items),
            "notes": sess.notes,
        }

    def get_qa_history(self, session_id: Optional[int] = None) -> list[dict[str, Any]]:
        """Return ordered Q&A items for the session (for /history and list_qa)."""
        sess = self._get_session_or_raise(session_id)
        return [self._serialize_qa(q, sess.question_limit) for q in self._get_ordered_qa(sess.id)]

    # ------------------------------------------------------------------
    # Question generation & validation helpers
    # ------------------------------------------------------------------

    def _next_target_area(
        self,
        sess: InterviewSession,
        qa_items: Sequence[InterviewQA],
        coverage: dict[str, AreaStatus],
    ) -> tuple[Optional[str], bool, Optional[int]]:
        """Choose the next target area strictly in code from plan order & coverage.

        Prefers uncovered areas that have not yet been asked (so an area left uncovered
        via 'submit as is' doesn't block remaining areas).
        Returns (target_area, is_followup_flag, parent_qa_id).
        """
        plan_order = self._plan_order(sess)
        asked_areas = {q.target_area for q in qa_items}
        unasked_uncovered = [
            a for a in plan_order if coverage[a] == AREA_STATUS_UNCOVERED and a not in asked_areas
        ]
        if unasked_uncovered:
            return unasked_uncovered[0], False, None

        partial_no_fu = [
            a
            for a in plan_order
            if coverage[a] == AREA_STATUS_PARTIAL
            and not any(q.is_followup and q.target_area == a for q in qa_items)
        ]
        if partial_no_fu:
            area = partial_no_fu[0]
            parent_id = next(
                (q.id for q in reversed(qa_items) if q.target_area == area and q.status == "answered"),
                None,
            )
            return area, True, parent_id

        uncovered = [a for a in plan_order if coverage[a] == AREA_STATUS_UNCOVERED]
        if uncovered:
            return uncovered[0], False, None

        return None, False, None

    def _validate_and_finalize_question(
        self,
        sess: InterviewSession,
        company: Company,
        profile_facts: Sequence[ProfileFact],
        qa_items: Sequence[InterviewQA],
        founder_facts: Sequence[FounderFact],
        coverage: dict[str, AreaStatus],
        candidate: Optional[GeneratedQuestion],
        expected_area: str,
        allow_followup: bool,
    ) -> GeneratedQuestion:
        """Validate candidate question and regenerate (or fall back) if any guardrail fails."""
        valid_fact_ids = {pf.id for pf in profile_facts} | {
            ff.id for ff in founder_facts if not ff.superseded
        }
        previous_questions = [q.question_text for q in qa_items]
        allowed_corpus = build_allowed_corpus(profile_facts, qa_items, founder_facts)
        verified_area_vals = self._verified_values_for_area(profile_facts, expected_area)

        if candidate is not None:
            reasons = validate_candidate_question(
                candidate=candidate,
                expected_area=expected_area,
                allow_followup=allow_followup,
                valid_fact_ids=valid_fact_ids,
                previous_questions=previous_questions,
                allowed_corpus=allowed_corpus,
                company_name=company.name,
                verified_area_values=verified_area_vals,
                similarity_threshold=self.similarity_threshold,
            )
            if not reasons:
                return candidate
        else:
            reasons = ["LLM returned no next_question despite remaining budget."]

        final_q, warning_note = regenerate_question_with_feedback(
            company=company,
            profile_facts=profile_facts,
            plan_json=sess.plan_json or {},
            qa_items=qa_items,
            founder_facts=founder_facts,
            coverage=coverage,
            expected_area=expected_area,
            allow_followup=allow_followup,
            initial_candidate=candidate,
            initial_reasons=reasons,
            previous_questions=previous_questions,
            verified_area_values=verified_area_vals,
            llm_client=self.llm_client,
            similarity_threshold=self.similarity_threshold,
            max_retries=2,
            question_limit=sess.question_limit,
        )
        if warning_note:
            self._append_session_note(sess, warning_note)
        return final_q.model_copy(
            update={"example_answer": normalize_example_answer(final_q.example_answer)}
        )

    def _persist_enforced_extraction(
        self,
        sess: InterviewSession,
        qa: InterviewQA,
        enforced: EnforcedExtraction,
    ) -> list[FounderFact]:
        """Store validated FounderFacts and update QA coverage/vagueness metadata."""
        areas_covered = list(enforced.areas_covered)
        has_verified_facts = len(enforced.facts) > 0

        # Never allow an area to be marked covered without at least one quote-verified fact.
        effective_vague = bool(enforced.is_vague) or (not has_verified_facts)
        if not effective_vague and qa.target_area not in areas_covered:
            areas_covered.append(qa.target_area)
        elif not has_verified_facts:
            areas_covered = []

        qa.areas_covered_by_answer = areas_covered
        qa.is_vague = effective_vague

        created_facts: list[FounderFact] = []
        for idx, fact in enumerate(enforced.facts):
            conflict = enforced.fact_conflict_map.get(idx)
            ff = FounderFact(
                company_id=sess.company_id,
                session_id=sess.id,
                qa_id=qa.id,
                category=fact.category,
                value=fact.value,
                supporting_quote=fact.supporting_quote,
                conflicts_with_fact_id=conflict.profile_fact_id if conflict else None,
                conflict_note=conflict.conflict_note if conflict else None,
                superseded=False,
            )
            self.session.add(ff)
            created_facts.append(ff)

        if enforced.discarded_facts_count > 0:
            self._append_session_note(
                sess,
                f"Q{qa.order_index}: discarded {enforced.discarded_facts_count} unverified fact(s).",
            )
        self.session.flush()
        return created_facts

    @staticmethod
    def _needs_extraction(qa: InterviewQA) -> bool:
        """Return True if an answered QA has not yet completed extraction (e.g. after LLM failure)."""
        if qa.status != "answered":
            return False
        if qa.founder_facts:
            return False
        if qa.areas_covered_by_answer:
            return False
        if qa.is_vague:
            return False
        return True

    def _generate_next_question_only(
        self,
        sess: InterviewSession,
        company: Company,
        profile_facts: Sequence[ProfileFact],
        qa_items: Sequence[InterviewQA],
        founder_facts: Sequence[FounderFact],
        expected_area: str,
        allow_followup: bool,
        parent_qa_id: Optional[int],
    ) -> InterviewQA:
        """Generate, validate, and store a question using QUESTION_ONLY_SYSTEM_PROMPT."""
        coverage = compute_area_coverage(
            qa_items, min_answer_words=self.settings.interview_min_answer_words
        )
        if not qa_items:
            sys_p, usr_p = build_first_question_prompts(
                company=company,
                profile_facts=profile_facts,
                plan_json=sess.plan_json or {},
                coverage=coverage,
                target_area=expected_area,
                question_limit=sess.question_limit,
            )
        else:
            area_spec = AREA_BY_KEY[expected_area]
            next_num = len(qa_items) + 1
            remaining = max(0, sess.question_limit - len(qa_items))
            sys_p = QUESTION_ONLY_SYSTEM_PROMPT
            usr_p = (
                f"Company: {company.name}\n"
                f"Website: {str(company.website_url)}\n"
                f"Question Number: {next_num} of {sess.question_limit}\n"
                f"Remaining Questions (including this one): {remaining}\n"
                f"TARGET_AREA: {expected_area} ({area_spec.label}: {area_spec.description})\n"
                f"FOLLOWUP_ALLOWED: {'true' if allow_followup else 'false'}\n\n"
                f"Coverage Status:\n{format_coverage_status(coverage)}\n\n"
                f"Interview Plan:\n{format_plan_for_prompt(sess.plan_json or {}, expected_area)}\n\n"
                f"Previous Q&A History:\n{format_qa_history(qa_items)}\n\n"
                f"Founder Facts Extracted So Far:\n{format_founder_facts(founder_facts)}\n\n"
                f"Website Profile Facts:\n{format_profile_facts_for_prompt(profile_facts)}"
            )

        try:
            candidate = self.llm_client.complete_json(
                system=sys_p,
                user=usr_p,
                schema=GeneratedQuestion,
                model="main",
            )
            final_q = self._validate_and_finalize_question(
                sess=sess,
                company=company,
                profile_facts=profile_facts,
                qa_items=qa_items,
                founder_facts=founder_facts,
                coverage=coverage,
                candidate=candidate,
                expected_area=expected_area,
                allow_followup=allow_followup,
            )
        except InterviewTemporarilyUnavailable:
            raise
        except (LLMRateLimitError, LLMError) as exc:
            self.session.rollback()
            logger.warning("LLM failure generating next question for session %s: %s", sess.id, exc)
            raise InterviewTemporarilyUnavailable(
                f"AI service unavailable while generating question: {exc}"
            ) from exc
        new_qa = InterviewQA(
            session_id=sess.id,
            order_index=len(qa_items) + 1,
            parent_qa_id=parent_qa_id,
            question_text=final_q.question_text,
            why_we_ask=final_q.why_we_ask,
            example_answer=final_q.example_answer,
            target_area=expected_area,
            grounding_fact_ids=list(final_q.grounding_fact_ids),
            status="asked",
            is_followup=bool(final_q.is_followup and allow_followup),
        )
        self.session.add(new_qa)
        self.session.commit()
        return new_qa

    def _complete_session(self, sess: InterviewSession) -> dict[str, Any]:
        sess.status = "completed"
        sess.completed_at = _utc_now()
        self.session.commit()
        return {
            "completed": True,
            "needs_clarification": False,
            "question": None,
            "state": self.get_state(sess.id),
        }

    def _process_pending_answered_turn(
        self,
        sess: InterviewSession,
        target_qa: InterviewQA,
    ) -> dict[str, Any]:
        """Run combined extract + next-question (or retry pending next-question) for target_qa."""
        company = self.session.query(Company).filter_by(id=sess.company_id).one()
        profile_facts = self._get_profile_facts(sess.company_id)
        all_qa = self._get_ordered_qa(sess.id)
        prior_qa = [q for q in all_qa if q.id != target_qa.id]
        founder_facts = self._get_founder_facts(sess.id)
        plan_order = self._plan_order(sess)

        remaining_after = max(0, sess.question_limit - len(all_qa))
        coverage_before = compute_area_coverage(
            prior_qa, min_answer_words=self.settings.interview_min_answer_words
        )

        # Determine non-followup target area & potential follow-up permission before LLM call.
        uncovered_excluding_current = [
            a for a in plan_order if coverage_before[a] == AREA_STATUS_UNCOVERED and a != target_qa.target_area
        ]
        next_non_followup_area: Optional[str] = (
            uncovered_excluding_current[0] if uncovered_excluding_current else None
        )
        if next_non_followup_area is None and remaining_after > 0:
            partial_other = [
                a
                for a in plan_order
                if coverage_before[a] == AREA_STATUS_PARTIAL
                and a != target_qa.target_area
                and not any(q.is_followup and q.target_area == a for q in prior_qa)
            ]
            if partial_other:
                next_non_followup_area = partial_other[0]

        had_prior_followup = any(
            q.is_followup and q.target_area == target_qa.target_area for q in prior_qa
        )
        followup_if_vague_allowed = (
            remaining_after > 0
            and (remaining_after - 1 >= len(uncovered_excluding_current))
            and not had_prior_followup
        )

        llm_next_candidate: Optional[GeneratedQuestion] = None

        if self._needs_extraction(target_qa):
            sys_p, usr_p = build_combined_turn_prompts(
                company=company,
                profile_facts=profile_facts,
                plan_json=sess.plan_json or {},
                prior_qa_items=prior_qa,
                latest_qa=target_qa,
                founder_facts=founder_facts,
                coverage_before_answer=coverage_before,
                remaining_questions_after_answer=remaining_after,
                next_non_followup_area=next_non_followup_area,
                followup_if_vague_allowed=followup_if_vague_allowed,
            )
            try:
                turn_resp = self.llm_client.complete_json(
                    system=sys_p,
                    user=usr_p,
                    schema=InterviewTurnResponse,
                    model="main",
                )
            except (LLMRateLimitError, LLMError) as exc:
                self.session.rollback()
                logger.warning("LLM failure processing answer for session %s: %s", sess.id, exc)
                raise InterviewTemporarilyUnavailable(
                    f"AI service unavailable while processing answer: {exc}"
                ) from exc
            enforced = enforce_extraction_safety(
                extraction=turn_resp.extraction,
                answer_text=target_qa.answer_text or "",
                target_area=target_qa.target_area,
                profile_facts=profile_facts,
            )
            self._persist_enforced_extraction(sess, target_qa, enforced)
            self.session.commit()
            llm_next_candidate = turn_resp.next_question
            founder_facts = self._get_founder_facts(sess.id)

        # Reload QA list and enforce question limit & coverage guarantees.
        all_qa = self._get_ordered_qa(sess.id)
        remaining_after = max(0, sess.question_limit - len(all_qa))
        if remaining_after <= 0:
            # Rule 2a: Never generate an 11th question, even if LLM returned one.
            return self._complete_session(sess)

        coverage_after = compute_area_coverage(
            all_qa, min_answer_words=self.settings.interview_min_answer_words
        )
        uncovered_after = [a for a in plan_order if coverage_after[a] == AREA_STATUS_UNCOVERED]
        had_prior_followup = any(
            q.is_followup and q.target_area == target_qa.target_area for q in all_qa if q.id != target_qa.id
        ) or bool(target_qa.is_followup)

        # Follow-up permission strictly enforced in code (Rule 2c).
        followup_permitted = (
            bool(target_qa.is_vague)
            and (remaining_after - 1 >= len(uncovered_after))
            and not any(q.is_followup and q.target_area == target_qa.target_area for q in all_qa)
        )

        parent_qa_id: Optional[int] = None
        allow_followup = False
        if llm_next_candidate is not None and llm_next_candidate.is_followup and followup_permitted:
            expected_area = target_qa.target_area
            allow_followup = True
            parent_qa_id = target_qa.id
        elif uncovered_after:
            expected_area = uncovered_after[0]
        else:
            partial_no_fu = [
                a
                for a in plan_order
                if coverage_after[a] == AREA_STATUS_PARTIAL
                and not any(q.is_followup and q.target_area == a for q in all_qa)
            ]
            if not partial_no_fu:
                return self._complete_session(sess)
            expected_area = partial_no_fu[0]
            if expected_area == target_qa.target_area:
                allow_followup = True
                parent_qa_id = target_qa.id

        if llm_next_candidate is not None:
            try:
                final_q = self._validate_and_finalize_question(
                    sess=sess,
                    company=company,
                    profile_facts=profile_facts,
                    qa_items=all_qa,
                    founder_facts=founder_facts,
                    coverage=coverage_after,
                    candidate=llm_next_candidate,
                    expected_area=expected_area,
                    allow_followup=allow_followup,
                )
            except InterviewTemporarilyUnavailable:
                raise
            except (LLMRateLimitError, LLMError) as exc:
                self.session.rollback()
                logger.warning("LLM failure regenerating question for session %s: %s", sess.id, exc)
                raise InterviewTemporarilyUnavailable(
                    f"AI service unavailable while generating next question: {exc}"
                ) from exc
            new_qa = InterviewQA(
                session_id=sess.id,
                order_index=len(all_qa) + 1,
                parent_qa_id=parent_qa_id,
                question_text=final_q.question_text,
                why_we_ask=final_q.why_we_ask,
                example_answer=final_q.example_answer,
                target_area=expected_area,
                grounding_fact_ids=list(final_q.grounding_fact_ids),
                status="asked",
                is_followup=bool(final_q.is_followup and allow_followup),
            )
            self.session.add(new_qa)
            self.session.commit()
        else:
            # Recovery path when extraction previously succeeded but question generation failed.
            new_qa = self._generate_next_question_only(
                sess=sess,
                company=company,
                profile_facts=profile_facts,
                qa_items=all_qa,
                founder_facts=founder_facts,
                expected_area=expected_area,
                allow_followup=allow_followup,
                parent_qa_id=parent_qa_id,
            )

        return {
            "completed": False,
            "needs_clarification": False,
            "question": self._serialize_qa(new_qa, sess.question_limit),
            "state": self.get_state(sess.id),
        }

    # ------------------------------------------------------------------
    # Public API: interview loop
    # ------------------------------------------------------------------

    def get_current_question(self, session_id: Optional[int] = None) -> Optional[dict[str, Any]]:
        """Return the pending unanswered question, generating Q1 (or recovering after error) if needed."""
        turn_t0 = time.perf_counter()
        sess = self._get_session_or_raise(session_id)
        if sess.status != "in_progress":
            return None

        qa_items = self._get_ordered_qa(sess.id)
        pending = next((q for q in qa_items if q.status == "asked"), None)
        if pending is not None:
            return self._serialize_qa(pending, sess.question_limit)

        if len(qa_items) >= sess.question_limit:
            # If the final question was answered and extraction failed earlier, complete it first.
            if qa_items and self._needs_extraction(qa_items[-1]):
                self._process_pending_answered_turn(sess, qa_items[-1])
            else:
                self._complete_session(sess)
            return None

        # Recover if the previous submit_answer saved an answer before an LLM failure.
        if qa_items and qa_items[-1].status == "answered":
            turn_res = self._process_pending_answered_turn(sess, qa_items[-1])
            logger.info("Interview turn 'get_current_question(recover_answer)' took %.2fs", time.perf_counter() - turn_t0)
            return turn_res["question"]

        company = self.session.query(Company).filter_by(id=sess.company_id).one()
        profile_facts = self._get_profile_facts(sess.company_id)
        founder_facts = self._get_founder_facts(sess.id)
        coverage = compute_area_coverage(
            qa_items, min_answer_words=self.settings.interview_min_answer_words
        )
        expected_area, allow_followup, parent_qa_id = self._next_target_area(sess, qa_items, coverage)
        if expected_area is None:
            self._complete_session(sess)
            return None

        new_qa = self._generate_next_question_only(
            sess=sess,
            company=company,
            profile_facts=profile_facts,
            qa_items=qa_items,
            founder_facts=founder_facts,
            expected_area=expected_area,
            allow_followup=allow_followup,
            parent_qa_id=parent_qa_id,
        )
        logger.info("Interview turn 'get_current_question' took %.2fs", time.perf_counter() - turn_t0)
        return self._serialize_qa(new_qa, sess.question_limit)

    def submit_answer(
        self,
        text: str,
        session_id: Optional[int] = None,
        force_submit: bool = False,
    ) -> dict[str, Any]:
        """Save the founder's answer first, then extract facts and produce next question (or complete).

        - Recognized skip phrases ('skip', '/skip', 'pass', 'skip this', 'skip it')
          delegate to skip_current_question() without calling extraction.
        - Unknown slash commands raise ValueError and are never saved.
        - Answers resembling the example_answer or short/filler answers return
          {'needs_clarification': True, ...} without calling the LLM or consuming budget,
          unless force_submit=True (saves answer with is_vague=True / copied_from_example
          and leaves the area uncovered without calling extraction LLM).
        """
        turn_t0 = time.perf_counter()
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Answer text cannot be empty. Use skip_current_question() to skip.")

        if is_skip_command(cleaned):
            return self.skip_current_question(session_id=session_id)

        if cleaned.startswith("/"):
            raise ValueError(
                f"Unknown command '{cleaned}'. Valid commands: /skip, /why, /status, /quit, /history."
            )

        sess = self._get_session_or_raise(session_id)
        if sess.status != "in_progress":
            raise ValueError(f"Interview session {sess.id} is already '{sess.status}'.")

        qa_items = self._get_ordered_qa(sess.id)
        pending = next((q for q in qa_items if q.status == "asked"), None)

        if pending is not None:
            copied, sim_score = is_copied_from_example(
                cleaned,
                pending.example_answer,
                threshold=self.settings.example_answer_similarity_threshold,
            )
            if copied and not force_submit:
                return {
                    "completed": False,
                    "needs_clarification": True,
                    "clarification_reason": "copied_example",
                    "clarification_message": (
                        "This looks like the example answer. Please describe your actual situation, or skip."
                    ),
                    "similarity_score": sim_score,
                    "question": self._serialize_qa(pending, sess.question_limit),
                    "state": self.get_state(sess.id),
                }

            non_info, reason = is_non_informative_answer(
                cleaned, min_words=self.settings.interview_min_answer_words
            )
            if non_info and not force_submit:
                return {
                    "completed": False,
                    "needs_clarification": True,
                    "clarification_reason": reason,
                    "clarification_message": reason,
                    "question": self._serialize_qa(pending, sess.question_limit),
                    "state": self.get_state(sess.id),
                }

            # Rule 2j: Persist the answer BEFORE calling the LLM so it is never lost on failure.
            now = _utc_now()
            pending.answer_text = cleaned
            pending.status = "answered"
            pending.answered_at = now
            if (copied or non_info) and force_submit:
                pending.is_vague = True
                pending.copied_from_example = bool(copied)
                pending.areas_covered_by_answer = []
                self.session.commit()

                all_qa = self._get_ordered_qa(sess.id)
                if len(all_qa) >= sess.question_limit:
                    res = self._complete_session(sess)
                    logger.info("Interview turn 'submit_answer(force_submit)' took %.2fs", time.perf_counter() - turn_t0)
                    return res

                coverage = compute_area_coverage(
                    all_qa, min_answer_words=self.settings.interview_min_answer_words
                )
                expected_area, allow_followup, parent_qa_id = self._next_target_area(
                    sess, all_qa, coverage
                )
                if expected_area is None:
                    res = self._complete_session(sess)
                    logger.info("Interview turn 'submit_answer(force_submit)' took %.2fs", time.perf_counter() - turn_t0)
                    return res

                company = self.session.query(Company).filter_by(id=sess.company_id).one()
                profile_facts = self._get_profile_facts(sess.company_id)
                founder_facts = self._get_founder_facts(sess.id)
                new_qa = self._generate_next_question_only(
                    sess=sess,
                    company=company,
                    profile_facts=profile_facts,
                    qa_items=all_qa,
                    founder_facts=founder_facts,
                    expected_area=expected_area,
                    allow_followup=allow_followup,
                    parent_qa_id=parent_qa_id,
                )
                logger.info("Interview turn 'submit_answer(force_submit)' took %.2fs", time.perf_counter() - turn_t0)
                return {
                    "completed": False,
                    "needs_clarification": False,
                    "question": self._serialize_qa(new_qa, sess.question_limit),
                    "state": self.get_state(sess.id),
                }

            self.session.commit()
            target_qa = pending
        elif qa_items and qa_items[-1].status == "answered":
            # Retry path after a previous submit_answer failed mid-LLM call: do not duplicate answer.
            target_qa = qa_items[-1]
            logger.info(
                "Retrying pending LLM step for already-saved Q%s in session %s without duplicating answer.",
                target_qa.order_index,
                sess.id,
            )
        else:
            raise ValueError("No pending question to answer. Call get_current_question() first.")

        res = self._process_pending_answered_turn(sess, target_qa)
        logger.info("Interview turn 'submit_answer' took %.2fs", time.perf_counter() - turn_t0)
        return res

    def skip_current_question(self, session_id: Optional[int] = None) -> dict[str, Any]:
        """Mark the current pending question as skipped and advance without sending answer text to LLM."""
        turn_t0 = time.perf_counter()
        sess = self._get_session_or_raise(session_id)
        if sess.status != "in_progress":
            raise ValueError(f"Interview session {sess.id} is already '{sess.status}'.")

        qa_items = self._get_ordered_qa(sess.id)
        pending = next((q for q in qa_items if q.status == "asked"), None)
        if pending is not None:
            pending.status = "skipped"
            pending.answer_text = None
            pending.answered_at = _utc_now()
            self.session.commit()
        elif qa_items and qa_items[-1].status == "skipped":
            logger.info(
                "Retrying next question after already-saved skip on Q%s in session %s.",
                qa_items[-1].order_index,
                sess.id,
            )
        else:
            raise ValueError("No pending question to skip.")

        qa_items = self._get_ordered_qa(sess.id)
        if len(qa_items) >= sess.question_limit:
            res = self._complete_session(sess)
            logger.info("Interview turn 'skip_current_question' took %.2fs", time.perf_counter() - turn_t0)
            return res

        coverage = compute_area_coverage(
            qa_items, min_answer_words=self.settings.interview_min_answer_words
        )
        expected_area, allow_followup, parent_qa_id = self._next_target_area(sess, qa_items, coverage)
        if expected_area is None:
            res = self._complete_session(sess)
            logger.info("Interview turn 'skip_current_question' took %.2fs", time.perf_counter() - turn_t0)
            return res

        company = self.session.query(Company).filter_by(id=sess.company_id).one()
        profile_facts = self._get_profile_facts(sess.company_id)
        founder_facts = self._get_founder_facts(sess.id)
        new_qa = self._generate_next_question_only(
            sess=sess,
            company=company,
            profile_facts=profile_facts,
            qa_items=qa_items,
            founder_facts=founder_facts,
            expected_area=expected_area,
            allow_followup=allow_followup,
            parent_qa_id=parent_qa_id,
        )
        logger.info("Interview turn 'skip_current_question' took %.2fs", time.perf_counter() - turn_t0)
        return {
            "completed": False,
            "needs_clarification": False,
            "question": self._serialize_qa(new_qa, sess.question_limit),
            "state": self.get_state(sess.id),
        }

    # ------------------------------------------------------------------
    # Public API: editing & revision history
    # ------------------------------------------------------------------

    def edit_answer(self, qa_id: int, new_text: str) -> dict[str, Any]:
        """Edit an existing answer, record revision, re-extract that answer, and flag stale later Q&As."""
        turn_t0 = time.perf_counter()
        cleaned = (new_text or "").strip()
        if not cleaned:
            raise ValueError("New answer text cannot be empty.")

        qa = self.session.query(InterviewQA).filter_by(id=qa_id).first()
        if qa is None:
            raise ValueError(f"InterviewQA id={qa_id} not found.")

        sess = self.session.query(InterviewSession).filter_by(id=qa.session_id).one()
        company = self.session.query(Company).filter_by(id=sess.company_id).one()
        profile_facts = self._get_profile_facts(company.id)

        old_text = qa.answer_text
        old_covered = set(qa.areas_covered_by_answer or [])
        old_covered.add(qa.target_area)

        revision = ProfileRevision(
            company_id=company.id,
            entity_type="interview_answer",
            entity_id=qa.id,
            field="answer_text",
            old_value=old_text,
            new_value=cleaned,
            reason="founder_edit",
            changed_at=_utc_now(),
        )
        self.session.add(revision)

        # Supersede previously extracted active facts for this QA.
        old_facts = (
            self.session.query(FounderFact)
            .filter_by(qa_id=qa.id, superseded=False)
            .all()
        )
        superseded_ids: set[int] = set()
        for ff in old_facts:
            ff.superseded = True
            superseded_ids.add(ff.id)

        qa.answer_text = cleaned
        qa.status = "answered"
        qa.answered_at = _utc_now()
        qa.areas_covered_by_answer = []
        qa.is_vague = False
        qa.copied_from_example = False
        self.session.commit()

        # Single LLM call to re-extract ONLY this answer (no new question generated).
        try:
            enforced = extract_from_answer_standalone(
                company=company,
                qa=qa,
                new_answer_text=cleaned,
                profile_facts=profile_facts,
                llm_client=self.llm_client,
            )
        except (LLMRateLimitError, LLMError) as exc:
            self.session.rollback()
            logger.warning("LLM failure during edit_answer for qa_id=%s: %s", qa.id, exc)
            raise InterviewTemporarilyUnavailable(
                f"AI service unavailable while re-extracting edited answer: {exc}"
            ) from exc
        logger.info("Interview turn 'edit_answer(qa_id=%s)' took %.2fs", qa.id, time.perf_counter() - turn_t0)
        new_facts = self._persist_enforced_extraction(sess, qa, enforced)

        new_covered = set(qa.areas_covered_by_answer or [])
        affected_areas = old_covered | new_covered

        # Mark later dependent Q&As as possibly_stale without regenerating them.
        later_qas = (
            self.session.query(InterviewQA)
            .filter(
                InterviewQA.session_id == sess.id,
                InterviewQA.order_index > qa.order_index,
            )
            .order_by(InterviewQA.order_index.asc())
            .all()
        )
        stale_qa_ids: list[int] = []
        for later in later_qas:
            grounding_ids = set(later.grounding_fact_ids or [])
            depends_on_facts = bool(grounding_ids & superseded_ids)
            same_area = later.target_area in affected_areas
            is_child = later.parent_qa_id == qa.id
            if depends_on_facts or same_area or is_child:
                later.possibly_stale = True
                stale_qa_ids.append(later.id)

        self.session.commit()

        all_qa = self._get_ordered_qa(sess.id)
        coverage = compute_area_coverage(
            all_qa, min_answer_words=self.settings.interview_min_answer_words
        )
        return {
            "revision_id": revision.id,
            "qa_id": qa.id,
            "old_value": old_text,
            "new_value": cleaned,
            "superseded_fact_ids": sorted(superseded_ids),
            "new_fact_ids": [f.id for f in new_facts],
            "possibly_stale_qa_ids": stale_qa_ids,
            "area_status": coverage,
        }

    def edit_profile_fact(
        self,
        fact_id: int,
        new_value: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """Edit a website-derived ProfileFact, recording a revision and marking status='founder_edited'."""
        cleaned = (new_value or "").strip()
        if not cleaned:
            raise ValueError("New profile fact value cannot be empty.")

        pf = self.session.query(ProfileFact).filter_by(id=fact_id).first()
        if pf is None:
            raise ValueError(f"ProfileFact id={fact_id} not found.")

        old_value = pf.value
        revision = ProfileRevision(
            company_id=pf.company_id,
            entity_type="profile_fact",
            entity_id=pf.id,
            field=pf.field,
            old_value=old_value,
            new_value=cleaned,
            reason=(reason or "founder_edit").strip(),
            changed_at=_utc_now(),
        )
        self.session.add(revision)

        pf.value = cleaned
        pf.status = "founder_edited"
        self.session.commit()

        return {
            "revision_id": revision.id,
            "fact_id": pf.id,
            "field": pf.field,
            "old_value": old_value,
            "new_value": pf.value,
            "status": pf.status,
            "reason": revision.reason,
            "changed_at": revision.changed_at.isoformat() if revision.changed_at else None,
        }

    def get_revision_history(self, company_id: int) -> list[dict[str, Any]]:
        """Return chronological change log for a company."""
        rows = (
            self.session.query(ProfileRevision)
            .filter_by(company_id=company_id)
            .order_by(ProfileRevision.changed_at.asc(), ProfileRevision.id.asc())
            .all()
        )
        return [
            {
                "id": r.id,
                "company_id": r.company_id,
                "entity_type": r.entity_type,
                "entity_id": r.entity_id,
                "field": r.field,
                "old_value": r.old_value,
                "new_value": r.new_value,
                "reason": r.reason,
                "changed_at": r.changed_at.isoformat() if r.changed_at else None,
            }
            for r in rows
        ]
