"""Text similarity, quote verification, repetition detection, input hygiene, and grounding checks."""

from __future__ import annotations

import logging
import re
from typing import Iterable, Optional

from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

SKIP_PHRASES = frozenset({"skip", "/skip", "pass", "skip this", "skip it"})

FILLER_ANSWERS = frozenset(
    {
        "i know",
        "idk",
        "i don't know",
        "i dont know",
        "dont know",
        "don't know",
        "not sure",
        "unsure",
        "yes",
        "no",
        "ok",
        "okay",
        "later",
        "n/a",
        "na",
        "none",
        "nothing",
        "maybe",
        "same",
        "pass",
        "skip",
    }
)

# Common acronyms and sentence/domain words that should not trigger false entity flags.
_ALLOWED_UPPER_TOKENS = frozenset(
    {
        "I",
        "AI",
        "ML",
        "B2B",
        "B2C",
        "D2C",
        "SaaS",
        "API",
        "APIs",
        "KPI",
        "KPIs",
        "OKR",
        "OKRs",
        "ROI",
        "CRM",
        "ERP",
        "CEO",
        "CFO",
        "CTO",
        "COO",
        "VP",
        "US",
        "USA",
        "UK",
        "EU",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "FAQ",
        "ARR",
        "MRR",
        "CAC",
        "LTV",
        "NPS",
        "SEO",
        "SMB",
        "SMBs",
        "IT",
        "HR",
        "PR",
        "R&D",
        "UI",
        "UX",
        "SQL",
        "IoT",
        "FDA",
        "GDPR",
        "SOC2",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    }
)

_COMMON_STARTER_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "we",
        "our",
        "us",
        "they",
        "their",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "here",
        "there",
        "currently",
        "typically",
        "usually",
        "mostly",
        "mainly",
        "primarily",
        "generally",
        "historically",
        "today",
        "recently",
        "sometimes",
        "often",
        "for",
        "in",
        "on",
        "at",
        "by",
        "with",
        "without",
        "from",
        "over",
        "beyond",
        "besides",
        "given",
        "since",
        "when",
        "where",
        "while",
        "although",
        "however",
        "most",
        "some",
        "many",
        "few",
        "several",
        "both",
        "each",
        "every",
        "all",
        "no",
        "yes",
        "customers",
        "clients",
        "students",
        "users",
        "teams",
        "buyers",
        "partners",
        "competitors",
        "revenue",
        "pricing",
        "growth",
        "margins",
        "decisions",
        "metrics",
        "data",
        "illustrative",
        "share",
        "focus",
        "what",
        "how",
        "why",
        "which",
        "who",
        "could",
        "can",
        "do",
        "does",
        "did",
        "are",
        "is",
        "was",
        "were",
        "would",
        "should",
        "tell",
        "describe",
        "walk",
        "explain",
        "regarding",
    }
)

_CONFIRMATION_MARKERS = (
    "confirm",
    "still",
    "accurate",
    "correct",
    "currently",
    "changed",
    "update",
    "beyond",
    "besides",
    "apart from",
    "other than",
    "specifically",
    "break down",
    "breakdown",
    "which",
    "more detail",
    "revenue",
    "split",
    "share",
    "percentage",
    "margin",
    "pricing",
    "how much",
    "how do",
    "how does",
    "how is",
    "why do",
    "why did",
)

_FORBIDDEN_WHY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bthe\s+founder(?:'s|’s)?\b", "mentions 'the founder' instead of addressing you directly in second person"),
    (r"\b(?:previous|earlier|last|prior)\s+answers?\b", "mentions 'previous/earlier answer'"),
    (
        r"\b(?:your|the|earlier|previous|last)\s+answer\s+(?:was|is|seemed|lacked|felt)\b",
        "comments on the quality of an earlier answer",
    ),
    (
        r"\b(?:too\s+vague|was\s+vague|vague\s+answer|lacked\s+(?:detail|specifics|clarity)|insufficient\s+(?:detail|information)|unclear\s+answer|didn't\s+answer|did\s+not\s+answer)\b",
        "comments on earlier answer vagueness or quality",
    ),
    (
        r"^\s*(?:you\s+(?:need|should|must|have)\s+to\b|you\s+(?:should|must)\b|"
        r"please\s+(?:tell|explain|share|describe|provide|clarify)\b|"
        r"(?:tell|explain|share|describe|provide|give)\s+(?:us|me)\b)",
        "starts with an imperative command instead of a neutral explanation like 'We ask because...'",
    ),
)

_NEUTRAL_WHY_OPENERS: tuple[str, ...] = (
    "we ask because",
    "we're asking because",
    "we are asking because",
    "we ask this because",
    "we're asking this because",
    "this helps",
    "knowing ",
    "understanding ",
    "clarifies ",
    "clarifying ",
    "to understand ",
    "to clarify ",
    "to map ",
    "to identify ",
    "to capture ",
)


def normalize_whitespace_lower(text: str) -> str:
    """Collapse runs of whitespace and lowercase for comparison."""
    return re.sub(r"\s+", " ", text or "").strip().lower()


def is_skip_command(text: str) -> bool:
    """Return True if the input matches any recognized skip phrase (trimmed, case-insensitive)."""
    cleaned = normalize_whitespace_lower(text)
    return cleaned in SKIP_PHRASES


def is_non_informative_answer(text: str, min_words: int = 4) -> tuple[bool, Optional[str]]:
    """Code-only check detecting short or filler non-answers without calling the LLM."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return True, "Answer is empty."

    norm_filler = re.sub(r"[.!?]+$", "", cleaned.lower()).strip()
    if norm_filler in FILLER_ANSWERS:
        return True, f"Answer '{cleaned}' is a non-informative filler."

    words = cleaned.split()
    if len(words) < min_words:
        return (
            True,
            f"Answer has {len(words)} word(s), fewer than the minimum of {min_words} words.",
        )

    return False, None


def validate_why_we_ask(why_we_ask: str) -> list[str]:
    """Reject why_we_ask text that breaks neutral/second-person framing, uses imperatives, or critiques earlier answers."""
    text = (why_we_ask or "").strip()
    reasons: list[str] = []
    for pattern, desc in _FORBIDDEN_WHY_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            reasons.append(f"why_we_ask {desc}")

    lowered = text.lower()
    if lowered and not any(lowered.startswith(opener) for opener in _NEUTRAL_WHY_OPENERS):
        if not reasons:
            reasons.append(
                "why_we_ask must start with a neutral explanatory phrase such as 'We ask because...'"
            )
    return reasons


def strip_example_prefix(text: str) -> str:
    """Remove the 'Illustrative example (not real data):' prefix if present."""
    cleaned = (text or "").strip()
    prefix_lower = "illustrative example (not real data)"
    if cleaned.lower().startswith(prefix_lower):
        return cleaned[len(prefix_lower) :].lstrip(" :-").strip()
    return cleaned


def is_copied_from_example(
    answer_text: str,
    example_answer: str,
    threshold: float = 85.0,
) -> tuple[bool, float]:
    """Detect whether an answer closely copies the question's example_answer using token_set_ratio."""
    norm_ans = normalize_whitespace_lower(strip_example_prefix(answer_text))
    norm_ex = normalize_whitespace_lower(strip_example_prefix(example_answer))
    if not norm_ans or not norm_ex:
        return False, 0.0
    score = float(fuzz.token_set_ratio(norm_ans, norm_ex))
    return score >= threshold, score


def verify_supporting_quote(quote: str, answer_text: str, fuzzy_threshold: float = 85.0) -> bool:
    """Verify that a supporting quote is traceable to the founder's answer text.

    Uses whitespace- and case-insensitive substring matching, with fuzzy partial_ratio
    tolerance for quotes >= 15 characters.
    """
    norm_quote = normalize_whitespace_lower(quote)
    norm_answer = normalize_whitespace_lower(answer_text)
    if not norm_quote or not norm_answer:
        return False

    if norm_quote in norm_answer:
        return True

    if len(norm_quote) < 15:
        return False

    score = fuzz.partial_ratio(norm_quote, norm_answer)
    return score >= fuzzy_threshold


def check_question_repetition(
    candidate_question: str,
    previous_questions: Iterable[str],
    threshold: float = 80.0,
) -> tuple[bool, float, Optional[str]]:
    """Compare candidate_question against all prior questions using rapidfuzz.token_set_ratio.

    Returns (is_duplicate, max_similarity, closest_previous_question).
    """
    norm_candidate = normalize_whitespace_lower(candidate_question)
    if not norm_candidate:
        return True, 100.0, None

    max_score = 0.0
    closest: Optional[str] = None
    for prev in previous_questions:
        norm_prev = normalize_whitespace_lower(prev)
        if not norm_prev:
            continue
        score = float(fuzz.token_set_ratio(norm_candidate, norm_prev))
        if score > max_score:
            max_score = score
            closest = prev

    return max_score >= threshold, max_score, closest


def _strip_timeframe_phrases(text: str) -> str:
    """Remove generic 6-12 month planning phrases before checking numeric claims."""
    cleaned = re.sub(r"\b6\s*[-–to]+\s*12\s*months?\b", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bnext\s+(?:6|12)\s*months?\b", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def _normalize_entity_text(text: str) -> str:
    """Normalize apostrophes, possessives ('s), punctuation, and whitespace to lowercase words."""
    normalized = (text or "").replace("’", "'").replace("‘", "'").lower()
    normalized = re.sub(r"'s\b", "", normalized)
    normalized = re.sub(r"'", "", normalized)
    normalized = re.sub(r"[^a-z0-9\s-]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _normalize_entity_token(token: str) -> str:
    """Strip outer punctuation and trailing possessive 's / ' from a single token."""
    cleaned = (token or "").replace("’", "'").replace("‘", "'")
    cleaned = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9']+$", "", cleaned)
    cleaned = re.sub(r"'s$", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip("'")
    return cleaned.lower()


def _token_in_corpus(norm_tok: str, corpus_norm_str: str, corpus_tokens: set[str]) -> bool:
    if not norm_tok or len(norm_tok) <= 2:
        return True
    if norm_tok in corpus_tokens:
        return True
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(norm_tok)}(?![a-z0-9])", corpus_norm_str))


def find_ungrounded_claims(
    text: str,
    allowed_corpus: str,
    company_name: str = "",
    allow_timeframe: bool = True,
    allow_single_digits: bool = True,
    check_sentence_start_entities: bool = False,
) -> list[str]:
    """Detect numbers/percentages/currency or capitalized named entities not backed by corpus.

    - Normalizes possessives ('s, ') and punctuation before comparing.
    - Matches multi-word capitalized sequences (e.g. "Ivy League" -> "Ivy League's" and "League").
    - Treats lowercase hyphenated compounds as ordinary words, not named entities.
    Returns exact offending tokens/claims when rejected.
    """
    if not text:
        return []

    corpus_lower = normalize_whitespace_lower(allowed_corpus)
    corpus_norm_str = _normalize_entity_text(allowed_corpus)
    corpus_tokens: set[str] = set()
    for word in corpus_norm_str.split():
        corpus_tokens.add(word)
        if "-" in word:
            corpus_tokens.update(part for part in word.split("-") if part)

    company_norm = _normalize_entity_text(company_name)
    company_tokens = {tok for tok in company_norm.split() if len(tok) > 1}

    flagged: list[str] = []
    cleaned_text = _strip_timeframe_phrases(text) if allow_timeframe else text

    # 1. Check numeric / percentage / currency claims.
    num_matches = re.findall(
        r"(?:\$|€|£)?\b\d+(?:[,\.]\d+)*(?:\s?%|(?:\s?[kmbKMB]\b))?",
        cleaned_text,
    )
    for num in num_matches:
        raw_num = num.strip()
        digits = re.sub(r"[^0-9.]", "", raw_num)
        if not digits:
            continue
        has_unit = any(sym in raw_num for sym in ("$", "€", "£", "%", "k", "K", "m", "M", "b", "B"))
        if allow_single_digits and not has_unit and len(digits) == 1:
            continue
        if raw_num.lower() not in corpus_lower and digits not in corpus_lower:
            flagged.append(f"ungrounded number '{raw_num}'")

    # 2. Check capitalized named entities & multi-word sequences.
    sentences = re.split(r"[.?!\n]+", cleaned_text)
    for sent in sentences:
        raw_words = [
            re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9']+$", "", w)
            for w in sent.strip().split()
        ]
        raw_words = [w for w in raw_words if w]
        if not raw_words:
            continue

        # Identify indices of candidate capitalized words.
        # Lowercase words (including lowercase hyphenated compounds like "study-abroad") are skipped.
        start_idx = 0 if check_sentence_start_entities else 1
        idx = start_idx
        while idx < len(raw_words):
            word = raw_words[idx]
            if not word[0].isupper():
                idx += 1
                continue

            # Collect contiguous capitalized run for multi-word sequence matching.
            run_end = idx + 1
            while run_end < len(raw_words) and raw_words[run_end][0].isupper():
                run_end += 1

            run_tokens = raw_words[idx:run_end]
            run_norms = [_normalize_entity_token(t) for t in run_tokens]
            run_phrase = " ".join(n for n in run_norms if n)

            # Check if the multi-word phrase exists in corpus (e.g. "ivy league").
            if len(run_tokens) >= 2 and run_phrase and re.search(
                rf"(?<![a-z0-9]){re.escape(run_phrase)}(?![a-z0-9])",
                corpus_norm_str,
            ):
                idx = run_end
                continue

            # Otherwise validate each token in the run individually.
            for pos, tok in enumerate(run_tokens):
                actual_idx = idx + pos
                norm_tok = run_norms[pos]

                # Handle hyphenated capitalized tokens like "AI-driven" or "Non-profit".
                if "-" in tok:
                    sub_parts = tok.split("-")
                    for sub in sub_parts:
                        if not sub or not sub[0].isupper():
                            continue
                        sub_clean = re.sub(r"'s$", "", sub, flags=re.IGNORECASE).rstrip("'")
                        sub_norm = sub_clean.lower()
                        if (
                            sub_clean in _ALLOWED_UPPER_TOKENS
                            or sub_norm in company_tokens
                            or _token_in_corpus(sub_norm, corpus_norm_str, corpus_tokens)
                        ):
                            continue
                        flagged.append(f"ungrounded entity '{sub}'")
                    continue

                plain_tok = re.sub(r"'s$", "", tok, flags=re.IGNORECASE).rstrip("'")
                is_camel_brand = bool(re.search(r"[a-z][A-Z]", plain_tok))
                if actual_idx == 0 and not is_camel_brand and (
                    not check_sentence_start_entities or norm_tok in _COMMON_STARTER_WORDS
                ):
                    continue
                if (
                    plain_tok in _ALLOWED_UPPER_TOKENS
                    or norm_tok in company_tokens
                    or _token_in_corpus(norm_tok, corpus_norm_str, corpus_tokens)
                ):
                    continue
                flagged.append(f"ungrounded entity '{tok}'")

            idx = run_end

    return flagged


def is_redundant_with_verified_fact(
    question_text: str,
    verified_fact_values: Iterable[str],
    threshold: float = 78.0,
) -> bool:
    """Return True if the question appears to re-ask a fact already verified on the website
    without phrasing it as a confirmation or deeper follow-on inquiry.
    """
    q_lower = normalize_whitespace_lower(question_text)
    if not q_lower:
        return False

    if any(marker in q_lower for marker in _CONFIRMATION_MARKERS):
        return False

    for val in verified_fact_values:
        val_norm = normalize_whitespace_lower(val)
        if len(val_norm) < 20:
            continue
        score = float(fuzz.token_set_ratio(q_lower, val_norm))
        if score >= threshold:
            return True

    return False
