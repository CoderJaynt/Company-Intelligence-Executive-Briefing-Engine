"""LLM-guided page selection with strict allowlist validation and generic heuristic fallback."""

import logging
import re
from typing import Optional

from app.llm.client import LLMClient, LLMError
from app.research.links import normalize_url
from app.schemas import CandidateLink, PageSelectionResponse, SelectedPage

logger = logging.getLogger(__name__)

MAX_CANDIDATES_FOR_LLM = 150

HEURISTIC_KEYWORD_FAMILIES: list[tuple[str, tuple[str, ...], int]] = [
    ("about", ("about", "company", "overview", "mission"), 12),
    ("pricing", ("pricing", "plan", "plans"), 12),
    ("offerings", ("product", "products", "service", "services", "solution", "solutions", "platform", "features", "how-it-works"), 11),
    ("customers", ("customer", "customers", "case-study", "case-studies", "testimonial", "testimonials", "reviews"), 10),
    ("activity", ("blog", "news", "press"), 7),
    ("team_faq", ("faq", "team", "leadership", "partners"), 6),
    ("contact", ("contact",), 3),
]

SELECTOR_SYSTEM_PROMPT = """You are a research analyst selecting the most informative web pages from a company's website.
Pick up to {max_select} pages from the candidate list that best explain:
1. What the company does (business overview, about, mission)
2. Products or services offered
3. Target customers, case studies, or testimonials (credibility)
4. Pricing or business model
5. Positioning and differentiation
6. Recent news, press, or blog activity

Rules:
- Select ONLY URLs that appear verbatim in the provided candidate list. Do NOT invent or modify URLs.
- Prefer high-signal overview/product/pricing/customer/news pages over minor utility pages (privacy policy, terms, cookie notices).
- Return valid JSON matching:
  {{"selected_pages": [{{"url": "<exact candidate url>", "reason": "<short reason>"}}]}}"""


def heuristic_select_pages(
    candidates: list[CandidateLink],
    max_select: int,
) -> list[SelectedPage]:
    """Score candidate links using generic business-signal keywords and return top matches."""
    if max_select <= 0 or not candidates:
        return []

    scored: list[tuple[int, int, CandidateLink, list[str]]] = []
    for idx, link in enumerate(candidates):
        haystack = f"{link.url.lower()} {link.anchor_text.lower()}"
        tokens = set(re.findall(r"[a-z0-9-]+", haystack))
        score = 0
        matched: list[str] = []

        for family_name, keywords, weight in HEURISTIC_KEYWORD_FAMILIES:
            if any(kw in tokens or kw in link.url.lower() for kw in keywords):
                score += weight
                matched.append(family_name)

        # Slightly prefer homepage-linked pages and shallower URL paths on ties.
        if link.source == "homepage":
            score += 2
        depth = max(0, link.url.count("/") - 3)
        score -= min(depth, 4)

        # Penalize legal/boilerplate pages unless nothing else exists.
        if any(bp in tokens for bp in ("privacy", "terms", "cookie", "cookies", "legal", "gdpr")):
            score -= 10

        scored.append((score, -idx, link, matched))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: list[SelectedPage] = []
    for score, _neg_idx, link, matched in scored[:max_select]:
        reason = (
            f"Heuristic keyword match ({', '.join(matched[:4])})"
            if matched
            else f"Heuristic fallback (score={score}, source={link.source})"
        )
        selected.append(SelectedPage(url=link.url, reason=reason))
    return selected


def select_pages(
    candidates: list[CandidateLink],
    llm_client: Optional[LLMClient],
    max_select: int,
    company_name: str = "",
) -> list[SelectedPage]:
    """Select up to max_select high-value pages using the fast LLM, falling back to heuristics on failure."""
    if max_select <= 0 or not candidates:
        return []

    # Build lookup of valid candidate URLs (exact + normalized forms).
    canonical_by_norm: dict[str, str] = {}
    exact_set: set[str] = set()
    for c in candidates:
        exact_set.add(c.url)
        norm = normalize_url(c.url)
        if norm and norm not in canonical_by_norm:
            canonical_by_norm[norm] = c.url

    if llm_client is None:
        return heuristic_select_pages(candidates, max_select)

    capped_candidates = candidates[:MAX_CANDIDATES_FOR_LLM]
    lines = [
        f"- {c.url} | anchor: {c.anchor_text or '(none)'} | source: {c.source}"
        for c in capped_candidates
    ]
    user_prompt = (
        f"Company: {company_name or 'Unknown'}\n"
        f"Maximum pages to select: {max_select}\n\n"
        "Candidate URLs:\n" + "\n".join(lines)
    )
    system_prompt = SELECTOR_SYSTEM_PROMPT.format(max_select=max_select)

    try:
        response = llm_client.complete_json(
            system=system_prompt,
            user=user_prompt,
            schema=PageSelectionResponse,
            model="fast",
        )
    except (LLMError, Exception) as exc:
        logger.warning("LLM page selection failed (%s); falling back to heuristic selector.", exc)
        return heuristic_select_pages(candidates, max_select)

    validated: list[SelectedPage] = []
    seen_urls: set[str] = set()
    for item in response.selected_pages:
        # Convert HttpUrl (or str) to plain string for processing
        raw_url = str(item.url).strip()
        canonical_url: Optional[str] = None
        if raw_url in exact_set:
            canonical_url = raw_url
        else:
            norm = normalize_url(raw_url)
            if norm and norm in canonical_by_norm:
                canonical_url = canonical_by_norm[norm]

        if canonical_url is None:
            logger.warning("Rejected hallucinated URL from selector LLM: %s", raw_url)
            continue

        if canonical_url in seen_urls:
            continue
        seen_urls.add(canonical_url)
        validated.append(SelectedPage(url=canonical_url, reason=item.reason))
        if len(validated) >= max_select:
            break

    if not validated:
        logger.warning("Selector LLM returned no valid candidate URLs; using heuristic fallback.")
        return heuristic_select_pages(candidates, max_select)

    return validated
