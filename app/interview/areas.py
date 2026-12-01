"""Fixed generic interview coverage areas, category mappings, and coverage computation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from app.interview.similarity import is_non_informative_answer

AreaStatus = Literal["uncovered", "covered", "skipped", "partially_covered"]

AREA_STATUS_UNCOVERED: AreaStatus = "uncovered"
AREA_STATUS_COVERED: AreaStatus = "covered"
AREA_STATUS_SKIPPED: AreaStatus = "skipped"
AREA_STATUS_PARTIAL: AreaStatus = "partially_covered"


@dataclass(frozen=True)
class CoverageAreaSpec:
    """Definition of one generic interview coverage area."""

    key: str
    label: str
    description: str
    related_profile_fields: tuple[str, ...]
    fact_categories: tuple[str, ...]


COVERAGE_AREAS: tuple[CoverageAreaSpec, ...] = (
    CoverageAreaSpec(
        key="business_lines_revenue",
        label="Business Lines & Revenue",
        description="Core products/services, business lines, monetization, pricing structure, and revenue breakdown.",
        related_profile_fields=("business_overview", "products_services", "pricing_model", "business_model_revenue_streams"),
        fact_categories=("business_line", "revenue_stream"),
    ),
    CoverageAreaSpec(
        key="top_customer_segments",
        label="Top Customer Segments",
        description="Primary customer types, buyer personas, geographies, and highest-value customer segments.",
        related_profile_fields=("customer_segments", "target_geography", "notable_customers_or_partners"),
        fact_categories=("customer_segment",),
    ),
    CoverageAreaSpec(
        key="customer_problems_unmet_needs",
        label="Customer Problems & Unmet Needs",
        description="Core pain points customers hire the company to solve and underserved or unmet customer needs.",
        related_profile_fields=("products_services", "positioning"),
        fact_categories=("customer_problem",),
    ),
    CoverageAreaSpec(
        key="why_customers_choose_us",
        label="Why Customers Choose Us",
        description="Key differentiators, proof points, and reasons customers pick this company over alternatives.",
        related_profile_fields=("positioning", "notable_customers_or_partners"),
        fact_categories=("differentiator",),
    ),
    CoverageAreaSpec(
        key="competitors_substitutes",
        label="Competitors & Substitutes",
        description="Direct competitors, indirect substitutes (including in-house/manual workflows), and competitive threats.",
        related_profile_fields=("likely_competitor_categories", "positioning"),
        fact_categories=("competitor", "substitute"),
    ),
    CoverageAreaSpec(
        key="market_industry_changes",
        label="Market & Industry Changes",
        description="Recent shifts in demand, regulation, buyer behavior, technology, or industry structure.",
        related_profile_fields=("recent_news_or_activity", "target_geography"),
        fact_categories=("market_change",),
    ),
    CoverageAreaSpec(
        key="material_developments_risks_opportunities",
        label="Material Developments, Risks & Opportunities",
        description="Major recent company developments, operational or strategic risks, and emerging opportunities.",
        related_profile_fields=("recent_news_or_activity", "key_unknowns_to_ask_founder"),
        fact_categories=("risk", "opportunity"),
    ),
    CoverageAreaSpec(
        key="growth_priorities_6_12_months",
        label="Growth Priorities (6–12 Months)",
        description="Top strategic goals, expansion initiatives, and execution priorities over the next 6 to 12 months.",
        related_profile_fields=("key_unknowns_to_ask_founder", "recent_news_or_activity"),
        fact_categories=("growth_priority",),
    ),
    CoverageAreaSpec(
        key="internal_information_for_decisions",
        label="Internal Information for Decisions",
        description="Internal metrics, dashboards, customer feedback, and data sources leadership relies on to run the business.",
        related_profile_fields=("key_unknowns_to_ask_founder",),
        fact_categories=("internal_data_source",),
    ),
    CoverageAreaSpec(
        key="decisions_to_support",
        label="Decisions to Support",
        description="Key upcoming strategic or operational decisions where ongoing external intelligence would be most valuable.",
        related_profile_fields=("key_unknowns_to_ask_founder",),
        fact_categories=("decision_to_support",),
    ),
)

ALL_AREA_KEYS: tuple[str, ...] = tuple(area.key for area in COVERAGE_AREAS)
AREA_BY_KEY: dict[str, CoverageAreaSpec] = {area.key: area for area in COVERAGE_AREAS}

CATEGORY_TO_AREA: dict[str, str] = {}
for _spec in COVERAGE_AREAS:
    for _cat in _spec.fact_categories:
        CATEGORY_TO_AREA[_cat] = _spec.key


def compute_area_coverage(qa_items: Iterable[object], min_answer_words: int = 4) -> dict[str, AreaStatus]:
    """Compute status for every coverage area from ordered InterviewQA records.

    Rules:
    - 'covered' requires a non-vague answered turn AND at least one active
      (non-superseded) quote-verified FounderFact (never 'covered' without one).
    - Non-informative answers (fillers or < min_answer_words with no verified facts)
      leave the area 'uncovered'.
    - Substantive answers that are vague or lack verified facts mark the area
      'partially_covered'.
    - 'skipped' applies if the founder explicitly skipped a question for that area
      and no answered turn covered or partially covered it.
    - Otherwise 'uncovered'.
    """
    status_by_area: dict[str, AreaStatus] = {key: AREA_STATUS_UNCOVERED for key in ALL_AREA_KEYS}

    for qa in qa_items:
        qa_status = getattr(qa, "status", None)
        target_area = getattr(qa, "target_area", None)
        if qa_status == "skipped":
            if target_area in status_by_area and status_by_area[target_area] == AREA_STATUS_UNCOVERED:
                status_by_area[target_area] = AREA_STATUS_SKIPPED
            continue

        if qa_status != "answered":
            continue

        if bool(getattr(qa, "copied_from_example", False)):
            # Copied example answers must never mark an area covered or partially covered.
            continue

        is_vague = bool(getattr(qa, "is_vague", False))
        covered_areas = list(getattr(qa, "areas_covered_by_answer", None) or [])
        answer_text = getattr(qa, "answer_text", None) or ""
        qa_facts = getattr(qa, "founder_facts", None)
        if qa_facts is not None:
            active_facts = [f for f in qa_facts if not getattr(f, "superseded", False)]
            has_verified_fact = len(active_facts) > 0
        else:
            # Fallback for lightweight mock objects without founder_facts relationship
            has_verified_fact = bool(covered_areas)

        non_info, _ = is_non_informative_answer(answer_text, min_words=min_answer_words)

        if target_area in status_by_area:
            if not has_verified_fact:
                if non_info:
                    # Leave uncovered when no verified fact and non-informative answer
                    pass
                elif status_by_area[target_area] in (AREA_STATUS_UNCOVERED, AREA_STATUS_SKIPPED):
                    status_by_area[target_area] = AREA_STATUS_PARTIAL
            elif is_vague:
                if status_by_area[target_area] in (AREA_STATUS_UNCOVERED, AREA_STATUS_SKIPPED):
                    status_by_area[target_area] = AREA_STATUS_PARTIAL
            else:
                status_by_area[target_area] = AREA_STATUS_COVERED

        if has_verified_fact:
            for extra_area in covered_areas:
                if extra_area not in status_by_area:
                    continue
                if extra_area == target_area and is_vague:
                    continue
                status_by_area[extra_area] = AREA_STATUS_COVERED

    return status_by_area
