"""Pydantic v2 schemas for Signal Stack.

All models use ConfigDict with `from_attributes=True` to enable ORM mode.
Validators are expressed with `field_validator`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator

# ---------------------------------------------------------------------------
# Core data structures used across the research pipeline
# ---------------------------------------------------------------------------

class CandidateLink(BaseModel):
    url: str
    anchor_text: str = ""
    source: Literal["homepage", "sitemap"]

    model_config = ConfigDict(from_attributes=True)


class FetchResult(BaseModel):
    url: str
    status: Literal["ok", "blocked_by_robots", "error", "skipped"]
    html: Optional[str] = None
    final_url: Optional[str] = None
    status_code: Optional[int] = None
    error_message: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class SelectedPage(BaseModel):
    url: str
    reason: str

    model_config = ConfigDict(from_attributes=True)


class PageSelectionResponse(BaseModel):
    selected_pages: List[SelectedPage]

    @field_validator("selected_pages")
    def non_empty(cls, v: List[SelectedPage]):
        if not v:
            raise ValueError("selected_pages must contain at least one entry")
        return v

    model_config = ConfigDict(from_attributes=True)


class ExtractedDocument(BaseModel):
    company_id: int
    url: HttpUrl
    title: Optional[str] = None
    text: str
    content_hash: str
    fetched_at: str  # ISO datetime string
    status: Literal["ok", "blocked_by_robots", "error", "skipped"]
    error_message: Optional[str] = None
    source_type: Literal["company_site", "web_search"]

    model_config = ConfigDict(from_attributes=True)


class ProfileFactItem(BaseModel):
    field: str
    value: str
    status: Literal["verified", "assumption", "unknown"]
    source_url: Optional[HttpUrl] = None
    evidence_snippet: Optional[str] = None

    @field_validator("source_url", "evidence_snippet", mode="before")
    def require_for_verified(cls, v, info):
        # info.data contains other fields; we need status
        status = info.data.get("status")
        field_name = info.field_name
        if status == "verified":
            if field_name == "source_url" and v is None:
                raise ValueError("source_url must be set for verified facts")
            if field_name == "evidence_snippet" and not v:
                raise ValueError("evidence_snippet must be set for verified facts")
        return v

    model_config = ConfigDict(from_attributes=True)


class ProfileExtractionResponse(BaseModel):
    facts: List[ProfileFactItem]

    @field_validator("facts")
    def non_empty(cls, v: List[ProfileFactItem]):
        if not v:
            raise ValueError("facts list cannot be empty")
        return v

    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------------------
# Step 3: Adaptive Interview & Merged Profile Schemas
# ---------------------------------------------------------------------------

FounderFactCategory = Literal[
    "business_line",
    "revenue_stream",
    "customer_segment",
    "customer_problem",
    "differentiator",
    "competitor",
    "substitute",
    "market_change",
    "risk",
    "opportunity",
    "growth_priority",
    "internal_data_source",
    "decision_to_support",
    "other",
]


class AreaPlanItem(BaseModel):
    """Per-area interview strategy generated at session start."""

    area: str
    focus_angle: str
    website_known_summary: str = ""

    model_config = ConfigDict(from_attributes=True)


class InterviewPlanResponse(BaseModel):
    """Structured interview plan across all 10 coverage areas."""

    area_plans: List[AreaPlanItem]
    recommended_order: List[str] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class ExtractedFounderFact(BaseModel):
    """Single founder-stated fact with mandatory verbatim quote."""

    category: FounderFactCategory = "other"
    value: str
    supporting_quote: str

    model_config = ConfigDict(from_attributes=True)


class WebsiteConflictItem(BaseModel):
    """Detected contradiction between a founder statement and a website profile fact."""

    profile_fact_id: int = Field(validation_alias=AliasChoices("profile_fact_id", "fact_id"))
    conflict_note: str

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class AnswerExtractionResult(BaseModel):
    """Extraction payload produced from one founder answer."""

    facts: List[ExtractedFounderFact] = Field(default_factory=list)
    areas_covered: List[str] = Field(default_factory=list)
    area_quotes: Dict[str, str] = Field(default_factory=dict)
    is_vague: bool = False
    vagueness_reason: Optional[str] = None
    conflicts: List[WebsiteConflictItem] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_area_entries(cls, data: Any) -> Any:
        """Allow areas_covered items to be strings or {area, supporting_quote} dicts."""
        if not isinstance(data, dict):
            return data
        raw_areas = data.get("areas_covered")
        if not isinstance(raw_areas, list):
            return data

        area_quotes = dict(data.get("area_quotes") or {})
        normalized_areas: list[str] = []
        for entry in raw_areas:
            if isinstance(entry, str):
                normalized_areas.append(entry)
            elif isinstance(entry, dict) and entry.get("area"):
                area_key = str(entry["area"])
                normalized_areas.append(area_key)
                if entry.get("supporting_quote"):
                    area_quotes[area_key] = str(entry["supporting_quote"])
        updated = dict(data)
        updated["areas_covered"] = normalized_areas
        updated["area_quotes"] = area_quotes
        return updated

    model_config = ConfigDict(from_attributes=True)


class GeneratedQuestion(BaseModel):
    """Next adaptive interview question produced by the LLM."""

    question_text: str = Field(validation_alias=AliasChoices("question_text", "text"))
    why_we_ask: str
    example_answer: str
    target_area: str
    grounding_fact_ids: List[int] = Field(default_factory=list)
    is_followup: bool = False

    @field_validator("question_text", "why_we_ask", "example_answer", "target_area")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Field must be non-empty")
        return cleaned

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class InterviewTurnResponse(BaseModel):
    """Combined per-turn LLM response: extract last answer + write next question."""

    extraction: AnswerExtractionResult
    next_question: Optional[GeneratedQuestion] = None

    model_config = ConfigDict(from_attributes=True)
