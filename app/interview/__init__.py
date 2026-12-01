"""Adaptive Founder Interview Engine and Merged Company Intelligence Profile."""

from app.interview.areas import (
    AREA_BY_KEY,
    COVERAGE_AREAS,
    CoverageAreaSpec,
    compute_area_coverage,
)
from app.interview.engine import InterviewEngine, InterviewTemporarilyUnavailable
from app.interview.profile_view import export_company_profile_json, get_company_profile

__all__ = [
    "AREA_BY_KEY",
    "COVERAGE_AREAS",
    "CoverageAreaSpec",
    "InterviewEngine",
    "InterviewTemporarilyUnavailable",
    "compute_area_coverage",
    "export_company_profile_json",
    "get_company_profile",
]
