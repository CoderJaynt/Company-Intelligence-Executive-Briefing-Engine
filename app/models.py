'''SQLAlchemy ORM models for Signal Stack.

All tables are defined as per the specification in the design doc.
'''

from __future__ import annotations

import datetime as _dt
from typing import Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.types import TypeDecorator

Base = declarative_base()


def _utc_now() -> _dt.datetime:
    """Return timezone-aware UTC datetime."""
    return _dt.datetime.now(_dt.timezone.utc)

# ---------------------------------------------------------------------------
# Custom type for URL fields – coerces any input to plain string before binding
# ---------------------------------------------------------------------------

class URLString(TypeDecorator):
    """SQLAlchemy TypeDecorator that stores any value as a string.

    This prevents issues when Pydantic HttpUrl / AnyUrl objects are passed
    directly to the ORM, which SQLite cannot bind.
    """
    impl = String
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        return str(value)

    def process_result_value(self, value, dialect):
        # Return as plain string; callers can construct HttpUrl if needed.
        return value

# ---------------------------------------------------------------------------
# Core tables
# ---------------------------------------------------------------------------

class Company(Base):
    __tablename__ = "companies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    website_url = Column(String, nullable=False)
    domain = Column(String, nullable=False)
    created_at = Column(DateTime, default=lambda: _dt.datetime.now(_dt.timezone.utc), nullable=False)
    updated_at = Column(DateTime, default=lambda: _dt.datetime.now(_dt.timezone.utc), onupdate=lambda: _dt.datetime.now(_dt.timezone.utc), nullable=False)

    documents = relationship("Document", back_populates="company", cascade="all, delete-orphan")
    profile_facts = relationship("ProfileFact", back_populates="company", cascade="all, delete-orphan")
    research_runs = relationship("ResearchRun", back_populates="company", cascade="all, delete-orphan")
    interview_sessions = relationship("InterviewSession", back_populates="company", cascade="all, delete-orphan")
    founder_facts = relationship("FounderFact", back_populates="company", cascade="all, delete-orphan")
    profile_revisions = relationship("ProfileRevision", back_populates="company", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("url", name="uq_documents_url"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    url = Column(URLString, nullable=False)
    title = Column(String, nullable=True)
    text = Column(Text, nullable=False)
    content_hash = Column(String(64), nullable=False)
    fetched_at = Column(DateTime, default=lambda: _dt.datetime.now(_dt.timezone.utc), nullable=False)
    status = Column(Enum("ok", "blocked_by_robots", "error", "skipped", name="document_status"), nullable=False)
    error_message = Column(Text, nullable=True)
    source_type = Column(Enum("company_site", "web_search", name="source_type"), nullable=False)

    company = relationship("Company", back_populates="documents")


class ProfileFact(Base):
    __tablename__ = "profile_facts"
    __table_args__ = (UniqueConstraint("company_id", "field", name="uq_profilefacts_company_field"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    field = Column(String, nullable=False)
    value = Column(Text, nullable=False)
    status = Column(
        Enum("verified", "assumption", "unknown", "founder_edited", name="fact_status"),
        nullable=False,
    )
    source_url = Column(URLString, nullable=True)
    evidence_snippet = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: _dt.datetime.now(_dt.timezone.utc), nullable=False)
    updated_at = Column(DateTime, default=lambda: _dt.datetime.now(_dt.timezone.utc), onupdate=lambda: _dt.datetime.now(_dt.timezone.utc), nullable=False)

    company = relationship("Company", back_populates="profile_facts")


class LLMCache(Base):
    __tablename__ = "llm_cache"

    id = Column(Integer, primary_key=True, autoincrement=True)
    input_hash = Column(String(64), nullable=False, unique=True)
    model = Column(String, nullable=False)
    response_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=lambda: _dt.datetime.now(_dt.timezone.utc), nullable=False)


class ResearchRun(Base):
    __tablename__ = "research_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    started_at = Column(DateTime, default=lambda: _dt.datetime.now(_dt.timezone.utc), nullable=False)
    finished_at = Column(DateTime, nullable=True)
    status = Column(Enum("running", "completed", "failed", name="run_status"), nullable=False, default="running")
    pages_fetched = Column(Integer, nullable=False, default=0)
    notes = Column(Text, nullable=True)

    company = relationship("Company", back_populates="research_runs")


# ---------------------------------------------------------------------------
# Step 3: Adaptive Interview & Revision History tables
# ---------------------------------------------------------------------------


class InterviewSession(Base):
    """Tracks one adaptive founder interview session for a company."""

    __tablename__ = "interview_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    status = Column(
        Enum("in_progress", "completed", "abandoned", name="interview_status"),
        nullable=False,
        default="in_progress",
    )
    started_at = Column(DateTime, default=_utc_now, nullable=False)
    completed_at = Column(DateTime, nullable=True)
    question_limit = Column(Integer, nullable=False, default=10)
    plan_json = Column(JSON, nullable=True)
    notes = Column(Text, nullable=True)

    company = relationship("Company", back_populates="interview_sessions")
    qa_items = relationship(
        "InterviewQA",
        back_populates="session",
        order_by="InterviewQA.order_index",
        cascade="all, delete-orphan",
    )
    founder_facts = relationship(
        "FounderFact",
        back_populates="session",
        cascade="all, delete-orphan",
    )


class InterviewQA(Base):
    """Single question-and-answer turn within an InterviewSession."""

    __tablename__ = "interview_qa"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("interview_sessions.id"), nullable=False)
    order_index = Column(Integer, nullable=False)
    parent_qa_id = Column(Integer, ForeignKey("interview_qa.id"), nullable=True)
    question_text = Column(Text, nullable=False)
    why_we_ask = Column(Text, nullable=False)
    example_answer = Column(Text, nullable=False)
    target_area = Column(String, nullable=False)
    grounding_fact_ids = Column(JSON, nullable=False, default=list)
    answer_text = Column(Text, nullable=True)
    status = Column(
        Enum("asked", "answered", "skipped", name="qa_status"),
        nullable=False,
        default="asked",
    )
    is_followup = Column(Boolean, nullable=False, default=False)
    areas_covered_by_answer = Column(JSON, nullable=False, default=list)
    is_vague = Column(Boolean, nullable=False, default=False)
    copied_from_example = Column(Boolean, nullable=False, default=False)
    possibly_stale = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=_utc_now, nullable=False)
    answered_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=_utc_now, onupdate=_utc_now, nullable=False)

    session = relationship("InterviewSession", back_populates="qa_items")
    parent_qa = relationship("InterviewQA", remote_side=[id], uselist=False)
    founder_facts = relationship("FounderFact", back_populates="qa", cascade="all, delete-orphan")


class FounderFact(Base):
    """Structured fact extracted from a founder's answer, grounded to a quote."""

    __tablename__ = "founder_facts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    session_id = Column(Integer, ForeignKey("interview_sessions.id"), nullable=False)
    qa_id = Column(Integer, ForeignKey("interview_qa.id"), nullable=False)
    category = Column(
        Enum(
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
            name="founder_fact_category",
        ),
        nullable=False,
    )
    value = Column(Text, nullable=False)
    supporting_quote = Column(Text, nullable=False)
    conflicts_with_fact_id = Column(Integer, ForeignKey("profile_facts.id"), nullable=True)
    conflict_note = Column(Text, nullable=True)
    superseded = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=_utc_now, nullable=False)

    company = relationship("Company", back_populates="founder_facts")
    session = relationship("InterviewSession", back_populates="founder_facts")
    qa = relationship("InterviewQA", back_populates="founder_facts")
    conflicts_with_fact = relationship("ProfileFact")


class ProfileRevision(Base):
    """Audit trail of edits to interview answers, profile facts, and founder facts."""

    __tablename__ = "profile_revisions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    entity_type = Column(
        Enum("interview_answer", "profile_fact", "founder_fact", name="revision_entity_type"),
        nullable=False,
    )
    entity_id = Column(Integer, nullable=False)
    field = Column(String, nullable=False)
    old_value = Column(Text, nullable=True)
    new_value = Column(Text, nullable=True)
    reason = Column(Text, nullable=True)
    changed_at = Column(DateTime, default=_utc_now, nullable=False)

    company = relationship("Company", back_populates="profile_revisions")
