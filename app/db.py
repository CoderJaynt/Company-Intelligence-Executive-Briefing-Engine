"""Database utilities: engine, session factory, and init_db helper."""

from __future__ import annotations

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.config import Settings, get_settings
from app.models import Base

# Global session maker – lazily constructed on first use.
_SessionFactory = None


def create_db_engine(database_url: str):
    """Create a SQLAlchemy engine for the given URL."""
    return create_engine(database_url, echo=False, future=True)


def ensure_schema(engine) -> None:
    """Create any missing tables and add new columns idempotently on existing SQLite DBs."""
    Base.metadata.create_all(engine)
    inspector = inspect(engine)
    if inspector.has_table("interview_qa"):
        existing_cols = {col["name"] for col in inspector.get_columns("interview_qa")}
        if "copied_from_example" not in existing_cols:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "ALTER TABLE interview_qa "
                        "ADD COLUMN copied_from_example BOOLEAN NOT NULL DEFAULT 0"
                    )
                )


def get_session_factory(engine=None):
    """Return a session factory (sessionmaker).
    If *engine* is provided, it is used; otherwise the engine is built from settings.
    """
    global _SessionFactory
    if _SessionFactory is None or engine is not None:
        if engine is None:
            settings = get_settings()
            engine = create_db_engine(settings.database_url)
        ensure_schema(engine)
        _SessionFactory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    return _SessionFactory


def init_db(engine=None):
    """Ensure the DB schema exists and return a session factory.
    Allows passing a custom *engine* for tests.
    """
    return get_session_factory(engine)

"""End of db utilities"""
