"""Application configuration using pydantic-settings."""

from __future__ import annotations

import pathlib

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, PositiveInt, SecretStr, field_validator


class Settings(BaseSettings):
    # Gemini (Google AI) settings — primary LLM backend (check Google AI Studio for current names)
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model_main: str = Field(default="gemini-3.1-flash-lite")  # check Google AI Studio for current names
    gemini_model_fast: str = Field(default="gemini-3.1-flash-lite")  # check Google AI Studio for current names

    # Fallback models & retry wait caps
    llm_model_fallbacks: str = Field(
        default="",
        description="Comma-separated ordered Gemini fallback model names (check Google AI Studio for current names)",
    )
    llm_max_total_wait_seconds: float = Field(
        default=60.0,
        ge=0.0,
        description="Maximum cumulative backoff wait seconds per LLM call",
    )

    # Optional last-resort Groq fallback provider (enabled only if GROQ_API_KEY is set)
    groq_api_key: SecretStr | None = Field(default=None)
    groq_model_main: str = Field(default="llama-3.3-70b-versatile")
    groq_model_fast: str = Field(default="llama-3.1-8b-instant")

    # Database
    database_url: str = Field(default="sqlite:///signal_stack.db")

    # Politeness / crawling
    user_agent: str = Field(default="SignalStackBot/0.1 (+contact-email-placeholder)")
    max_pages_per_research: PositiveInt = Field(default=15)
    request_delay_seconds: float = Field(default=1.5)
    max_chars_per_page: PositiveInt = Field(default=6000)
    request_timeout_seconds: PositiveInt = Field(default=15)

    # LLM client limits
    llm_max_input_chars: PositiveInt = Field(default=12000, description="Maximum chars for combined system+user prompts")

    # Interview settings
    interview_min_answer_words: PositiveInt = Field(
        default=4,
        description="Minimum word count before an answer triggers a clarification prompt",
    )
    example_answer_similarity_threshold: float = Field(
        default=85.0,
        ge=0.0,
        le=100.0,
        description="rapidfuzz token_set_ratio threshold to detect copied example answers",
    )

    def get_llm_fallback_models(self) -> list[str]:
        """Return ordered non-empty fallback model names parsed from llm_model_fallbacks."""
        return [m.strip() for m in (self.llm_model_fallbacks or "").split(",") if m.strip()]

    # Paths
    project_root: pathlib.Path = Field(default_factory=lambda: pathlib.Path(__file__).resolve().parents[1])

    @field_validator('database_url')
    def _ensure_sqlite_url(cls, v: str) -> str:
        if v.startswith("sqlite://"):
            return v
        raise ValueError("Only SQLite URLs are supported in the free tier version.")

    model_config = SettingsConfigDict(
        case_sensitive=False,
        env_file=".env",
        env_file_encoding="utf-8",
    )


def get_settings() -> Settings:
    """Singleton accessor for Settings – creates once per process."""
    return Settings()

def check_llm_configured(settings: Settings, require_llm: bool = True) -> None:
    """Validate that a Gemini API key is configured.

    Args:
        settings: The Settings instance.
        require_llm: If False, the check is skipped – useful for offline unit tests.

    Raises:
        RuntimeError: If ``require_llm`` is True and the key is missing, empty, or a placeholder.
    """
    if not require_llm:
        return
    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    if not key or not key.strip() or key.strip().lower() == "your_key_here":
        raise RuntimeError(
            "Missing GEMINI_API_KEY. Create a .env file in the project root (copy .env.example), "
            "set GEMINI_API_KEY, and obtain a key at aistudio.google.com/apikey."
        )
