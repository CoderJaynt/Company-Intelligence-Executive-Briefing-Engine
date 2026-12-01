"""Unit tests for database initialization and LLMClient behavior."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from sqlalchemy import inspect

from app.config import Settings
from app.db import create_db_engine, get_session_factory, init_db
from app.llm.client import LLMClient, LLMRateLimitError, LLMValidationError


class SampleSchema(BaseModel):
    answer: str
    count: int


class FakeRateLimitError(Exception):
    def __init__(self, message: str = "rate limited", retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = 429
        headers = {"retry-after": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=429, headers=headers)


class FakeCompletions:
    def __init__(self, side_effects: list[Any]) -> None:
        self._side_effects = list(side_effects)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        effect = self._side_effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=effect))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


def _make_fake_client(side_effects: list[Any]) -> tuple[Any, FakeCompletions]:
    completions = FakeCompletions(side_effects)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def _memory_session_factory():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    return engine, get_session_factory(engine)


def test_init_db_creates_expected_tables() -> None:
    engine, _ = _memory_session_factory()
    tables = set(inspect(engine).get_table_names())
    assert {"companies", "documents", "profile_facts", "llm_cache", "research_runs"} <= tables


def test_llm_client_retries_on_429_then_succeeds_and_caches() -> None:
    _, session_factory = _memory_session_factory()
    fake_client, completions = _make_fake_client(
        [
            FakeRateLimitError("429 too many requests", retry_after="2"),
            '{"answer": "ok", "count": 3}',
        ]
    )
    sleeps: list[float] = []
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key"),
        session_factory=session_factory,
        gemini_client=fake_client,
        sleep_fn=sleeps.append,
        max_api_retries=3,
        base_backoff_seconds=0.5,
    )

    result1 = client.complete_json("sys", "usr", SampleSchema, model="fast")
    assert result1 == SampleSchema(answer="ok", count=3)
    assert len(completions.calls) == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 2.0

    # Second identical call must hit llm_cache and skip API call.
    result2 = client.complete_json("sys", "usr", SampleSchema, model="fast")
    assert result2 == SampleSchema(answer="ok", count=3)
    assert len(completions.calls) == 2


def test_llm_client_retries_on_invalid_json_with_feedback() -> None:
    _, session_factory = _memory_session_factory()
    fake_client, completions = _make_fake_client(
        [
            "not valid json {",
            '{"answer": "only_answer"}',  # missing count
            '{"answer": "fixed", "count": 7}',
        ]
    )
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key"),
        session_factory=session_factory,
        gemini_client=fake_client,
        sleep_fn=lambda _: None,
        max_validation_retries=2,
    )

    result = client.complete_json("sys", "usr", SampleSchema, model="main")
    assert result == SampleSchema(answer="fixed", count=7)
    assert len(completions.calls) == 3
    # Ensure feedback message was appended on retry.
    assert any("failed validation" in msg["content"] for msg in completions.calls[1]["messages"])


def test_llm_client_raises_validation_error_after_retries_exhausted() -> None:
    _, session_factory = _memory_session_factory()
    fake_client, _ = _make_fake_client(["bad", "still bad", "nope"])
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key"),
        session_factory=session_factory,
        gemini_client=fake_client,
        sleep_fn=lambda _: None,
        max_validation_retries=2,
    )

    with pytest.raises(LLMValidationError):
        client.complete_json("sys", "usr", SampleSchema)


def test_llm_client_raises_rate_limit_error_after_retries_exhausted() -> None:
    _, session_factory = _memory_session_factory()
    fake_client, _ = _make_fake_client(
        [FakeRateLimitError(), FakeRateLimitError(), FakeRateLimitError()]
    )
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key"),
        session_factory=session_factory,
        gemini_client=fake_client,
        sleep_fn=lambda _: None,
        max_api_retries=2,
        base_backoff_seconds=0.1,
    )

    with pytest.raises(LLMRateLimitError):
        client.complete_json("sys", "usr", SampleSchema)


def test_llm_client_truncates_overly_long_inputs() -> None:
    _, session_factory = _memory_session_factory()
    fake_client, completions = _make_fake_client(['{"answer": "ok", "count": 1}'])
    client = LLMClient(
        settings=Settings(gemini_api_key="test-key", llm_max_input_chars=500),
        session_factory=session_factory,
        gemini_client=fake_client,
    )

    client.complete_json("sys", "x" * 2000, SampleSchema)
    sent_user = completions.calls[0]["messages"][1]["content"]
    assert len(sent_user) <= 500
    assert sent_user.endswith("[TRUNCATED]")
