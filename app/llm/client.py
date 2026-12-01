"""Provider-agnostic LLM wrapper (Gemini primary, optional Groq last-resort fallback)."""

import hashlib
import json
import logging
import random
import time
from typing import Any, Callable, Literal, Optional, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings
from app.models import LLMCache

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base exception for LLM client failures."""


class LLMRateLimitError(LLMError):
    """Raised when rate limits or transient server errors exhaust all retries."""


class LLMValidationError(LLMError):
    """Raised when LLM output fails JSON parsing or Pydantic validation after retries."""


class LLMClient:
    """Wrapper around Gemini (primary) and optional Groq (last-resort) with retries, backoff, and caching."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        session_factory: Optional[sessionmaker[Session]] = None,
        gemini_client: Optional[Any] = None,
        # Legacy alias kept so existing tests that pass groq_client= still work.
        groq_client: Optional[Any] = None,
        fallback_groq_client: Optional[Any] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        max_api_retries: int = 4,
        base_backoff_seconds: float = 1.0,
        max_validation_retries: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        self.session_factory = session_factory
        # Accept either gemini_client or the legacy groq_client alias.
        self._injected_client = gemini_client or groq_client
        self._fallback_groq_client = fallback_groq_client
        self._genai_client: Optional[genai.Client] = None
        self._groq_sdk_client: Optional[Any] = None
        self._sleep = sleep_fn
        self.max_api_retries = max_api_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.max_validation_retries = max_validation_retries

    def _get_genai_client(self) -> genai.Client:
        """Get or create the google.genai Client."""
        if self._genai_client is not None:
            return self._genai_client
        key = ""
        if self.settings.gemini_api_key:
            key = self.settings.gemini_api_key.get_secret_value()
        if not key:
            raise LLMError(
                "GEMINI_API_KEY is not configured. Set it in .env before making live LLM calls."
            )
        self._genai_client = genai.Client(api_key=key)
        return self._genai_client

    def _get_groq_client(self) -> Any:
        """Get injected fallback Groq client or lazily construct groq.Groq from settings."""
        if self._fallback_groq_client is not None:
            return self._fallback_groq_client
        if self._groq_sdk_client is not None:
            return self._groq_sdk_client
        key = self.settings.groq_api_key.get_secret_value() if self.settings.groq_api_key else ""
        if not key or not key.strip() or key.strip().lower() == "your_key_here":
            raise LLMError("GROQ_API_KEY is not configured for fallback.")
        import groq

        self._groq_sdk_client = groq.Groq(api_key=key)
        return self._groq_sdk_client

    def _has_groq_fallback_enabled(self) -> bool:
        if self._fallback_groq_client is not None:
            return True
        key = self.settings.groq_api_key.get_secret_value() if self.settings.groq_api_key else ""
        return bool(key and key.strip() and key.strip().lower() != "your_key_here")

    def _resolve_model(self, model: Literal["main", "fast"] | str) -> str:
        if model == "main":
            return self.settings.gemini_model_main
        if model == "fast":
            return self.settings.gemini_model_fast
        return model

    def _resolve_groq_model(self, model_role: Literal["main", "fast"] | str) -> str:
        if model_role == "fast":
            return self.settings.groq_model_fast
        return self.settings.groq_model_main

    def _build_target_chain(self, model_role: Literal["main", "fast"] | str) -> list[tuple[str, str]]:
        """Build ordered [(provider, model_name), ...] chain: primary -> fallbacks -> optional Groq."""
        primary = self._resolve_model(model_role)
        targets: list[tuple[str, str]] = [("gemini", primary)]
        seen_gemini = {primary}
        for fb in self.settings.get_llm_fallback_models():
            if fb not in seen_gemini:
                targets.append(("gemini", fb))
                seen_gemini.add(fb)
        if self._has_groq_fallback_enabled():
            targets.append(("groq", self._resolve_groq_model(model_role)))
        return targets

    def _truncate_inputs(self, system: str, user: str) -> tuple[str, str]:
        max_chars = self.settings.llm_max_input_chars
        if len(system) + len(user) <= max_chars:
            return system, user

        marker = "\n...[TRUNCATED]"
        if len(system) >= max_chars:
            truncated_sys = system[: max(0, max_chars - len(marker))] + marker
            logger.warning("Truncated system prompt from %d to %d chars", len(system), len(truncated_sys))
            return truncated_sys, ""

        remaining = max_chars - len(system)
        if remaining <= len(marker):
            return system, ""
        truncated_user = user[: remaining - len(marker)] + marker
        logger.warning("Truncated user prompt from %d to %d chars", len(user), len(truncated_user))
        return system, truncated_user

    @staticmethod
    def _compute_cache_key(model_name: str, system: str, user: str) -> str:
        payload = f"{model_name}\n{system}\n{user}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _get_cached_response(self, input_hash: str) -> Optional[str]:
        if self.session_factory is None:
            return None
        with self.session_factory() as session:
            row = session.execute(
                select(LLMCache).where(LLMCache.input_hash == input_hash)
            ).scalar_one_or_none()
            return row.response_json if row is not None else None

    def _save_cached_response(self, input_hash: str, model_name: str, response_json: str) -> None:
        if self.session_factory is None:
            return
        with self.session_factory() as session:
            try:
                entry = LLMCache(
                    input_hash=input_hash,
                    model=model_name,
                    response_json=response_json,
                )
                session.add(entry)
                session.commit()
            except IntegrityError:
                session.rollback()

    @staticmethod
    def _extract_status_code(exc: Exception) -> Optional[int]:
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            return status_code
        response = getattr(exc, "response", None)
        if response is not None:
            resp_code = getattr(response, "status_code", None)
            if isinstance(resp_code, int):
                return resp_code
        return None

    @staticmethod
    def _extract_retry_after(exc: Exception) -> Optional[float]:
        direct = getattr(exc, "retry_after", None)
        if direct is not None:
            try:
                return max(0.0, float(direct))
            except (TypeError, ValueError):
                pass

        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
        if headers:
            for key, value in headers.items():
                if str(key).lower() == "retry-after":
                    try:
                        return max(0.0, float(value))
                    except (TypeError, ValueError):
                        return None
        return None

    def _is_overload_error(self, exc: Exception) -> bool:
        status_code = self._extract_status_code(exc)
        if status_code == 503:
            return True
        if type(exc).__name__ in ("ServiceUnavailable", "OverloadedError"):
            return True
        msg = str(exc).lower()
        return "503" in msg or "overloaded" in msg or "unavailable" in msg

    def _is_rate_limit_error(self, exc: Exception) -> bool:
        if self._extract_status_code(exc) == 429:
            return True
        if type(exc).__name__ in ("ResourceExhausted", "TooManyRequests"):
            return True
        return "429" in str(exc)

    def _is_retryable_api_error(self, exc: Exception) -> bool:
        """Check if the exception is retryable (rate-limit, overload, transient server error)."""
        status_code = self._extract_status_code(exc)
        if status_code is not None and (status_code == 429 or 500 <= status_code < 600):
            return True
        if self._is_overload_error(exc) or self._is_rate_limit_error(exc):
            return True
        exc_name = type(exc).__name__
        return exc_name in ("InternalServerError", "DeadlineExceeded")

    def _invoke_provider(
        self,
        provider: str,
        model_name: str,
        messages: list[dict[str, str]],
    ) -> Optional[str]:
        """Dispatch a single JSON completion call to the active provider."""
        if provider == "groq":
            groq_client = self._get_groq_client()
            response = groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            return response.choices[0].message.content

        if self._injected_client is not None:
            # Injected test client – uses OpenAI/Groq-style chat.completions interface.
            response = self._injected_client.chat.completions.create(
                model=model_name,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            return response.choices[0].message.content

        # Real Gemini SDK call via google.genai.Client (check Google AI Studio for current names).
        client = self._get_genai_client()
        system_instruction = None
        for msg in messages:
            if msg["role"] == "system":
                system_instruction = msg["content"]
                break

        contents = []
        for msg in messages:
            if msg["role"] == "system":
                continue
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
            system_instruction=system_instruction,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
        return response.text

    def _call_with_backoff(
        self,
        model_role_or_name: Literal["main", "fast"] | str,
        messages: list[dict[str, str]],
    ) -> str:
        """Call LLM providers with 503 model switching, 429 Retry-After backoff, and total wait cap."""
        targets = self._build_target_chain(model_role_or_name)
        max_total_wait = float(self.settings.llm_max_total_wait_seconds)
        total_wait = 0.0
        last_exc: Optional[Exception] = None

        target_idx = 0
        attempts_on_current = 0

        while target_idx < len(targets):
            provider, current_model = targets[target_idx]
            attempts_on_current += 1
            call_t0 = time.perf_counter()

            try:
                content = self._invoke_provider(provider, current_model, messages)
                call_elapsed = time.perf_counter() - call_t0
                if content is None:
                    raise LLMValidationError("LLM returned empty content.")
                logger.info(
                    "LLM call succeeded [provider=%s, model=%s] in %.2fs",
                    provider,
                    current_model,
                    call_elapsed,
                )
                return content

            except Exception as exc:
                call_elapsed = time.perf_counter() - call_t0
                if isinstance(exc, LLMValidationError):
                    raise
                if not self._is_retryable_api_error(exc):
                    raise LLMError(f"{provider} API call failed: {exc}") from exc

                last_exc = exc
                is_overload = self._is_overload_error(exc)
                is_quota = self._is_rate_limit_error(exc)
                has_fallback = (target_idx + 1) < len(targets)

                # On 503/overload, switch after 2 attempts on the current model instead of retrying it further.
                if is_overload and attempts_on_current >= 2 and has_fallback:
                    next_provider, next_model = targets[target_idx + 1]
                    logger.warning(
                        "Model overload (503) on [provider=%s, model=%s] after %d attempts (last call %.2fs); "
                        "switching quickly to fallback [provider=%s, model=%s].",
                        provider,
                        current_model,
                        attempts_on_current,
                        call_elapsed,
                        next_provider,
                        next_model,
                    )
                    target_idx += 1
                    attempts_on_current = 0
                    continue

                # If current model exhausted max_api_retries, switch if fallback exists or abort.
                if attempts_on_current > self.max_api_retries:
                    if has_fallback:
                        next_provider, next_model = targets[target_idx + 1]
                        logger.warning(
                            "Retries exhausted on [provider=%s, model=%s] (%s); switching to fallback [provider=%s, model=%s].",
                            provider,
                            current_model,
                            "429 quota" if is_quota else type(exc).__name__,
                            next_provider,
                            next_model,
                        )
                        target_idx += 1
                        attempts_on_current = 0
                        continue
                    break

                retry_after = self._extract_retry_after(exc)
                exp_delay = self.base_backoff_seconds * (2 ** (attempts_on_current - 1))
                jitter = random.uniform(0.0, 0.5 * exp_delay)
                desired_delay = (
                    max(retry_after, exp_delay + jitter)
                    if retry_after is not None
                    else (exp_delay + jitter)
                )

                remaining_wait = max(0.0, max_total_wait - total_wait)
                if remaining_wait <= 0.0 or (
                    retry_after is not None and retry_after > remaining_wait and has_fallback
                ):
                    if has_fallback:
                        next_provider, next_model = targets[target_idx + 1]
                        logger.warning(
                            "Wait budget (%.2fs) reached on [provider=%s, model=%s] (%s); switching to [provider=%s, model=%s].",
                            max_total_wait,
                            provider,
                            current_model,
                            "429 quota" if is_quota else "503 overload",
                            next_provider,
                            next_model,
                        )
                        target_idx += 1
                        attempts_on_current = 0
                        continue
                    logger.warning(
                        "Total wait budget (%.2fs) exhausted on [provider=%s, model=%s]; aborting retries.",
                        max_total_wait,
                        provider,
                        current_model,
                    )
                    break

                actual_sleep = min(desired_delay, remaining_wait)
                kind_label = (
                    "Quota/rate-limit (429)"
                    if is_quota
                    else ("Server overload (503)" if is_overload else f"Transient error ({type(exc).__name__})")
                )
                logger.warning(
                    "%s on [provider=%s, model=%s] attempt %d/%d (call %.2fs); sleeping %.2fs (total waited %.2fs/%.2fs)",
                    kind_label,
                    provider,
                    current_model,
                    attempts_on_current,
                    self.max_api_retries + 1,
                    call_elapsed,
                    actual_sleep,
                    total_wait + actual_sleep,
                    max_total_wait,
                )
                self._sleep(actual_sleep)
                total_wait += actual_sleep

        if last_exc is not None and self._is_rate_limit_error(last_exc):
            raise LLMRateLimitError(
                f"Rate limit (429 quota) persisted after retries/fallbacks: {last_exc}"
            ) from last_exc
        raise LLMRateLimitError(
            f"Transient error persisted after retries/fallbacks: {last_exc}"
        ) from last_exc

    def complete_json(
        self,
        system: str,
        user: str,
        schema: type[T],
        model: Literal["main", "fast"] | str = "main",
    ) -> T:
        """Call LLM in JSON mode, validate against schema, and cache successful results."""
        turn_t0 = time.perf_counter()
        model_name = self._resolve_model(model)
        safe_system, safe_user = self._truncate_inputs(system, user)
        cache_key = self._compute_cache_key(model_name, safe_system, safe_user)

        cached = self._get_cached_response(cache_key)
        if cached is not None:
            try:
                validated = schema.model_validate_json(cached)
                logger.info(
                    "LLM complete_json [%s] finished in %.2fs (cache_hit=True)",
                    model_name,
                    time.perf_counter() - turn_t0,
                )
                return validated
            except ValidationError:
                logger.warning("Cached LLM response failed schema validation; re-querying.")

        messages: list[dict[str, str]] = [
            {"role": "system", "content": safe_system},
            {"role": "user", "content": safe_user},
        ]

        last_error_msg = ""
        for val_attempt in range(self.max_validation_retries + 1):
            raw_content = self._call_with_backoff(model, messages)
            try:
                parsed = json.loads(raw_content)
                validated = schema.model_validate(parsed)
                self._save_cached_response(cache_key, model_name, validated.model_dump_json())
                logger.info(
                    "LLM complete_json [%s] finished in %.2fs (cache_hit=False)",
                    model_name,
                    time.perf_counter() - turn_t0,
                )
                return validated
            except (json.JSONDecodeError, ValidationError, TypeError) as exc:
                last_error_msg = str(exc)
                logger.warning(
                    "LLM JSON validation failed (attempt %d/%d): %s",
                    val_attempt + 1,
                    self.max_validation_retries + 1,
                    last_error_msg,
                )
                if val_attempt >= self.max_validation_retries:
                    break
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON output failed validation with this error:\n"
                            f"{last_error_msg}\n"
                            "Return ONLY valid JSON matching the required schema."
                        ),
                    },
                )

        raise LLMValidationError(
            f"LLM failed to produce valid {schema.__name__} JSON after "
            f"{self.max_validation_retries + 1} attempts: {last_error_msg}"
        )
