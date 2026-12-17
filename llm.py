"""LLM access shared by all agents.

- get_llm(role): the Groq chat model configured for an agent role.
- invoke_with_retry(fn): retries transient failures with exponential backoff.
  Groq's free tier returns 429 (rate limit) and, now and then, a 400 when the
  model writes a malformed tool call (output_parse_failed / tool_use_failed).
  Both are worth retrying; a bad API key is not.
- TraceRecorder: one event per workflow step (agent, model, latency, tokens,
  retries, error), stored with the run and shown in the UI.
"""
from __future__ import annotations

import random
import re
import time
from contextlib import contextmanager
from typing import Any, Callable, TypeVar

import config

T = TypeVar("T")

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
RETRYABLE_400_CODES = ("output_parse_failed", "tool_use_failed", "json_validate_failed")
RETRYABLE_NAMES = {"APITimeoutError", "APIConnectionError", "TimeoutError",
                   "ConnectionError", "ReadTimeout", "ConnectTimeout"}


def get_llm(role: str, temperature: float = 0, **kwargs: Any):
    """Chat model for an agent role. Retries are handled by invoke_with_retry,
    so the client's own retries are switched off (no double waiting)."""
    from langchain_groq import ChatGroq

    kwargs.setdefault("reasoning_effort", config.REASONING_EFFORT.get(role))
    return ChatGroq(model=config.model_for(role), temperature=temperature,
                    max_retries=0, timeout=config.LLM_TIMEOUT_S, **kwargs)


def _status(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def is_retryable(error: Exception) -> bool:
    if type(error).__name__ in RETRYABLE_NAMES:
        return True
    status = _status(error)
    if status in RETRYABLE_STATUS:
        return True
    if status == 400:
        return any(code in str(error) for code in RETRYABLE_400_CODES)
    return False


def _requested_wait(error: Exception) -> float | None:
    """Seconds the server asked us to wait (retry-after header or message)."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    if value is not None:
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(error))
    if match:
        return int(match.group(1) or 0) * 60 + float(match.group(2))
    return None


def invoke_with_retry(fn: Callable[[], T], *, max_attempts: int = 4, base_delay: float = 2.0,
                      max_delay: float = 30.0,
                      sleep: Callable[[float], None] = time.sleep) -> tuple[T, int]:
    """Call fn(), retrying transient errors. Returns (result, retries used).

    Gives up at once when the server asks for a wait longer than max_delay
    (for example the daily token cap), so the user is not left waiting.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), attempt - 1
        except Exception as error:
            if not is_retryable(error) or attempt == max_attempts:
                raise
            wait = _requested_wait(error)
            if wait is not None and wait > max_delay:
                raise
            backoff = min(max_delay, base_delay * 2 ** (attempt - 1)) + random.uniform(0, 1)
            sleep(max(backoff, wait or 0))
    raise RuntimeError("unreachable")


def usage_of(message: Any) -> tuple[int, int]:
    """(input_tokens, output_tokens) of a model reply; (0, 0) if unknown.
    Accepts a message or a structured-output dict with a 'raw' message."""
    if isinstance(message, dict):
        message = message.get("raw")
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
    token_usage = (getattr(message, "response_metadata", None) or {}).get("token_usage") or {}
    return int(token_usage.get("prompt_tokens") or 0), int(token_usage.get("completion_tokens") or 0)


class TraceRecorder:
    """Collects one event per workflow step."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    @contextmanager
    def step(self, step: str, agent: str = "", model: str = ""):
        event = {"step": step, "agent": agent, "model": model, "ms": 0,
                 "input_tokens": 0, "output_tokens": 0, "retries": 0,
                 "error": None, "note": ""}
        start = time.perf_counter()
        try:
            yield event
        except Exception as error:
            event["error"] = error_text(error)
            raise
        finally:
            event["ms"] = int((time.perf_counter() - start) * 1000)
            self.events.append(event)


@contextmanager
def maybe_step(recorder: TraceRecorder | None, step: str, agent: str = "", model: str = ""):
    """recorder.step(...) when there is a recorder, otherwise a throwaway event."""
    if recorder is None:
        yield {"step": step, "agent": agent, "model": model, "ms": 0, "input_tokens": 0,
               "output_tokens": 0, "retries": 0, "error": None, "note": ""}
    else:
        with recorder.step(step, agent, model) as event:
            yield event


_SECRETS = re.compile(r"\b(?:org_[A-Za-z0-9]+|gsk_[A-Za-z0-9]+|tvly-[A-Za-z0-9-]+|sk-[A-Za-z0-9_-]{16,})")


def error_text(error: Exception) -> str:
    """Short error description for logs and the trace, without account ids or API keys."""
    return f"{type(error).__name__}: {_SECRETS.sub('[redacted]', str(error))[:200]}"


def tracked_invoke(event: dict, fn: Callable[[], T], **retry_kwargs: Any) -> T:
    """invoke_with_retry that also adds retries and token usage to a trace event."""
    result, retries = invoke_with_retry(fn, **retry_kwargs)
    event["retries"] += retries
    tokens_in, tokens_out = usage_of(result)
    event["input_tokens"] += tokens_in
    event["output_tokens"] += tokens_out
    return result
