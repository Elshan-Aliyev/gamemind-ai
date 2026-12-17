"""Offline tests for config.py and llm.py (no network)."""
import types

import pytest

import config
import llm


class FakeAPIError(Exception):
    """Looks like a groq.APIStatusError: has status_code and response.headers."""

    def __init__(self, status, message="", headers=None):
        super().__init__(message)
        self.status_code = status
        self.response = types.SimpleNamespace(status_code=status, headers=headers or {})


def flaky(errors, result="ok"):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if errors:
            raise errors.pop(0)
        return result
    return fn, calls


def test_retry_succeeds_after_parse_error():
    sleeps = []
    err = lambda: FakeAPIError(400, "Error code: 400 - {'code': 'output_parse_failed'}")
    fn, calls = flaky([err(), err()])
    result, retries = llm.invoke_with_retry(fn, sleep=sleeps.append)
    assert result == "ok" and retries == 2 and calls["n"] == 3
    assert len(sleeps) == 2


def test_tool_use_failed_is_retryable():
    assert llm.is_retryable(FakeAPIError(400, "code: tool_use_failed"))


def test_plain_bad_request_is_not_retryable():
    assert not llm.is_retryable(FakeAPIError(400, "invalid model"))


def test_non_retryable_raises_immediately():
    sleeps = []
    fn, calls = flaky([FakeAPIError(401, "bad key")])
    with pytest.raises(FakeAPIError):
        llm.invoke_with_retry(fn, sleep=sleeps.append)
    assert sleeps == [] and calls["n"] == 1


def test_gives_up_after_max_attempts():
    sleeps = []
    fn, calls = flaky([FakeAPIError(429, "rate") for _ in range(10)])
    with pytest.raises(FakeAPIError):
        llm.invoke_with_retry(fn, max_attempts=4, sleep=sleeps.append)
    assert calls["n"] == 4 and len(sleeps) == 3


def test_retry_after_header_used():
    sleeps = []
    fn, _ = flaky([FakeAPIError(429, "rate", headers={"retry-after": "7"})])
    llm.invoke_with_retry(fn, sleep=sleeps.append)
    assert sleeps[0] >= 7


def test_wait_longer_than_budget_gives_up_at_once():
    """Daily token cap: Groq asks us to wait minutes. Do not hang the user."""
    sleeps = []
    msg = "Rate limit reached ... tokens per day (TPD) ... Please try again in 7m12.5s."
    fn, calls = flaky([FakeAPIError(429, msg)])
    with pytest.raises(FakeAPIError):
        llm.invoke_with_retry(fn, max_delay=30, sleep=sleeps.append)
    assert sleeps == [] and calls["n"] == 1


def test_timeout_errors_are_retryable():
    class APITimeoutError(Exception):
        pass
    assert llm.is_retryable(APITimeoutError("timed out"))


def test_usage_of_reads_usage_metadata():
    msg = types.SimpleNamespace(usage_metadata={"input_tokens": 120, "output_tokens": 30})
    assert llm.usage_of(msg) == (120, 30)
    raw = {"raw": msg, "parsed": {}}
    assert llm.usage_of(raw) == (120, 30)
    assert llm.usage_of(object()) == (0, 0)


def test_trace_records_error_and_reraises():
    rec = llm.TraceRecorder()
    with pytest.raises(ValueError):
        with rec.step("plan", "planner", "m"):
            raise ValueError("boom")
    ev = rec.events[0]
    assert ev["step"] == "plan" and ev["agent"] == "planner"
    assert "ValueError" in ev["error"] and ev["ms"] >= 0


def test_tracked_invoke_adds_retries_and_usage():
    rec = llm.TraceRecorder()
    msg = types.SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 5})
    fn, _ = flaky([FakeAPIError(503, "unavailable")], result=msg)
    with rec.step("summarize", "summary", "m") as ev:
        out = llm.tracked_invoke(ev, fn, sleep=lambda s: None)
    assert out is msg
    assert rec.events[0]["retries"] == 1
    assert rec.events[0]["input_tokens"] == 10 and rec.events[0]["output_tokens"] == 5


def test_model_override_env(monkeypatch):
    assert config.model_for("planner") == "openai/gpt-oss-120b"
    assert config.model_for("research") == "openai/gpt-oss-20b"
    monkeypatch.setenv("GAMEMIND_MODEL_PLANNER", "x")
    assert config.model_for("planner") == "x"


def test_reasoning_effort_comes_from_config(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert llm.get_llm("research").reasoning_effort == config.REASONING_EFFORT["research"]
    assert llm.get_llm("verifier", reasoning_effort="high").reasoning_effort == "high"


def test_error_text_hides_account_ids_and_keys():
    error = RuntimeError("Error code: 429 - Rate limit reached for model `openai/gpt-oss-20b` in organization "
                         "`org_01jabcdefghijk` service tier `on_demand`. Key: gsk_abcdefghijklmnopqrstuvwx")
    text = llm.error_text(error)
    assert "org_01jabcdefghijk" not in text and "gsk_abcdefghijklmnop" not in text
    assert text.startswith("RuntimeError: Error code: 429")
