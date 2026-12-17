"""Offline tests for reflection v2: metrics, prompt versions and the schedule."""
import datetime as dt

from langchain_core.messages import AIMessage

import db
import reflection


class FakeReflector:
    def __init__(self, lessons):
        self.lessons, self.calls = lessons, []

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return {"raw": AIMessage(""), "parsed": {"lessons": self.lessons}, "parsing_error": None}


def add_runs(n, status="approved", kind="research", accuracy=5, grounded=True, version=0):
    for i in range(n):
        db.save_run(f"q{i}", "Answer [S1].", [], {
            "accuracy": accuracy, "relevance": 5, "completeness": 4, "passed": status == "approved",
            "feedback": "" if status == "approved" else "Missing the release date.",
            "grounding": {"passed": grounded}}, status, kind=kind, prompt_version=version,
            trace=[{"step": "plan", "ms": 100, "input_tokens": 10, "output_tokens": 5}])


def test_first_reflection_waits_for_minimum_runs(tmp_db):
    add_runs(4)
    assert reflection.reflection_due()[0] is False
    add_runs(1)
    assert reflection.reflection_due()[0] is True


def test_not_due_right_after_a_reflection_then_due_after_20_new_runs(tmp_db):
    add_runs(5)
    reflection.run_reflection(llm=FakeReflector([]))
    due, reason = reflection.reflection_due()
    assert due is False and reason.startswith("not due")
    add_runs(19)
    assert reflection.reflection_due()[0] is False
    add_runs(1)
    assert reflection.reflection_due()[0] is True


def test_due_after_14_days_only_with_new_runs(tmp_db):
    add_runs(5)
    reflection.run_reflection(llm=FakeReflector([]))
    later = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=15)
    assert reflection.reflection_due(now=later)[0] is False
    add_runs(1)
    assert reflection.reflection_due(now=later)[0] is True
    assert reflection.reflection_due(now=later.replace(tzinfo=None))[0] is True


def test_reflection_measures_runs_saves_lessons_and_versions_the_prompt(tmp_db):
    add_runs(3)
    add_runs(2, status="unconfirmed", accuracy=2, grounded=False)
    add_runs(1, kind="cached")
    model = FakeReflector(["Quote release dates exactly.", "  ", "Cite every table row."])
    result = reflection.run_reflection(llm=model)
    metrics = result["metrics"]
    assert (metrics["total_runs"], metrics["approval_rate"], metrics["cache_hits"]) == (5, 60.0, 1)
    assert metrics["average_accuracy"] == 3.8 and metrics["grounding_failure_rate"] == 40.0
    assert metrics["by_prompt_version"]["0"] == {"runs": 5, "approval_rate": 60.0, "average_accuracy": 3.8}
    assert (metrics["avg_latency_ms"], metrics["avg_tokens"]) == (100, 15)
    assert {"feedback_up", "feedback_down"} <= set(metrics)
    assert result["prompt_version"] == 1
    assert db.get_current_prompt_version() == (1, ["Quote release dates exactly.", "Cite every table row."])
    assert result["lessons"] == ["Quote release dates exactly.", "Cite every table row."]
    assert db.get_meta("runs_at_last_reflection") == "5" and db.get_meta("last_reflection_at")
    assert "Missing the release date." in model.calls[0][1][1]


def test_unchanged_lessons_keep_the_prompt_version(tmp_db):
    add_runs(5)
    reflection.run_reflection(llm=FakeReflector(["Cite every fact."]))
    assert reflection.run_reflection(llm=FakeReflector(["Cite every fact."]))["prompt_version"] == 1


def test_zero_runs_returns_zeros_without_calling_the_model(tmp_db):
    model = FakeReflector(["x"])
    result = reflection.run_reflection(llm=model)
    assert result["metrics"]["total_runs"] == 0 and result["prompt_version"] == 0 and model.calls == []


def test_maybe_run_reflection_runs_only_when_due(tmp_db, monkeypatch):
    calls = []
    monkeypatch.setattr(reflection, "run_reflection", lambda **kwargs: calls.append(kwargs))
    assert reflection.maybe_run_reflection(background=False).startswith("not due")
    add_runs(5)
    assert reflection.maybe_run_reflection(background=False) == "started" and len(calls) == 1
