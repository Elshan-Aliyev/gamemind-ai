"""Offline tests for the v2 workflow: agents replaced by counting fakes, temporary DB."""
import pytest

import db
import graph
import quality
import summary

HADES = {"name": "Hades", "url": "https://rawg.io/games/hades", "text": "Hades. Developers: Supergiant Games.",
         "origin": "kb"}
ANSWER = "Hades was developed by Supergiant Games [S1]."


def plan(question="Who developed Hades?", in_scope=True):
    return {"standalone_question": question, "in_scope": in_scope, "question_type": "fact",
            "sub_questions": [question], "needs_web": False, "fallback": False}


def verdict(passed=True, target=None, feedback=""):
    return {"accuracy": 5 if passed else 2, "relevance": 5, "completeness": 5, "passed": passed,
            "feedback": feedback, "grounding": {"passed": True}, "retry_target": target}


def research_out(sources):
    return {"sources": sources, "notes": "", "kb_confidence": "high", "used_web": False, "fallback": False}


class Calls:
    """Fakes that count calls and keep their arguments. A callable result gets the call number."""

    def __init__(self):
        self.counts, self.args = {}, {}

    def fake(self, name, result):
        def run(*args, **kwargs):
            self.counts[name] = self.counts.get(name, 0) + 1
            self.args.setdefault(name, []).append((args, kwargs))
            value = result(self.counts[name]) if callable(result) else result
            if isinstance(value, Exception):
                raise value
            return value
        return run


@pytest.fixture
def agents(tmp_db, monkeypatch):
    defaults = {"make_plan": plan(), "recall": None, "run_research": research_out([HADES]),
                "write_answer": ANSWER, "check_quality": verdict(), "remember": None}
    monkeypatch.setattr(graph, "maybe_run_reflection", lambda background=True: "not due")
    graph._requests.clear()

    def install(**overrides):
        calls = Calls()
        for name, value in {**defaults, **overrides}.items():
            monkeypatch.setattr(graph, name, calls.fake(name, value))
        return calls
    return install


def test_approved_first_try_is_saved_with_its_trace_and_remembered(agents):
    calls = agents()
    result = graph.run_question("Who developed Hades?")
    assert set(result) >= {"answer", "sources", "scores", "status", "plan", "standalone_question", "trace",
                           "run_id", "prompt_version", "attempts"}
    assert (result["status"], result["attempts"], result["answer"]) == ("approved", 1, ANSWER)
    saved = db.get_run(result["run_id"])
    assert saved["status"] == "approved" and saved["kind"] == "research"
    assert result["trace"] and saved["trace"] == result["trace"]
    assert calls.counts["remember"] == 1


def test_grounding_failure_retries_the_summary_only(agents):
    calls = agents(check_quality=lambda n: verdict(False, "summary", "Cite the developer.") if n == 1 else verdict())
    result = graph.run_question("Who developed Hades?")
    assert result["status"] == "approved" and result["attempts"] == 2
    assert (calls.counts["run_research"], calls.counts["write_answer"]) == (1, 2)
    assert calls.args["write_answer"][1][1]["feedback"] == "Cite the developer."


def test_relevance_failure_retries_from_the_plan(agents):
    calls = agents(check_quality=lambda n: verdict(False, "plan", "Wrong game.") if n == 1 else verdict())
    result = graph.run_question("Who developed Hades?")
    assert result["status"] == "approved"
    assert (calls.counts["make_plan"], calls.counts["run_research"], calls.counts["write_answer"]) == (2, 2, 2)
    assert calls.args["make_plan"][1][1]["feedback"] == "Wrong game."
    assert calls.args["run_research"][1][1]["feedback"] == "Wrong game."
    assert calls.counts["recall"] == 1


def test_unconfirmed_after_three_failed_attempts(agents):
    calls = agents(check_quality=verdict(False, "summary", "Still wrong."))
    result = graph.run_question("Who developed Hades?")
    assert (result["status"], result["attempts"], calls.counts["write_answer"]) == ("unconfirmed", 3, 3)
    assert "remember" not in calls.counts


def test_verifier_unavailable_stops_without_retrying(agents):
    calls = agents(check_quality=verdict(False, None, "Verifier unavailable (RateLimitError)."))
    assert graph.run_question("Who developed Hades?")["status"] == "unconfirmed"
    assert calls.counts["write_answer"] == 1


def test_guardrail_block_calls_no_agent(agents):
    calls = agents()
    result = graph.run_question("Where can I download a cracked copy of Elden Ring?")
    assert result["status"] == "blocked" and calls.counts == {}
    assert result["trace"][0]["step"] == "guard" and db.get_run(result["run_id"])["kind"] == "blocked"


def test_personal_data_is_removed_before_planning_and_saving(agents):
    calls = agents()
    result = graph.run_question("I am bob@example.com, who developed Hades?")
    assert "bob@example.com" not in calls.args["make_plan"][0][0][0]
    assert "bob@example.com" not in db.get_run(result["run_id"])["question"]
    assert result["flags"]


def test_out_of_scope_skips_research(agents):
    calls = agents(make_plan=plan("How do I bake bread?", in_scope=False))
    result = graph.run_question("How do I bake bread?")
    assert result["status"] == "out_of_scope" and "run_research" not in calls.counts
    assert "video games" in result["answer"] and db.get_run(result["run_id"])["kind"] == "out_of_scope"


def test_cache_hit_skips_research(agents):
    cached = {"id": 7, "answer": "Supergiant Games [S1].", "sources": [HADES], "scores": verdict(),
              "cached_from": 7, "cache_distance": 0.01}
    calls = agents(recall=cached)
    result = graph.run_question("Who developed Hades?")
    assert (result["status"], result["answer"], result["cached_from"]) == ("cached", "Supergiant Games [S1].", 7)
    assert "run_research" not in calls.counts and db.get_run(result["run_id"])["kind"] == "cached"


def test_cache_can_be_turned_off(agents):
    calls = agents(recall={"id": 7, "answer": "x", "sources": [], "scores": {}, "cached_from": 7})
    assert graph.run_question("Who developed Hades?", use_cache=False)["status"] == "approved"
    assert "recall" not in calls.counts


def test_model_failure_gives_a_polite_error_and_is_saved(agents):
    agents(write_answer=RuntimeError("429 rate limit"))
    result = graph.run_question("Who developed Hades?")
    assert result["status"] == "error" and "try again" in result["answer"].lower()
    assert result["trace"][-1]["step"] == "error" and "RuntimeError" in result["trace"][-1]["error"]
    assert db.get_run(result["run_id"])["status"] == "error"


def test_empty_knowledge_base_gives_an_approved_abstention(agents, monkeypatch):
    calls = agents(run_research=research_out([]))
    monkeypatch.setattr(graph, "write_answer", summary.write_answer)
    monkeypatch.setattr(graph, "check_quality", quality.check_quality)
    result = graph.run_question("Who developed Zeppelin Pirates?")
    assert result["status"] == "approved" and "database" in result["answer"]
    assert "remember" not in calls.counts  # abstentions are not cached


def test_follow_up_gets_recent_history(agents):
    calls = agents()
    graph.run_question("and its sequel?", history=[{"question": "Who made Hades?", "answer": "Supergiant [S1]."}])
    assert "User: Who made Hades?" in calls.args["make_plan"][0][1]["history_text"]


def test_current_prompt_version_reaches_agents_and_run(agents):
    version = db.create_prompt_version(["Quote release dates exactly."])
    calls = agents()
    result = graph.run_question("Who developed Hades?")
    assert result["prompt_version"] == version and db.get_run(result["run_id"])["prompt_version"] == version
    assert "Quote release dates exactly." in calls.args["make_plan"][0][1]["lessons"]
    assert "Quote release dates exactly." in calls.args["write_answer"][0][1]["lessons"]


def test_rate_limit_per_session(agents, monkeypatch):
    agents()
    monkeypatch.setattr(graph.settings, "RATE_LIMIT_PER_MINUTE", 1)
    assert graph.run_question("Who developed Hades?", session_id="a")["status"] == "approved"
    limited = graph.run_question("Who developed Hades?", session_id="a")
    assert (limited["status"], limited["answer"], limited["run_id"]) == ("blocked", graph.RATE_LIMITED, None)
    assert graph.run_question("Who developed Hades?", session_id="b")["status"] == "approved"


def test_rate_limit_forgets_idle_sessions(agents, monkeypatch):
    import collections
    agents()
    clock = [1000.0]
    monkeypatch.setattr(graph, "_requests", collections.defaultdict(collections.deque))
    monkeypatch.setattr(graph.time, "monotonic", lambda: clock[0])
    graph.run_question("Who developed Hades?", session_id="old")
    clock[0] += 61
    graph.run_question("Who developed Hades?", session_id="new")
    assert "old" not in graph._requests and "new" in graph._requests
