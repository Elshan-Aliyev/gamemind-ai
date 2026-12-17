"""Offline tests for the Planner, Research and Summary agents (scripted fake models, no network)."""
import pytest
import requests
from langchain_core.messages import AIMessage

import config
import llm
import planner
import research
import summary


class ScriptedModel:
    """Fake chat model: returns scripted replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies, self.calls, self.tools = list(replies), [], []

    def bind_tools(self, tools, **kwargs):
        self.tools = [t.name for t in tools]
        return self

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, query, call_id):
    return {"name": name, "args": {"query": query}, "id": call_id, "type": "tool_call"}


def parsed(plan):
    return {"raw": AIMessage(""), "parsed": plan, "parsing_error": None}


def no_web(query):
    raise AssertionError("web search must not run")


HADES = {"name": "Hades", "url": "u/hades", "text": "Hades. Released: 2020-09-17.", "vector_distance": 0.2}
HADES2 = {"name": "Hades II", "url": "u/hades2", "text": "Hades II. Developers: Supergiant Games.",
          "vector_distance": 0.3}
KB = {"Hades": [HADES], "Hades II": [HADES2, {**HADES, "vector_distance": 0.6}]}
PLAN = {"standalone_question": "Compare Hades and Hades II", "in_scope": True, "question_type": "compare",
        "sub_questions": ["Hades", "Hades II"], "needs_web": False, "fallback": False}


def kb(query):
    return KB.get(query, [])


# --- Planner ---------------------------------------------------------------

def test_planner_returns_cleaned_structured_plan():
    model = ScriptedModel([parsed({"standalone_question": "Who developed Hades II?", "in_scope": True,
                                   "question_type": "fact", "needs_web": False,
                                   "sub_questions": ["Hades II developer", "Hades II developer", " ", "a", "b"]})])
    plan = planner.make_plan("who made the sequel?", history_text="User: Who made Hades?",
                             lessons="- Name games in full.", llm=model)
    assert plan == {"standalone_question": "Who developed Hades II?", "in_scope": True, "question_type": "fact",
                    "sub_questions": ["Hades II developer", "a", "b"], "needs_web": False, "fallback": False}
    system, human = model.calls[0]
    assert "- Name games in full." in system[1] and "User: Who made Hades?" in human[1]


def test_planner_falls_back_and_records_the_error():
    recorder = llm.TraceRecorder()
    plan = planner.make_plan("Who made Hades?", llm=ScriptedModel([RuntimeError("groq down")]), recorder=recorder)
    assert plan == {"standalone_question": "Who made Hades?", "in_scope": True, "question_type": "other",
                    "sub_questions": ["Who made Hades?"], "needs_web": False, "fallback": True}
    event = recorder.events[0]
    assert event["step"] == "plan" and event["error"].startswith("RuntimeError") and "fallback" in event["note"]


def test_planner_unparsable_output_falls_back():
    model = ScriptedModel([{"raw": AIMessage("oops"), "parsed": None, "parsing_error": ValueError("bad")}])
    assert planner.make_plan("Who made Hades?", llm=model)["fallback"] is True


def test_planner_unknown_question_type_becomes_other():
    model = ScriptedModel([parsed({"standalone_question": "Hades?", "in_scope": True, "question_type": "trivia",
                                   "sub_questions": [], "needs_web": True})])
    plan = planner.make_plan("Hades?", llm=model)
    assert plan["question_type"] == "other" and plan["sub_questions"] == ["Hades?"] and plan["needs_web"] is True


# --- Research --------------------------------------------------------------

def test_research_runs_tool_calls_and_dedupes_sources():
    model = ScriptedModel([
        AIMessage("", tool_calls=[call("search_knowledge_base", "Hades", "1"),
                                  call("search_knowledge_base", "Hades II", "2")]),
        AIMessage("Both games are in the database.")])
    out = research.run_research(PLAN, llm=model, kb_search=kb, web_search=no_web)
    assert model.tools == ["search_knowledge_base", "search_web"]
    assert [s["url"] for s in out["sources"]] == ["u/hades", "u/hades2"]
    assert set(out["sources"][0]) == {"name", "url", "text", "origin"} and out["sources"][0]["origin"] == "kb"
    assert out["notes"] == "Both games are in the database."
    assert (out["kb_confidence"], out["used_web"], out["fallback"]) == ("high", False, False)


def test_research_sources_alternate_between_searches_and_are_capped(monkeypatch):
    monkeypatch.setattr(config, "MAX_SOURCES", 3)
    many = {q: [{"name": f"{q}{i}", "url": f"u/{q}{i}", "text": "x", "vector_distance": 0.1} for i in range(5)]
            for q in ("a", "b")}
    model = ScriptedModel([AIMessage("", tool_calls=[call("search_knowledge_base", "a", "1"),
                                                     call("search_knowledge_base", "b", "2")]),
                           AIMessage("done")])
    out = research.run_research({**PLAN, "sub_questions": ["a", "b"]}, llm=model,
                                kb_search=lambda q: many[q], web_search=no_web)
    assert [s["name"] for s in out["sources"]] == ["a0", "b0", "a1"]


def test_research_refuses_web_until_kb_confidence_is_low(monkeypatch):
    monkeypatch.setattr(config, "KB_LOW_CONFIDENCE_DISTANCE", 0.5)
    far = [{"name": "Hollow Knight", "url": "u/hk", "text": "Hollow Knight.", "vector_distance": 0.9}]
    news = [{"name": "Silksong news", "url": "https://news.test/silksong", "text": "Out now.", "origin": "web"}]
    model = ScriptedModel([
        AIMessage("", tool_calls=[call("search_web", "Silksong release date", "1")]),
        AIMessage("", tool_calls=[call("search_knowledge_base", "Silksong", "2")]),
        AIMessage("", tool_calls=[call("search_web", "Silksong release date", "3")]),
        AIMessage("Found on the web.")])
    out = research.run_research({**PLAN, "sub_questions": ["Silksong"]}, llm=model,
                                kb_search=lambda q: far, web_search=lambda q: news)
    assert "not permitted" in model.calls[1][-1].content
    assert out["used_web"] is True and out["kb_confidence"] == "low"
    assert [s["url"] for s in out["sources"]] == ["u/hk", "https://news.test/silksong"]
    assert out["sources"][1]["origin"] == "web"


def test_research_falls_back_to_direct_search_when_model_fails():
    recorder = llm.TraceRecorder()
    out = research.run_research(PLAN, llm=ScriptedModel([RuntimeError("groq down")]), recorder=recorder,
                                kb_search=kb, web_search=no_web)
    assert out["fallback"] is True and [s["url"] for s in out["sources"]] == ["u/hades", "u/hades2"]
    assert recorder.events[0]["step"] == "research" and recorder.events[0]["error"]


def test_research_still_searches_when_model_skips_tools():
    out = research.run_research(PLAN, llm=ScriptedModel([AIMessage("I already know.")]),
                                kb_search=kb, web_search=no_web)
    assert [s["url"] for s in out["sources"]] == ["u/hades", "u/hades2"] and out["fallback"] is False


def test_research_stops_after_max_tool_rounds(monkeypatch):
    monkeypatch.setattr(config, "MAX_TOOL_ROUNDS", 2)
    looping = [AIMessage("", tool_calls=[call("search_knowledge_base", "Hades", str(i))]) for i in range(5)]
    model = ScriptedModel(looping)
    out = research.run_research(PLAN, llm=model, kb_search=kb, web_search=no_web)
    assert len(model.calls) == 2 and [s["url"] for s in out["sources"]] == ["u/hades"]


# --- Summary ---------------------------------------------------------------

def test_summary_abstains_without_sources_and_without_a_model_call():
    model = ScriptedModel([])
    answer = summary.write_answer("Who made Zeppelin Pirates?", [], llm=model)
    assert "does not contain" in answer and model.calls == []


def test_summary_prompt_has_lessons_format_feedback_and_numbered_sources():
    model = ScriptedModel([AIMessage("Supergiant Games developed Hades 【S1】.")])
    answer = summary.write_answer(
        "Compare Hades and Hades II", [{"name": "Hades", "url": "u/hades", "text": "Hades. Developers: Supergiant Games."}],
        question_type="compare", lessons="- Quote dates exactly.", feedback="Cite the developer.", llm=model)
    assert answer == "Supergiant Games developed Hades [S1]."
    system, human = model.calls[0]
    assert "- Quote dates exactly." in system[1] and "table" in system[1]
    assert "[S1] Hades (u/hades)" in human[1] and "Cite the developer." in human[1]


def test_summary_errors_propagate():
    with pytest.raises(RuntimeError):
        summary.write_answer("Q?", [HADES], llm=ScriptedModel([RuntimeError("groq down")]))


def test_summary_normalises_non_breaking_hyphens_and_spaces():
    model = ScriptedModel([AIMessage("Released on 2020‑09‑17 [S1].")])
    assert summary.write_answer("When?", [HADES], llm=model) == "Released on 2020-09-17 [S1]."


def test_web_search_failure_is_told_to_the_model_and_recorded_in_the_trace():
    def broken(query):
        raise requests.Timeout("tavily down")

    model = ScriptedModel([AIMessage("", tool_calls=[call("search_web", "Silksong news", "1")]),
                           AIMessage("Nothing new.")])
    recorder = llm.TraceRecorder()
    out = research.run_research({**PLAN, "needs_web": True}, llm=model, recorder=recorder,
                                kb_search=kb, web_search=broken)
    assert "web search failed" in model.calls[1][-1].content
    assert "web search failed: Timeout" in recorder.events[0]["note"]
    assert out["used_web"] is False
