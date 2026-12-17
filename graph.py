"""GameMind workflow (LangGraph).

guard -> plan -> recall -> research -> summarize -> verify -> save

- guard:     input guardrail: personal data removed; piracy, cheating software
             and prompt injection blocked                              [code]
- plan:      Planner agent, given the last chat turns and the current
             lessons from reflection                                   [LLM 120B]
- recall:    episodic memory: reuse a recent approved answer           [code]
- research:  Research agent with knowledge-base and web tools          [LLM 20B]
- summarize: Summary agent writes the cited answer                     [LLM 20B]
- verify:    grounding check, then the LLM judge                       [code + LLM 120B]
             approved -> save; wording problem -> summarize again;
             wrong or missing evidence -> plan again; after 2 retries -> unconfirmed
- save:      run and trace saved, approved answers remembered,
             reflection started in the background when it is due

Early exits: blocked, out_of_scope, cached, error (a polite message, never a
stack trace).
"""
import functools
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

import config as settings
from db import save_run
from guardrails import check_input
from llm import TraceRecorder, error_text
from memory import format_history, procedural_context, recall, remember
from planner import make_plan
from quality import check_quality
from reflection import maybe_run_reflection
from research import run_research
from summary import write_answer

OUT_OF_SCOPE = ("GameMind answers questions about video games: releases, studios, platforms, genres, "
                "ratings, recommendations and gaming news. This question looks like it is about "
                "something else, so no research was run.")
ERROR = ("Sorry, GameMind could not finish this answer because the language model is busy or "
         "unavailable right now. Please try again in a minute.")
RATE_LIMITED = "You are asking faster than GameMind can research. Please wait a minute and try again."
KIND = {"blocked": "blocked", "out_of_scope": "out_of_scope", "cached": "cached"}

_requests: dict[str, deque] = defaultdict(deque)  # session id -> request times (rate limit)


class State(TypedDict, total=False):
    question: str               # the user's text with personal data removed
    history: list
    use_cache: bool
    flags: list
    plan: dict
    standalone_question: str
    lessons: str
    prompt_version: int
    sources: list
    notes: str
    used_web: bool
    answer: str
    scores: dict
    feedback: str
    retry_target: str | None
    attempts: int
    status: str
    cached_from: int | None
    run_id: int | None


@dataclass
class RunContext:
    recorder: TraceRecorder


def _safe(node):
    """Turn an exception in a node into the polite `error` status (recorded in the trace)."""
    @functools.wraps(node)
    def wrapped(state: State, runtime: Runtime[RunContext]) -> dict:
        try:
            return node(state, runtime)
        except Exception as error:
            with runtime.context.recorder.step("error", node.__name__.removesuffix("_node")) as event:
                event["error"] = error_text(error)
            return {"status": "error", "answer": ERROR}
    return wrapped


def guard_node(state: State, runtime: Runtime[RunContext]) -> dict:
    with runtime.context.recorder.step("guard", "guardrail") as event:
        result = check_input(state["question"])
        event["note"] = (result["reason"] or "allowed") + (
            f"; removed: {', '.join(result['flags'])}" if result["flags"] else "")
    update = {"question": result["clean_text"], "flags": list(result["flags"])}
    if not result["allowed"]:
        update.update(status="blocked", answer=result["message"])
    return update


def plan_node(state: State, runtime: Runtime[RunContext]) -> dict:
    version, lessons = procedural_context()
    retrying = state.get("retry_target") == "plan"
    plan = make_plan(state["question"], history_text=format_history(state.get("history")),
                     feedback=state.get("feedback", "") if retrying else "", lessons=lessons,
                     recorder=runtime.context.recorder)
    update = {"plan": plan, "standalone_question": plan["standalone_question"], "lessons": lessons,
              "prompt_version": version}
    if not plan["in_scope"]:
        update.update(status="out_of_scope", answer=OUT_OF_SCOPE)
    return update


def recall_node(state: State, runtime: Runtime[RunContext]) -> dict:
    with runtime.context.recorder.step("recall", "memory") as event:
        hit = recall(state["standalone_question"])
        event["note"] = (f"hit: run {hit['cached_from']} (distance {hit.get('cache_distance', 0):.3f})"
                         if hit else "miss")
    if not hit:
        return {}
    return {"status": "cached", "answer": hit["answer"], "sources": hit["sources"], "scores": hit["scores"],
            "cached_from": hit["cached_from"]}


def research_node(state: State, runtime: Runtime[RunContext]) -> dict:
    retrying = state.get("retry_target") == "plan"
    result = run_research(state["plan"], feedback=state.get("feedback", "") if retrying else "",
                          recorder=runtime.context.recorder)
    return {"sources": result["sources"], "notes": result["notes"], "used_web": result["used_web"]}


def summarize_node(state: State, runtime: Runtime[RunContext]) -> dict:
    attempts = state.get("attempts", 0) + 1
    answer = write_answer(state["standalone_question"], state.get("sources") or [],
                          question_type=state["plan"].get("question_type", "fact"),
                          lessons=state.get("lessons", ""),
                          feedback=state.get("feedback", "") if attempts > 1 else "",
                          recorder=runtime.context.recorder)
    return {"answer": answer, "attempts": attempts}


def verify_node(state: State, runtime: Runtime[RunContext]) -> dict:
    recorder = runtime.context.recorder
    scores = check_quality(state["standalone_question"], state["answer"], state.get("sources") or [],
                           recorder=recorder)
    if scores["passed"]:
        update = {"scores": scores, "status": "approved"}
    elif state["attempts"] > settings.MAX_RETRIES or not scores.get("retry_target"):
        update = {"scores": scores, "status": "unconfirmed"}
    else:
        update = {"scores": scores, "feedback": scores.get("feedback", ""), "retry_target": scores["retry_target"]}
    with recorder.step("decide", "workflow") as event:
        event["note"] = update.get("status") or f"retry via {update['retry_target']}: {update['feedback'][:150]}"
    return update


def save_node(state: State, runtime: Runtime[RunContext]) -> dict:
    status = state.get("status") or "error"
    sources = state.get("sources") or []
    try:
        run_id = save_run(state.get("question", ""), state.get("answer") or ERROR, sources,
                          state.get("scores") or {}, status, standalone_question=state.get("standalone_question"),
                          prompt_version=state.get("prompt_version"), trace=runtime.context.recorder.events,
                          kind=KIND.get(status, "research"))
    except Exception as error:  # the answer is still returned if saving fails
        print(f"[graph] could not save the run: {error_text(error)}")
        return {"run_id": None}
    try:
        if status == "approved" and sources:  # abstentions are not cached
            remember(run_id, state["standalone_question"])
        maybe_run_reflection(background=True)
    except Exception as error:
        print(f"[graph] memory or reflection step failed: {error_text(error)}")
    return {"run_id": run_id}


def _next(step: str):
    return lambda state: "save" if state.get("status") else step


def _after_plan(state: State) -> str:
    if state.get("status"):
        return "save"
    return "recall" if state.get("use_cache", True) and not state.get("attempts") else "research"


def _after_verify(state: State) -> str:
    return "save" if state.get("status") else ("summarize" if state["retry_target"] == "summary" else "plan")


builder = StateGraph(State, context_schema=RunContext)
for name, node in [("guard", guard_node), ("plan", plan_node), ("recall", recall_node),
                   ("research", research_node), ("summarize", summarize_node), ("verify", verify_node)]:
    builder.add_node(name, _safe(node))
builder.add_node("save", save_node)
builder.add_edge(START, "guard")
builder.add_conditional_edges("guard", _next("plan"), ["plan", "save"])
builder.add_conditional_edges("plan", _after_plan, ["recall", "research", "save"])
builder.add_conditional_edges("recall", _next("research"), ["research", "save"])
builder.add_conditional_edges("research", _next("summarize"), ["summarize", "save"])
builder.add_conditional_edges("summarize", _next("verify"), ["verify", "save"])
builder.add_conditional_edges("verify", _after_verify, ["summarize", "plan", "save"])
builder.add_edge("save", END)
graph = builder.compile()


def _rate_limited(session_id: str | None) -> bool:
    if not session_id:
        return False
    now = time.monotonic()
    for idle in [sid for sid, times in _requests.items() if not times or now - times[-1] > 60]:
        del _requests[idle]  # idle sessions are forgotten, so the store does not grow for ever
    window = _requests[session_id]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= settings.RATE_LIMIT_PER_MINUTE:
        return True
    window.append(now)
    return False


def run_question(question: str, history: list[dict] | None = None, *, use_cache: bool = True,
                 session_id: str | None = None) -> dict:
    """Answer one question. Keeps the v1 keys (answer, sources, scores, status) and adds
    plan, standalone_question, trace, run_id, prompt_version, attempts, notes, cached_from, flags.

    history: earlier turns [{"question", "answer"}], used to understand follow-ups.
    session_id: when given, at most RATE_LIMIT_PER_MINUTE questions per minute for that session.
    """
    recorder = TraceRecorder()
    if _rate_limited(session_id):
        with recorder.step("guard", "guardrail") as event:
            event["note"] = "rate_limited"
        final = {"status": "blocked", "answer": RATE_LIMITED}
    else:
        try:
            final = graph.invoke({"question": question or "", "history": history or [],
                                  "use_cache": use_cache, "attempts": 0}, context=RunContext(recorder))
        except Exception as error:  # a bug in the workflow itself: still answer politely
            print(f"[graph] workflow failed: {error_text(error)}")
            final = {"status": "error", "answer": ERROR}
    return {"answer": final.get("answer") or ERROR, "sources": final.get("sources") or [],
            "scores": final.get("scores") or {}, "status": final.get("status") or "error",
            "plan": final.get("plan") or {},
            "standalone_question": final.get("standalone_question") or final.get("question", ""),
            "trace": recorder.events, "run_id": final.get("run_id"),
            "prompt_version": final.get("prompt_version") or 0, "attempts": final.get("attempts", 0),
            "notes": final.get("notes", ""), "cached_from": final.get("cached_from"),
            "flags": final.get("flags") or []}


if __name__ == "__main__":
    result = run_question("Who developed Hades and when was it released?")
    print("STATUS:", result["status"])
    print("ANSWER:", result["answer"])
    print("SCORES:", result["scores"])
