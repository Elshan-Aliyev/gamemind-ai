"""Streamlit front end for the GameMind AI group project (Member 4).

Run from the repository root:
    python -m streamlit run app.py

Research is performed by graph.run_question(), which saves every run with its
trace; the UI never inserts a duplicate run. v2 adds conversation memory and
answer-cache toggles, a badge for every run status, plan / grounding / trace
panels, 👍/👎 feedback and the reflection schedule.
"""

from __future__ import annotations

import uuid
from urllib.parse import urlsplit

import streamlit as st
from dotenv import load_dotenv

import config
from db import (get_current_prompt_version, get_lessons, get_recent_runs, init_db,
                save_feedback)

load_dotenv()
st.set_page_config(
    page_title="GameMind AI | Gaming Research",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

BADGES = {
    "approved": ("success", "Status: approved — checked against the sources"),
    "unconfirmed": ("warning", "Status: unconfirmed — the verifier could not confirm every part of this answer"),
    "cached": ("info", "Status: from memory — a verified answer to the same question, reused"),
    "blocked": ("error", "Status: blocked by the input guardrail"),
    "out_of_scope": ("info", "Status: out of scope — GameMind researches video games only"),
    "error": ("error", "Status: error — the research could not be completed"),
}
ANSWERED = {"approved", "unconfirmed", "cached"}  # statuses with an answer worth remembering or rating


def _sources_section(sources: object, prefix: str) -> None:
    """Render sources consistently for the current answer and saved history."""
    if not isinstance(sources, list) or not sources:
        st.caption("No sources were returned for this answer.")
        return
    for index, item in enumerate(sources, 1):
        if not isinstance(item, dict):
            st.caption(f"[S{index}] {str(item)}")
            continue
        name = str(item.get("name") or f"Source {index}")
        origin = "web" if item.get("origin") == "web" else "game database"
        text = str(item.get("text") or "")
        url = str(item.get("url") or "")
        with st.expander(f"[S{index}] {name} · {origin}", expanded=False):
            if text:
                st.write(text)
            if url and urlsplit(url).scheme in {"http", "https"}:
                st.link_button(
                    "Open source",
                    url,
                    key=f"{prefix}-source-{index}",
                )
            elif url:
                st.caption("Source URL omitted: unsupported link scheme.")


def _score_section(scores: object) -> None:
    if not isinstance(scores, dict) or not scores:
        st.caption("No evaluation scores available.")
        return
    cols = st.columns(3)
    for col, key, label in zip(
        cols,
        ["accuracy", "relevance", "completeness"],
        ["Accuracy", "Relevance", "Completeness"],
    ):
        value = scores.get(key)
        with col:
            st.metric(label, f"{value}/5" if isinstance(value, (int, float)) else "—")
    passed = scores.get("passed")
    if passed is not None:
        st.caption(f"Quality gate: {'passed' if passed else 'needs improvement'}")
    grounding = scores.get("grounding")
    if isinstance(grounding, dict):
        if grounding.get("abstained"):
            st.caption("Grounding check: the answer says the evidence does not cover the question.")
        else:
            st.caption(f"Grounding check: {'passed' if grounding.get('passed') else 'failed'} — "
                       f"{grounding.get('supported', 0)} of {grounding.get('checked', 0)} checked facts "
                       "(dates, years, scores, developers) found in the cited sources.")
        for issue in grounding.get("issues") or []:
            st.caption(f"• {issue}")
    if scores.get("feedback"):
        st.info(str(scores["feedback"]))


def _plan_section(result: dict) -> None:
    plan = result.get("plan") or {}
    st.write(f"**Question as researched:** {result.get('standalone_question') or plan.get('standalone_question', '')}")
    st.write(f"**Type:** {plan.get('question_type', '—')} · **Web search:** "
             f"{'planned' if plan.get('needs_web') else 'only if the game database is not confident'}")
    searches = plan.get("sub_questions") or []
    if searches:
        st.write("**Searches:** " + "; ".join(str(s) for s in searches))
    if plan.get("fallback"):
        st.caption("The planner was unavailable, so a simple plan was used.")
    if result.get("notes"):
        st.caption(f"Research notes: {result['notes']}")


def _trace_section(trace: object) -> None:
    rows = [{"step": e.get("step"), "agent": e.get("agent"), "model": e.get("model"), "ms": e.get("ms"),
             "tokens in": e.get("input_tokens"), "tokens out": e.get("output_tokens"),
             "retries": e.get("retries"), "error": e.get("error") or "", "note": e.get("note") or ""}
            for e in (trace if isinstance(trace, list) else []) if isinstance(e, dict)]
    if not rows:
        st.caption("No trace recorded for this run.")
        return
    st.dataframe(rows, hide_index=True)
    tokens = sum((r["tokens in"] or 0) + (r["tokens out"] or 0) for r in rows)
    st.caption(f"Total: {sum(r['ms'] or 0 for r in rows) / 1000:.1f} s, {tokens} tokens")


def _feedback_section(run_id: int, prefix: str) -> None:
    given = st.session_state.setdefault("feedback_given", {})
    if run_id not in given:
        up, down, _ = st.columns([1, 1, 8])
        rating = 1 if up.button("👍", key=f"{prefix}-up", help="Helpful answer") else (
            -1 if down.button("👎", key=f"{prefix}-down", help="Not helpful") else 0)
        if not rating:
            return
        try:
            save_feedback(run_id, rating)
        except Exception as error:
            st.error(f"Could not save feedback ({type(error).__name__}).")
            return
        given[run_id] = rating
    st.caption("Thanks, your feedback was saved. The Reflection agent uses it.")


def _result_section(result: dict, prefix: str, *, feedback: bool = False) -> None:
    status = str(result.get("status", "unknown"))
    kind, label = BADGES.get(status, ("info", f"Status: {status}"))
    getattr(st, kind)(label)
    st.markdown(str(result.get("answer", "No answer returned.")))
    if result.get("flags"):
        st.caption("Removed from your question before research: " + ", ".join(map(str, result["flags"])) + ".")
    if status in ANSWERED:
        with st.expander("Quality evaluation", expanded=True):
            _score_section(result.get("scores", {}))
        with st.expander("Retrieved evidence", expanded=False):
            _sources_section(result.get("sources", []), prefix)
    if result.get("plan"):
        with st.expander("Plan", expanded=False):
            _plan_section(result)
    with st.expander("Run trace", expanded=False):
        _trace_section(result.get("trace"))
    if feedback and status in ANSWERED and result.get("run_id"):
        _feedback_section(int(result["run_id"]), prefix)


def _history() -> list[dict]:
    """The last answered turns, using the cleaned standalone questions (no personal data)."""
    turns, messages = [], st.session_state.messages
    for index, message in enumerate(messages):
        result = message.get("result") or {}
        if message["role"] == "assistant" and result.get("status") in ANSWERED and index > 0:
            question = result.get("standalone_question") or messages[index - 1].get("content", "")
            turns.append({"question": question, "answer": result.get("answer", "")})
    return turns[-config.HISTORY_TURNS:]


def _run_research(question: str, history: list[dict], use_cache: bool, session_id: str) -> dict:
    """Lazy import: the interface opens even before Groq is configured."""
    from graph import run_question

    result = run_question(question, history=history, use_cache=use_cache, session_id=session_id)
    if not isinstance(result, dict):
        raise TypeError("graph.run_question() must return a dictionary")
    required = {"answer", "sources", "scores", "status"}
    missing = required - set(result)
    if missing:
        raise ValueError(f"graph.run_question() omitted keys: {sorted(missing)}")
    return result


def _reflection_tab() -> None:
    st.subheader("Quality reflection and lessons")
    st.caption("The Reflection agent reviews recent runs, saves lessons and builds a new prompt version "
               "that the Planner and Summary agents use. It runs by itself every "
               f"{config.REFLECTION_EVERY_DAYS} days or {config.REFLECTION_EVERY_RUNS} new runs.")
    try:
        from reflection import compute_metrics, reflection_due, run_reflection

        due, reason = reflection_due()
        metrics = compute_metrics(get_recent_runs(days=14, limit=1000))
        version, prompt_lessons = get_current_prompt_version()
    except Exception as error:
        st.error(f"Could not read reflection data ({type(error).__name__}).")
        return
    st.info("Next reflection: due now" if due else f"Next reflection: {reason}")

    cols = st.columns(5)
    cols[0].metric("Research runs (14 days)", metrics["total_runs"])
    cols[1].metric("Approval rate", f"{metrics['approval_rate']}%")
    cols[2].metric("Grounding failures", f"{metrics['grounding_failure_rate']}%")
    cols[3].metric("Answers from memory", metrics["cache_hits"])
    cols[4].metric("👍 / 👎", f"{metrics['feedback_up']} / {metrics['feedback_down']}")
    st.caption(f"Average accuracy {metrics['average_accuracy']}/5 · average latency "
               f"{metrics['avg_latency_ms'] / 1000:.1f} s · average tokens per run {metrics['avg_tokens']}")
    if metrics["by_prompt_version"]:
        st.write("**Results by prompt version**")
        st.dataframe([{"prompt version": v, **m} for v, m in metrics["by_prompt_version"].items()],
                     hide_index=True)

    st.write(f"**Lessons in the current prompt (version {version})**")
    if prompt_lessons:
        for lesson in prompt_lessons:
            st.write(f"- {lesson}")
    else:
        st.caption("No prompt version yet: the agents use their base prompts.")
    lessons = get_lessons()
    with st.expander(f"All saved lessons ({len(lessons)})", expanded=False):
        if lessons:
            for index, lesson in enumerate(lessons, 1):
                st.write(f"{index}. {lesson}")
        else:
            st.info("No reflection lessons saved yet.")

    if st.button("Run reflection now"):
        with st.spinner("Reflecting on recent runs..."):
            try:
                st.session_state.reflection_result = run_reflection()
            except Exception as error:
                st.error(f"Reflection could not run ({type(error).__name__}).")
            else:
                st.rerun()
    if "reflection_result" in st.session_state:
        st.success("Reflection completed.")
        st.json(st.session_state.reflection_result)


def _app() -> None:
    try:
        init_db()
    except Exception as error:
        st.error(f"Cannot initialize the local SQLite database: {type(error).__name__}")
        st.stop()

    st.session_state.setdefault("session_id", uuid.uuid4().hex)
    st.session_state.setdefault("messages", [])
    st.title("🎮 GameMind AI")
    st.caption("Gaming research assistant · guardrail → plan → research → answer → verify → save")

    with st.sidebar:
        st.header("GameMind AI")
        st.write("AI research assistant for video game questions.")
        memory_on = st.toggle("Conversation memory", value=True, key="memory",
                              help=f"Use the last {config.HISTORY_TURNS} answered turns to understand follow-ups.")
        cache_on = st.toggle("Answer cache", value=True, key="cache",
                             help=f"Reuse a verified answer to the same question from the last "
                                  f"{config.CACHE_MAX_AGE_DAYS} days.")
        if st.button("New conversation"):
            st.session_state.messages = []
            st.rerun()
        with st.expander("Models per agent", expanded=False):
            for role in config.MODELS:
                st.caption(f"{role}: {config.model_for(role)}")

    ask_tab, history_tab, reflection_tab = st.tabs(
        ["💬 Ask GameMind", "🗃️ Saved research", "🔍 Reflection"]
    )

    with ask_tab:
        st.subheader("Ask a question about a video game")
        st.caption("Examples: Who developed Hades and when was it released? · "
                   "Compare Hades and Dead Cells · And what about its sequel?")
        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.write(msg["content"])
                else:
                    _result_section(msg["result"], f"chat-{i}", feedback=True)

        question = st.chat_input(
            "Ask about a game's release date, developer, ratings or platforms...",
            max_chars=config.MAX_INPUT_CHARS,
            key="gaming-question",
        )
        if question and question.strip():
            question = question.strip()
            history = _history() if memory_on else []
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Planning, researching and checking the answer..."):
                    try:
                        result = _run_research(question, history, cache_on, st.session_state.session_id)
                    except Exception as error:
                        st.error(
                            f"Unable to run the research workflow ({type(error).__name__}). "
                            "Check that GROQ_API_KEY is set, required Python packages "
                            "are installed, and the agents are configured."
                        )
                    else:
                        # graph.py saves every run. Do not duplicate it.
                        _result_section(result, f"chat-{len(st.session_state.messages)}", feedback=True)
                        st.session_state.messages.append(
                            {"role": "assistant", "result": result}
                        )

    with history_tab:
        st.subheader("Recent research history")
        lookback = st.selectbox("History window", [7, 14, 30, 90, 365], index=1)
        try:
            runs = get_recent_runs(days=lookback)
        except Exception as error:
            st.error(f"Could not read saved research: {type(error).__name__}")
            runs = []
        if runs:
            cols = st.columns(5)
            cols[0].metric("Saved runs", len(runs))
            for col, (status, label) in zip(cols[1:], [("approved", "Approved"), ("unconfirmed", "Unconfirmed"),
                                                       ("cached", "From memory"), ("blocked", "Blocked")]):
                col.metric(label, sum(r.get("status") == status for r in runs))
            for run in runs:
                date_label = str(run.get("created_at", ""))[:19].replace("T", " ")
                title = f"{date_label} | {run['question']}"
                with st.expander(title, expanded=False):
                    st.write(f"**Question:** {run['question']}")
                    _result_section(run, f"history-{run['id']}")
        else:
            st.info("No saved research in this period. Completed runs will appear here.")

    with reflection_tab:
        _reflection_tab()


if __name__ == "__main__":
    _app()
