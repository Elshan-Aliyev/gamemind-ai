"""Streamlit UI tests (AppTest runs app.py in-process; no network, temporary DB)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import db
import graph

APP = str(Path(__file__).resolve().parents[1] / "app.py")
HADES = {"name": "Hades", "url": "https://rawg.io/games/hades", "text": "Hades. Developers: Supergiant Games.",
         "origin": "kb"}
SCORES = {"accuracy": 5, "relevance": 5, "completeness": 5, "passed": True, "feedback": "",
          "grounding": {"passed": True, "checked": 1, "supported": 1, "issues": []}, "retry_target": None}


def texts(elements):
    return " ".join(str(e.value) for e in elements)


@pytest.fixture
def fake_workflow(tmp_db, monkeypatch):
    seen = []

    def run_question(question, history=None, *, use_cache=True, session_id=None):
        seen.append({"question": question, "history": history, "use_cache": use_cache, "session_id": session_id})
        run_id = db.save_run(question, "Hades was developed by Supergiant Games [S1].", [HADES], SCORES, "approved")
        return {"answer": "Hades was developed by Supergiant Games [S1].", "sources": [HADES], "scores": SCORES,
                "status": "approved", "standalone_question": question, "run_id": run_id, "prompt_version": 0,
                "attempts": 1, "notes": "", "cached_from": None, "flags": [],
                "plan": {"standalone_question": question, "question_type": "fact", "sub_questions": [question],
                         "needs_web": False, "in_scope": True, "fallback": False},
                "trace": [{"step": "plan", "agent": "planner", "model": "m", "ms": 5, "input_tokens": 10,
                           "output_tokens": 2, "retries": 0, "error": None, "note": "fact"}]}

    monkeypatch.setattr(graph, "run_question", run_question)
    return seen


def test_app_renders_with_an_empty_database(tmp_db):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "GameMind" in at.title[0].value


def test_answer_status_memory_and_feedback(fake_workflow):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("Who developed Hades?").run()
    assert not at.exception
    assert "Supergiant Games" in texts(at.markdown) and "approved" in texts(at.success).lower()
    first = fake_workflow[0]
    assert first["history"] == [] and first["use_cache"] is True and first["session_id"]

    at.chat_input[0].set_value("And when was it released?").run()
    assert fake_workflow[1]["history"] == [{"question": "Who developed Hades?",
                                            "answer": "Hades was developed by Supergiant Games [S1]."}]
    assert fake_workflow[1]["session_id"] == first["session_id"]

    at.toggle(key="memory").set_value(False).run()
    at.toggle(key="cache").set_value(False).run()
    at.chat_input[0].set_value("Who published it?").run()
    assert fake_workflow[2]["history"] == [] and fake_workflow[2]["use_cache"] is False

    at.button(key="chat-1-up").click().run()
    assert not at.exception and db.get_feedback_summary()["up"] == 1


def test_rate_limit_message_after_the_limit(tmp_db, monkeypatch):
    monkeypatch.setattr(graph.settings, "RATE_LIMIT_PER_MINUTE", 1)
    monkeypatch.setattr(graph, "make_plan", lambda question, **kwargs: {
        "standalone_question": question, "in_scope": True, "question_type": "fact",
        "sub_questions": [question], "needs_web": False, "fallback": False})
    monkeypatch.setattr(graph, "recall", lambda question: None)
    monkeypatch.setattr(graph, "run_research", lambda plan, **kwargs: {
        "sources": [HADES], "notes": "", "kb_confidence": "high", "used_web": False, "fallback": False})
    monkeypatch.setattr(graph, "write_answer", lambda question, sources, **kwargs: "Supergiant Games [S1].")
    monkeypatch.setattr(graph, "check_quality", lambda question, answer, sources, **kwargs: SCORES)
    monkeypatch.setattr(graph, "remember", lambda run_id, question: None)
    monkeypatch.setattr(graph, "maybe_run_reflection", lambda background=True: "not due")
    graph._requests.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("Who developed Hades?").run()
    at.chat_input[0].set_value("Who developed Hades II?").run()
    assert not at.exception and graph.RATE_LIMITED in texts(at.markdown)
