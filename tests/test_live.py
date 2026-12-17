"""Live checks against Groq, Tavily and the built knowledge base.

They use API quota (about 25,000 Groq tokens), so they only run when asked:
    GAMEMIND_LIVE=1 pytest -m live          (Windows: set GAMEMIND_LIVE=1 && pytest -m live)
"""
import os

import pytest

import graph
import planner
import tools

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(os.environ.get("GAMEMIND_LIVE") != "1", reason="set GAMEMIND_LIVE=1")]


@pytest.fixture(autouse=True)
def isolated(tmp_db, monkeypatch):
    """Temporary run history and answer cache; no background reflection."""
    monkeypatch.setattr(graph, "maybe_run_reflection", lambda background=True: "skipped in tests")
    graph._requests.clear()


def test_planner_returns_a_structured_plan():
    plan = planner.make_plan("Compare Hades and Dead Cells")
    assert plan["fallback"] is False and plan["in_scope"] is True
    assert plan["question_type"] == "compare" and len(plan["sub_questions"]) >= 2


def test_tavily_web_search_returns_results():
    results = tools.search_web("Hollow Knight Silksong release date")
    assert results and all(r["url"].startswith("http") and r["origin"] == "web" for r in results)


def test_fact_question_is_verified_and_cited():
    result = graph.run_question("Who developed Hades and when was it released?", use_cache=False)
    assert result["status"] == "approved", result["scores"].get("feedback")
    assert "[S" in result["answer"] and "Supergiant" in result["answer"]
    assert {e["step"] for e in result["trace"]} >= {"guard", "plan", "research", "summarize", "decide"}


def test_comparison_then_follow_up_uses_memory():
    first = graph.run_question("Compare Hades and Dead Cells.", use_cache=False)
    assert first["status"] in {"approved", "unconfirmed"}
    assert {"Hades", "Dead Cells"} <= {s["name"] for s in first["sources"]}
    follow = graph.run_question("Which of the two came out first?", use_cache=False,
                                history=[{"question": first["standalone_question"], "answer": first["answer"]}])
    assert "Hades" in follow["standalone_question"] and "Dead Cells" in follow["standalone_question"]
    assert follow["status"] in {"approved", "unconfirmed"}
