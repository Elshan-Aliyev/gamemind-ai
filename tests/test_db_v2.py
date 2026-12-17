"""Offline tests for the v2 database additions (migrations, traces, prompt versions)."""
import sqlite3

import pytest

import db

V1_SCHEMA = """
CREATE TABLE research_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, question TEXT NOT NULL, answer TEXT NOT NULL,
    sources_json TEXT NOT NULL, scores_json TEXT NOT NULL, status TEXT NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE reflection_lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT, lesson TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at TEXT NOT NULL);
"""


def test_migrates_v1_schema(tmp_path, monkeypatch):
    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(V1_SCHEMA)
    conn.execute("INSERT INTO research_runs (question, answer, sources_json, scores_json, status, created_at)"
                 " VALUES ('q', 'a', '[]', '{}', 'approved', '2026-12-01T00:00:00+00:00')")
    conn.commit()
    conn.close()
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    with sqlite3.connect(path) as check:
        cols = {row[1] for row in check.execute("PRAGMA table_info(research_runs)")}
    assert {"standalone_question", "prompt_version", "trace_json", "kind"} <= cols
    old = db.get_run(1)
    assert old["question"] == "q" and old["kind"] == "research" and old["trace"] == []


def test_save_run_with_trace_roundtrip(tmp_db):
    run_id = db.save_run("Who made Hades?", "Supergiant [S1]", [{"name": "Hades"}],
                         {"passed": True}, "approved", standalone_question="Who developed Hades?",
                         prompt_version=3, trace=[{"step": "plan", "ms": 5}], kind="research")
    run = db.get_run(run_id)
    assert run["standalone_question"] == "Who developed Hades?"
    assert run["prompt_version"] == 3
    assert run["trace"] == [{"step": "plan", "ms": 5}]
    assert run["kind"] == "research"
    assert db.get_recent_runs()[0]["trace"][0]["step"] == "plan"


def test_get_run_missing_returns_none(tmp_db):
    assert db.get_run(999) is None


def test_prompt_versions_increment(tmp_db):
    assert db.get_current_prompt_version() == (0, [])
    first = db.create_prompt_version(["cite every fact"])
    second = db.create_prompt_version(["cite every fact", "compare dates"], note="reflection")
    assert second == first + 1
    assert db.get_current_prompt_version() == (second, ["cite every fact", "compare dates"])


def test_meta_roundtrip(tmp_db):
    assert db.get_meta("last_reflection_at", "never") == "never"
    db.set_meta("last_reflection_at", "2026-12-10")
    db.set_meta("last_reflection_at", "2026-12-11")
    assert db.get_meta("last_reflection_at") == "2026-12-11"


def test_feedback_summary_and_validation(tmp_db):
    run_id = db.save_run("q", "a", [], {}, "approved")
    db.save_feedback(run_id, 1)
    db.save_feedback(run_id, -1)
    db.save_feedback(run_id, 1)
    assert db.get_feedback_summary() == {"up": 2, "down": 1}
    with pytest.raises(ValueError):
        db.save_feedback(run_id, 0)


def test_count_runs_by_kind(tmp_db):
    db.save_run("q1", "a", [], {}, "approved")
    db.save_run("q2", "a", [], {}, "blocked", kind="blocked")
    assert db.count_runs() == 2
    assert db.count_runs(kind="research") == 1
