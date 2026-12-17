"""Local SQLite persistence for GameMind AI.

Teammate integration contract:
    save_run(question, answer, sources, scores, status)
    get_recent_runs(days=14)
    save_lesson(text)
    get_lessons()

The database is kept outside the Git repository by default so a contributor
cannot accidentally commit local user conversations with the source code.
Override the location by setting GAMEMIND_DB_PATH if needed.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


DB_PATH = Path(
    os.environ.get("GAMEMIND_DB_PATH")
    or (Path.home() / ".gamemind-ai" / "gamemind.sqlite3")
).expanduser()


def get_db_path() -> Path:
    """Return the active database path (useful for troubleshooting)."""
    return DB_PATH


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 10000")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def _connection():
    """Commit/rollback and always close connections, including on Windows."""
    conn = _connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create the database schema if it does not exist. Safe to call repeatedly."""
    with _connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS research_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_research_runs_created
                ON research_runs(created_at DESC);
            CREATE TABLE IF NOT EXISTS reflection_lessons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lesson TEXT NOT NULL UNIQUE COLLATE NOCASE,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reflection_lessons_created
                ON reflection_lessons(created_at DESC);
            CREATE TABLE IF NOT EXISTS prompt_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lessons_json TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
                created_at TEXT NOT NULL
            );
            """
        )
        # v2 migration: add columns to databases created by v1 (safe to repeat).
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(research_runs)")}
        for column, ddl in _V2_RUN_COLUMNS.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE research_runs ADD COLUMN {column} {ddl}")


_V2_RUN_COLUMNS = {
    "standalone_question": "TEXT",
    "prompt_version": "INTEGER",
    "trace_json": "TEXT",
    "kind": "TEXT NOT NULL DEFAULT 'research'",
}


def save_run(
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    scores: dict[str, Any],
    status: str,
    *,
    standalone_question: str | None = None,
    prompt_version: int | None = None,
    trace: list[dict[str, Any]] | None = None,
    kind: str = "research",
) -> int:
    """Save one completed LangGraph run and return its SQLite row ID.

    The five positional arguments are the v1 contract. v2 adds keyword-only
    details: the planner's standalone question, the prompt version used,
    the run trace and the kind of run (research, cached, blocked, ...).
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")
    if not isinstance(sources, list):
        raise TypeError("sources must be a list")
    if not isinstance(scores, dict):
        raise TypeError("scores must be a dictionary")
    if not isinstance(status, str) or not status.strip():
        raise ValueError("status must be a non-empty string")

    init_db()
    with _connection() as conn:
        cursor = conn.execute(
            """INSERT INTO research_runs
               (question, answer, sources_json, scores_json, status, created_at,
                standalone_question, prompt_version, trace_json, kind)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                question.strip(),
                answer,
                json.dumps(sources, ensure_ascii=False),
                json.dumps(scores, ensure_ascii=False),
                status.strip(),
                _now(),
                standalone_question,
                prompt_version,
                json.dumps(trace or [], ensure_ascii=False),
                kind,
            ),
        )
        return int(cursor.lastrowid)


_RUN_COLUMNS = """id, question, answer, sources_json, scores_json, status, created_at,
                  standalone_question, prompt_version, trace_json, kind"""


def _run_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "sources": json.loads(row["sources_json"]),
        "scores": json.loads(row["scores_json"]),
        "status": row["status"],
        "created_at": row["created_at"],
        "standalone_question": row["standalone_question"],
        "prompt_version": row["prompt_version"],
        "trace": json.loads(row["trace_json"] or "[]"),
        "kind": row["kind"] or "research",
    }


def get_run(run_id: int) -> dict[str, Any] | None:
    """One saved run by id, or None."""
    init_db()
    with _connection() as conn:
        row = conn.execute(f"SELECT {_RUN_COLUMNS} FROM research_runs WHERE id = ?",
                           (run_id,)).fetchone()
    return _run_from_row(row) if row else None


def count_runs(kind: str | None = None, since: str | None = None) -> int:
    """Number of saved runs, optionally of one kind and/or created after `since` (ISO time)."""
    init_db()
    sql, args = "SELECT COUNT(*) FROM research_runs WHERE 1 = 1", []
    if kind:
        sql += " AND kind = ?"
        args.append(kind)
    if since:
        sql += " AND created_at > ?"
        args.append(since)
    with _connection() as conn:
        return int(conn.execute(sql, args).fetchone()[0])


def create_prompt_version(lessons: list[str], note: str = "") -> int:
    """Store the lessons that prompts should use from now on; returns the version id."""
    init_db()
    with _connection() as conn:
        cursor = conn.execute(
            "INSERT INTO prompt_versions (lessons_json, note, created_at) VALUES (?, ?, ?)",
            (json.dumps(list(lessons), ensure_ascii=False), note, _now()),
        )
        return int(cursor.lastrowid)


def get_current_prompt_version() -> tuple[int, list[str]]:
    """(version id, lessons) of the newest prompt version, or (0, []) if none exists."""
    init_db()
    with _connection() as conn:
        row = conn.execute(
            "SELECT id, lessons_json FROM prompt_versions ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return (int(row["id"]), json.loads(row["lessons_json"])) if row else (0, [])


def get_meta(key: str, default: str | None = None) -> str | None:
    init_db()
    with _connection() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(key: str, value: str) -> None:
    init_db()
    with _connection() as conn:
        conn.execute("INSERT INTO meta (key, value) VALUES (?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))


def save_feedback(run_id: int, rating: int) -> None:
    """Thumbs up (1) or down (-1) from the analyst for one run."""
    if rating not in (-1, 1):
        raise ValueError("rating must be 1 or -1")
    init_db()
    with _connection() as conn:
        conn.execute("INSERT INTO feedback (run_id, rating, created_at) VALUES (?, ?, ?)",
                     (int(run_id), rating, _now()))


def get_feedback_summary(days: int = 14) -> dict[str, int]:
    init_db()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="microseconds")
    with _connection() as conn:
        rows = conn.execute("SELECT rating, COUNT(*) AS n FROM feedback WHERE created_at >= ? "
                            "GROUP BY rating", (cutoff,)).fetchall()
    counts = {row["rating"]: row["n"] for row in rows}
    return {"up": int(counts.get(1, 0)), "down": int(counts.get(-1, 0))}


def get_recent_runs(days: int = 14, limit: int = 100) -> list[dict[str, Any]]:
    """Retrieve recent runs, newest first, with parsed sources and scores.

    Expected by the reflection and Streamlit UI components.
    """
    if not isinstance(days, int) or days < 0:
        raise ValueError("days must be a non-negative integer")
    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    init_db()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
        timespec="microseconds"
    )
    with _connection() as conn:
        rows = conn.execute(
            f"""SELECT {_RUN_COLUMNS}
               FROM research_runs
               WHERE created_at >= ?
               ORDER BY created_at DESC, id DESC LIMIT ?""",
            (cutoff, limit),
        ).fetchall()
    return [_run_from_row(row) for row in rows]


def save_lesson(text: str) -> bool:
    """Save a reflection lesson. Returns False if already saved (case-insensitive)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("lesson must be a non-empty string")
    init_db()
    with _connection() as conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO reflection_lessons (lesson, created_at) VALUES (?, ?)",
            (text.strip(), _now()),
        )
        return cursor.rowcount == 1


def get_lessons() -> list[str]:
    """Return accumulated lessons as strings, oldest first."""
    init_db()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT lesson FROM reflection_lessons ORDER BY id ASC"
        ).fetchall()
    return [str(row["lesson"]) for row in rows]
