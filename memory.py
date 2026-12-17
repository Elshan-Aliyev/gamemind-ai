"""Agent memory for GameMind.

- Working memory:    the LangGraph state of one run (graph.py).
- Short-term memory: the last few chat turns, so the planner can turn a follow-up
                     ("and who made its sequel?") into a standalone question.
- Episodic memory:   past runs in SQLite (db.py) and, for approved answers, a
                     Chroma `episodes` collection used as an answer cache.
- Semantic memory:   the game knowledge base (ingest.py, tools.py).
- Procedural memory: lessons from reflection, versioned in SQLite and added to
                     the planner and summary prompts.
"""
import re
from datetime import datetime, timedelta, timezone

import chromadb

import config
import db

EPISODES = "episodes"
_CITATION = re.compile(r"\s*\[S\d+(?:\s*[,;]\s*S?\d+)*\]")
_WORD = re.compile(r"\w+")
_ROMAN = {"ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}  # "i" left out: it is also a pronoun


def normalise_question(question: str) -> str:
    """Lower-case words without punctuation, so case and punctuation never decide a cache match."""
    return " ".join(_WORD.findall(question.lower()))


def question_numbers(question: str) -> set[str]:
    """Numbers and roman numerals in a question: what tells FIFA 22 from FIFA 23 or Hades from Hades II."""
    return {word for word in normalise_question(question).split()
            if word in _ROMAN or any(ch.isdigit() for ch in word)}


def format_history(history: list[dict] | None, turns: int | None = None, max_answer_chars: int = 300) -> str:
    """The last `turns` chat turns as "User: ..." / "GameMind: ..." lines ("" when there are none)."""
    turns = config.HISTORY_TURNS if turns is None else turns
    lines = []
    for turn in (history or [])[-turns:] if turns > 0 else []:
        question = " ".join(str(turn.get("question") or "").split())
        answer = " ".join(_CITATION.sub("", str(turn.get("answer") or "")).split())
        if len(answer) > max_answer_chars:
            answer = answer[:max_answer_chars].rstrip() + "..."
        if question:
            lines.append(f"User: {question}")
        if answer:
            lines.append(f"GameMind: {answer}")
    return "\n".join(lines)


def episodes_collection(path: str | None = None, embedding_function=None):
    """The episodic-memory collection, stored next to the SQLite run history."""
    client = chromadb.PersistentClient(path=path or str(db.get_db_path().parent / "episodes"))
    kwargs = {"embedding_function": embedding_function} if embedding_function else {}
    return client.get_or_create_collection(EPISODES, **kwargs)


def _is_reusable(run: dict | None) -> bool:
    return bool(run) and run["status"] == "approved" and run.get("kind", "research") == "research"


def remember(run_id: int, question: str, collection=None) -> None:
    """Store the question of an approved research run so a repeat can be answered from memory."""
    if not isinstance(question, str) or not question.strip() or not _is_reusable(db.get_run(run_id)):
        return
    collection = collection if collection is not None else episodes_collection()
    collection.upsert(ids=[str(run_id)], documents=[normalise_question(question)],
                      metadatas=[{"run_id": int(run_id)}])


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def recall(question: str, collection=None, *, max_distance: float | None = None,
           max_age_days: int | None = None, now: datetime | None = None) -> dict | None:
    """The stored approved run for a near-identical question asked recently, or None.

    A stored question only matches when it names the same numbers and roman numerals, because
    sequels and yearly editions ("NBA 2K20" / "NBA 2K21") embed almost identically.
    The returned run (db.get_run shape) adds `cached_from` (its run id) and `cache_distance`.
    """
    if not isinstance(question, str) or not normalise_question(question):
        return None
    collection = collection if collection is not None else episodes_collection()
    if collection.count() == 0:
        return None
    max_distance = config.CACHE_MAX_DISTANCE if max_distance is None else max_distance
    max_age = timedelta(days=config.CACHE_MAX_AGE_DAYS if max_age_days is None else max_age_days)
    now = _utc(now or datetime.now(timezone.utc))
    numbers = question_numbers(question)
    result = collection.query(query_texts=[normalise_question(question)], n_results=min(3, collection.count()),
                              include=["documents", "metadatas", "distances"])
    for stored, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        if distance > max_distance:
            break
        if question_numbers(stored) != numbers:
            continue
        run = db.get_run(int(meta["run_id"]))
        if _is_reusable(run) and now - _utc(datetime.fromisoformat(run["created_at"])) <= max_age:
            return {**run, "cached_from": run["id"], "cache_distance": distance}
    return None


def procedural_context() -> tuple[int, str]:
    """(prompt version id, lessons as "- ..." lines) for the planner and summary prompts.

    Before reflection has created a prompt version, the newest saved lessons are used (version 0).
    """
    version, lessons = db.get_current_prompt_version()
    if not version:
        lessons = db.get_lessons()[-config.REFLECTION_LESSONS_IN_PROMPT:]
    return version, "\n".join(f"- {lesson}" for lesson in lessons[:config.REFLECTION_LESSONS_IN_PROMPT])
