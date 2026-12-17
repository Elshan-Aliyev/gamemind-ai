"""Offline tests for short-term, episodic and procedural memory."""
import datetime as dt

import pytest

import db
import memory


@pytest.fixture
def episodes(tmp_path, fake_embedding):
    return memory.episodes_collection(str(tmp_path / "episodes"), embedding_function=fake_embedding)


def save(question, status="approved", kind="research"):
    return db.save_run(question, "Supergiant Games developed Hades [S1].",
                       [{"name": "Hades", "url": "https://rawg.io/games/hades", "text": "..."}],
                       {"accuracy": 5, "relevance": 5, "completeness": 5}, status, kind=kind)


def test_history_keeps_last_turns_and_truncates_answers():
    history = [{"question": f"question {i}?", "answer": "word " * 200} for i in range(5)]
    text = memory.format_history(history)
    assert "question 1?" not in text and "question 2?" in text and "question 4?" in text
    answers = [line for line in text.splitlines() if line.startswith("GameMind: ")]
    assert len(answers) == 3 and all(len(line) <= len("GameMind: ") + 303 for line in answers)
    assert memory.format_history(None) == "" and memory.format_history([]) == ""


def test_history_drops_citation_markers():
    text = memory.format_history([{"question": "Who made Hades?", "answer": "Supergiant Games [S1, S2]."}])
    assert text == "User: Who made Hades?\nGameMind: Supergiant Games."


def test_recall_hits_identical_question(tmp_db, episodes):
    run_id = save("Who developed Hades?")
    memory.remember(run_id, "Who developed Hades?", episodes)
    hit = memory.recall("Who developed Hades?", episodes)
    assert hit["cached_from"] == run_id and hit["answer"].startswith("Supergiant")


def test_recall_misses_unrelated_question(tmp_db, episodes):
    memory.remember(save("Who developed Hades?"), "Who developed Hades?", episodes)
    assert memory.recall("Best farming simulation games on Switch", episodes) is None


def test_recall_misses_runs_older_than_cache_age(tmp_db, episodes):
    memory.remember(save("Who developed Hades?"), "Who developed Hades?", episodes)
    later = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=15)
    assert memory.recall("Who developed Hades?", episodes, now=later) is None
    assert memory.recall("Who developed Hades?", episodes, now=later.replace(tzinfo=None)) is None


def test_only_approved_research_runs_are_remembered(tmp_db, episodes):
    for status, kind in [("unconfirmed", "research"), ("approved", "cached")]:
        memory.remember(save("Who developed Hades?", status, kind), "Who developed Hades?", episodes)
    assert episodes.count() == 0
    assert memory.recall("Who developed Hades?", episodes) is None


def test_recall_skips_episode_whose_run_is_gone(tmp_db, episodes):
    episodes.upsert(ids=["999"], documents=["Who developed Hades?"], metadatas=[{"run_id": 999}])
    assert memory.recall("Who developed Hades?", episodes) is None


def test_procedural_context_uses_latest_prompt_version(tmp_db):
    assert memory.procedural_context() == (0, "")
    db.save_lesson("Old lesson.")
    assert memory.procedural_context() == (0, "- Old lesson.")
    db.create_prompt_version(["Cite every fact."], note="first")
    latest = db.create_prompt_version(["Cite every fact.", "Quote release dates from sources."], note="second")
    assert memory.procedural_context() == (latest, "- Cite every fact.\n- Quote release dates from sources.")


def test_cache_stores_questions_without_case_or_punctuation(tmp_db, episodes):
    run_id = save("Who developed Hades?")
    memory.remember(run_id, "Who developed Hades?", episodes)
    assert episodes.get()["documents"] == ["who developed hades"]
    assert memory.recall("WHO developed Hades!!", episodes, max_distance=0.0001)["cached_from"] == run_id


@pytest.mark.parametrize("stored, asked", [
    ("When was FIFA 22 released?", "When was FIFA 23 released?"),
    ("Who developed Hades?", "Who developed Hades II?"),
    ("What is the Metacritic score of NBA 2K20?", "What is the Metacritic score of NBA 2K21?"),
    ("When was Grand Theft Auto IV released?", "When was Grand Theft Auto V released?"),
])
def test_cache_never_reuses_an_answer_for_another_number_or_sequel(tmp_db, episodes, stored, asked):
    memory.remember(save(stored), stored, episodes)
    assert memory.recall(asked, episodes, max_distance=10.0) is None
    assert memory.recall(stored, episodes, max_distance=10.0) is not None
