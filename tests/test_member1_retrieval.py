"""Offline tests for ingest.py and tools.py (no RAWG key, no model download)."""
import hashlib

import pytest

import ingest
import tools

GAMES = [
    {"id": 1, "slug": "hades", "name": "Hades", "released": "2020-09-17",
     "genres": [{"name": "Action"}, {"name": "RPG"}],
     "platforms": [{"platform": {"name": "PC"}}, {"platform": {"name": "Switch"}}],
     "developers": [{"name": "Supergiant Games"}], "metacritic": 93,
     "description_raw": "Roguelike dungeon crawler about escaping the underworld."},
    {"id": 2, "slug": "elden-ring", "name": "Elden Ring", "released": "2022-02-25",
     "genres": [{"name": "Action"}], "developers": [{"name": "FromSoftware"}],
     "metacritic": 94, "description_raw": "Open world fantasy action RPG."},
    {"id": 3, "slug": "stardew-valley", "name": "Stardew Valley", "released": "2016-02-26",
     "genres": [{"name": "Simulation"}], "developers": [{"name": "ConcernedApe"}],
     "metacritic": 89, "description_raw": "Farming simulation game."},
]


class FakeEmbedding:
    """Deterministic bag-of-words hash embedding so tests need no network."""
    def __call__(self, input):
        out = []
        for text in input:
            vec = [0.0] * 64
            for word in text.lower().replace(".", " ").split():
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0  # unit length, like real models
            out.append([v / norm for v in vec])
        return out

    @staticmethod
    def name():
        return "fake-hash"

    def embed_query(self, input):
        return self(input)

    def get_config(self):
        return {}


@pytest.fixture
def collection(tmp_path):
    return ingest.get_collection(str(tmp_path), embedding_function=FakeEmbedding())


def test_game_to_document_format():
    doc = ingest.game_to_document(GAMES[0])
    assert doc["id"] == "1"
    assert doc["metadata"] == {"name": "Hades", "url": "https://rawg.io/games/hades"}
    for fact in ["Released: 2020-09-17", "Genres: Action, RPG", "Platforms: PC, Switch",
                 "Developers: Supergiant Games", "Metacritic: 93"]:
        assert fact in doc["text"]


def test_game_to_document_handles_missing_fields():
    doc = ingest.game_to_document({"id": 9, "slug": "x", "name": "X"})
    assert doc["text"] == "X."


def test_ingest_is_idempotent(collection):
    assert ingest.ingest(GAMES, collection) == 3
    count = collection.count()
    ingest.ingest(GAMES, collection)
    assert collection.count() == count


def test_search_returns_contract_shape(collection):
    ingest.ingest(GAMES, collection)
    results = tools.search_games("farming simulation", collection=collection)
    assert results and set(results[0]) == {"name", "url", "text"}
    assert results[0]["name"] == "Stardew Valley"
    assert results[0]["url"].startswith("https://rawg.io/games/")


def test_search_limits_to_k(collection):
    ingest.ingest(GAMES, collection)
    assert len(tools.search_games("game", collection=collection, k=2)) == 2


def test_search_empty_database_and_query(collection):
    assert tools.search_games("hades", collection=collection) == []
    ingest.ingest(GAMES, collection)
    assert tools.search_games("   ", collection=collection) == []


LONG_GAME = {"id": 4, "slug": "long-game", "name": "Long Game", "released": "2010-01-01",
             "developers": [{"name": "Big Studio"}],
             "description_raw": " ".join(["Filler sentence about nothing in particular."] * 40)
             + " Finally the hero must defeat the zeppelin pirates."}


def test_long_game_is_split_into_chunks():
    doc = ingest.game_to_document(LONG_GAME)
    chunks = ingest.chunk_document(doc)
    assert len(chunks) > 1
    assert chunks[0]["id"] == "4-0" and chunks[1]["text"].startswith("Long Game: ")
    assert all(c["metadata"]["full_text"] == doc["text"] for c in chunks)


def test_end_of_long_description_is_searchable_and_game_appears_once(collection):
    ingest.ingest(GAMES + [LONG_GAME], collection)
    results = tools.search_games("zeppelin pirates", collection=collection)
    names = [r["name"] for r in results]
    assert names[0] == "Long Game"
    assert len(names) == len(set(names))  # chunks merged: one result per game
    assert "zeppelin pirates" in results[0]["text"]  # full text returned


def test_reingest_removes_stale_chunks(collection):
    ingest.ingest([LONG_GAME], collection)
    before = collection.count()
    short = {**LONG_GAME, "description_raw": "Short now."}
    ingest.ingest([short], collection)
    assert collection.count() < before
