"""Offline tests for hybrid retrieval (vector + BM25 with RRF) and the confidence gate."""
import pytest

import config
import ingest
import tools

GAMES = [
    {"id": 1, "slug": "hades", "name": "Hades", "released": "2020-09-17", "updated": "2026-01-01T00:00:00",
     "genres": [{"name": "Action"}], "developers": [{"name": "Supergiant Games"}],
     "description_raw": "Roguelike dungeon crawler about escaping the underworld."},
    {"id": 2, "slug": "elden-ring", "name": "Elden Ring", "released": "2022-02-25",
     "updated": "2026-01-01T00:00:00", "genres": [{"name": "Action"}, {"name": "RPG"}],
     "platforms": [{"platform": {"name": "PC"}}], "developers": [{"name": "FromSoftware"}],
     "description_raw": "Open world fantasy action RPG."},
    {"id": 3, "slug": "stardew-valley", "name": "Stardew Valley", "released": "2016-02-26",
     "updated": "2026-01-01T00:00:00", "genres": [{"name": "Simulation"}],
     "developers": [{"name": "ConcernedApe"}], "description_raw": "Farming simulation game."},
    {"id": 4, "slug": "long-game", "name": "Long Game", "released": "2010-01-01",
     "updated": "2026-01-01T00:00:00", "developers": [{"name": "Big Studio"}],
     "description_raw": " ".join(["Filler sentence about nothing in particular."] * 40)
     + " Finally the hero must defeat the zeppelin pirates."},
]


@pytest.fixture
def collection(tmp_path, fake_embedding):
    tools.reset_bm25_cache()
    col = ingest.get_collection(str(tmp_path), embedding_function=fake_embedding)
    ingest.ingest(GAMES, col)
    return col


def test_rrf_fuse_orders_by_combined_rank():
    fused = tools.rrf_fuse([["a", "b", "c"], ["c", "a"]], k=60)
    assert [key for key, _ in fused] == ["a", "c", "b"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_rare_keyword_finds_the_right_game(collection):
    results = tools.hybrid_search("zeppelin pirates", collection=collection)
    assert results[0]["name"] == "Long Game"
    assert "zeppelin pirates" in results[0]["text"]


def test_results_are_unique_per_game_and_limited(collection):
    results = tools.hybrid_search("action game", collection=collection, k=2)
    names = [r["name"] for r in results]
    assert len(names) == len(set(names)) <= 2
    assert set(results[0]) >= {"name", "url", "text", "game_id", "vector_distance", "rrf_score"}


def test_empty_query_and_empty_collection(tmp_path, fake_embedding):
    tools.reset_bm25_cache()
    empty = ingest.get_collection(str(tmp_path / "empty"), embedding_function=fake_embedding)
    assert tools.hybrid_search("hades", collection=empty) == []
    assert tools.hybrid_search("  ", collection=empty) == []


def test_kb_confidence(monkeypatch):
    monkeypatch.setattr(config, "KB_LOW_CONFIDENCE_DISTANCE", 0.5)
    assert tools.kb_confidence([]) == "low"
    assert tools.kb_confidence([{"vector_distance": 0.2}]) == "high"
    assert tools.kb_confidence([{"vector_distance": 0.9}, {"vector_distance": None}]) == "low"
    assert tools.kb_confidence([{"vector_distance": None}]) == "low"


def test_keyword_index_sees_reingested_text(collection):
    assert tools.keyword_search("airship", collection) == []
    ingest.ingest([{**GAMES[2], "description_raw": "Farming game with an airship.",
                    "updated": "2026-02-01T00:00:00"}], collection)
    assert tools.keyword_search("airship", collection) == ["3"]


def test_keyword_only_hits_are_returned_with_their_text(collection, monkeypatch):
    monkeypatch.setattr(tools, "_vector_search", lambda query, collection, n: ([], {}))
    results = tools.hybrid_search("zeppelin pirates", collection=collection)
    assert [r["name"] for r in results] == ["Long Game"]
    assert results[0]["vector_distance"] is None and "zeppelin pirates" in results[0]["text"]
