"""Offline tests for incremental ingestion and the merged RAWG game list."""
import types

import pytest
import requests

import ingest

GAME = {"id": 7, "slug": "celeste", "name": "Celeste", "released": "2018-01-25",
        "updated": "2026-01-01T00:00:00", "genres": [{"name": "Platformer"}],
        "platforms": [{"platform": {"name": "PC"}}, {"platform": {"name": "Switch"}}],
        "developers": [{"name": "Maddy Makes Games"}], "description_raw": "Climb the mountain."}


def response(payload, status=200):
    def raise_for_status():
        if status >= 400:
            raise requests.HTTPError(f"{status}")
    return types.SimpleNamespace(status_code=status, json=lambda: payload, raise_for_status=raise_for_status)


def test_chunk_metadata_has_year_genres_platforms_updated():
    meta = ingest.chunk_document(ingest.game_to_document(GAME))[0]["metadata"]
    assert meta["released_year"] == 2018 and meta["updated"] == "2026-01-01T00:00:00"
    assert meta["genres"] == "Platformer" and meta["platforms"] == "PC, Switch"
    bare = ingest.chunk_document(ingest.game_to_document({"id": 1, "slug": "x", "name": "X"}))[0]
    assert bare["metadata"]["released_year"] == -1 and bare["metadata"]["updated"] == ""


def test_unchanged_games_are_skipped(tmp_path, fake_embedding):
    col = ingest.get_collection(str(tmp_path), embedding_function=fake_embedding)
    assert ingest.ingest([GAME], col) == 1
    assert ingest.ingest([GAME], col) == 0
    assert ingest.ingest([{**GAME, "updated": "2026-02-01T00:00:00"}], col) == 1
    assert ingest.ingest([GAME], col, skip_unchanged=False) == 1


def test_plan_updates_keeps_new_and_changed():
    listed = [{"id": 1, "updated": "a"}, {"id": 2, "updated": "b"}, {"id": 3, "updated": "c"}, {"id": 4}]
    stored = {"1": "a", "2": "old", "4": "x"}
    assert [g["id"] for g in ingest.plan_updates(listed, stored)] == [2, 3, 4]


def test_fetch_game_list_merges_orderings_without_duplicates(monkeypatch):
    pages = {"-metacritic": [[{"id": 1}, {"id": 2}], [{"id": 3}]],
             "-added": [[{"id": 2}, {"id": 9}], [{"id": 8}]]}

    def fake_get(url, params, timeout):
        rows = pages[params["ordering"]]
        page = params["page"] - 1
        return response({"results": rows[page] if page < len(rows) else []})

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    assert [g["id"] for g in ingest.fetch_game_list("key", count=5)] == [1, 2, 9, 3, 8]


def test_fetch_game_list_stops_at_rawg_last_page(monkeypatch):
    def fake_get(url, params, timeout):
        if params["page"] > 1:  # RAWG answers 404 "Invalid page." past the end
            return response({"detail": "Invalid page."}, status=404)
        return response({"results": [{"id": 10 + len(params["ordering"])}]})

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    assert len(ingest.fetch_game_list("key", count=100)) == 2


def test_fetch_details_skips_failures_and_keeps_list_updated(monkeypatch):
    def fake_get(url, params, timeout):
        if url.endswith("/2"):
            raise requests.ConnectionError("down")
        return response({"id": 1, "name": "A", "updated": "detail-value"})

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    games = ingest.fetch_details("key", [{"id": 1, "updated": "list-value"}, {"id": 2}], pause=0)
    assert games == [{"id": 1, "name": "A", "updated": "list-value"}]
