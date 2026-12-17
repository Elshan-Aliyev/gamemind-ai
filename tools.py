"""Retrieval tools: knowledge-base search (vector, keyword and hybrid) and web search.

- search_games:  v1 semantic search, kept for the retrieval evaluation baseline.
- hybrid_search: vector search + BM25 keyword search, fused with Reciprocal Rank
                 Fusion, so exact names and rare words are found even when the
                 embedding misses them.
- kb_confidence: "high" when the best vector match is close enough to trust the
                 knowledge base alone, otherwise "low" (the research agent may
                 then use the web).
- search_web:    Tavily web search for news and games outside the knowledge base.
"""
import os
import re

import requests
from rank_bm25 import BM25Okapi

import config
from ingest import get_collection

TOP_K = config.TOP_K
CHUNKS_PER_GAME = 4  # fetch extra chunks, because several can belong to one game
TAVILY_URL = "https://api.tavily.com/search"
WEB_TEXT_LIMIT = 1500  # characters kept per web result
_TOKEN = re.compile(r"[a-z0-9]+")
_bm25_cache: dict = {}


def search_games(query: str, collection=None, k: int = TOP_K) -> list[dict]:
    """Return the top matching games as [{"name", "url", "text"}, ...].

    Searches chunks, then keeps the best chunk per game so each game appears
    once, with its full text. Returns [] if the query is empty or the database
    has not been built yet (run `python ingest.py` first).
    """
    if not isinstance(query, str) or not query.strip():
        return []
    collection = collection if collection is not None else get_collection()
    if collection.count() == 0:
        print("[tools] ChromaDB is empty. Run: python ingest.py")
        return []
    result = collection.query(query_texts=[query.strip()],
                              n_results=min(k * CHUNKS_PER_GAME, collection.count()))
    seen, games = set(), []
    for meta in result["metadatas"][0]:  # best chunk first
        if meta["game_id"] in seen:
            continue
        seen.add(meta["game_id"])
        games.append({"name": meta["name"], "url": meta["url"], "text": meta["full_text"]})
        if len(games) == k:
            break
    return games


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def reset_bm25_cache() -> None:
    _bm25_cache.clear()


def _bm25_index(collection):
    """(BM25 index over all chunks, game id per chunk), rebuilt when the collection changes."""
    key = (str(collection.id), collection.count(), (collection.metadata or {}).get("kb_version"))
    if key not in _bm25_cache:
        data = collection.get(include=["documents", "metadatas"])
        index = (BM25Okapi([_tokens(doc) for doc in data["documents"]]),
                 [meta["game_id"] for meta in data["metadatas"]])
        _bm25_cache.clear()  # one index is enough
        _bm25_cache[key] = index
    return _bm25_cache[key]


def keyword_search(query: str, collection=None, n: int = TOP_K * CHUNKS_PER_GAME) -> list[str]:
    """Game ids ranked by BM25 over chunk texts, best first; [] when no word matches."""
    collection = collection if collection is not None else get_collection()
    terms = _tokens(query or "")
    if not terms or collection.count() == 0:
        return []
    bm25, game_ids = _bm25_index(collection)
    scores = bm25.get_scores(terms)
    ranked = []
    for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True):
        if scores[i] <= 0 or len(ranked) == n:
            break
        if game_ids[i] not in ranked:
            ranked.append(game_ids[i])
    return ranked


def _vector_search(query: str, collection, n: int):
    """(game ids best first, {game_id: (chunk metadata, best distance)})."""
    result = collection.query(query_texts=[query], n_results=min(n, collection.count()),
                              include=["metadatas", "distances"])
    order, hits = [], {}
    for meta, distance in zip(result["metadatas"][0], result["distances"][0]):
        if meta["game_id"] not in hits:
            hits[meta["game_id"]] = (meta, distance)
            order.append(meta["game_id"])
    return order, hits


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the rankings, best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def hybrid_search(query: str, collection=None, k: int = TOP_K) -> list[dict]:
    """Top k games by vector + BM25 search fused with RRF.

    Items: {"name", "url", "text", "game_id", "vector_distance", "rrf_score"};
    vector_distance is None for a game found only by keywords.
    """
    if not isinstance(query, str) or not query.strip():
        return []
    collection = collection if collection is not None else get_collection()
    if collection.count() == 0:
        print("[tools] ChromaDB is empty. Run: python ingest.py")
        return []
    query, n = query.strip(), k * CHUNKS_PER_GAME
    vector_order, vector_hits = _vector_search(query, collection, n)
    fused = rrf_fuse([vector_order, keyword_search(query, collection, n)], k=config.RRF_K)[:k]
    meta = {game_id: hit[0] for game_id, hit in vector_hits.items()}
    missing = [game_id for game_id, _ in fused if game_id not in meta]
    if missing:
        for chunk_meta in collection.get(where={"game_id": {"$in": missing}}, include=["metadatas"])["metadatas"]:
            meta.setdefault(chunk_meta["game_id"], chunk_meta)
    return [{"name": meta[game_id]["name"], "url": meta[game_id]["url"], "text": meta[game_id]["full_text"],
             "game_id": game_id, "vector_distance": vector_hits.get(game_id, (None, None))[1],
             "rrf_score": score}
            for game_id, score in fused]


def kb_confidence(results: list[dict]) -> str:
    """"high" if the closest vector match is within KB_LOW_CONFIDENCE_DISTANCE, else "low"."""
    distances = [r["vector_distance"] for r in results if r.get("vector_distance") is not None]
    return "high" if distances and min(distances) <= config.KB_LOW_CONFIDENCE_DISTANCE else "low"


def search_web(query: str, max_results: int = 3, *, raise_errors: bool = False) -> list[dict]:
    """Tavily web search: [{"name", "url", "text", "origin": "web"}]; [] without a key.

    On a network or response error: [] by default, or the exception itself with raise_errors=True
    (the Research agent uses that to record the failure in the trace)."""
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key or not isinstance(query, str) or not query.strip():
        return []
    try:
        resp = requests.post(TAVILY_URL, headers={"Authorization": f"Bearer {key}"},
                             json={"query": query.strip(), "max_results": max_results, "search_depth": "basic"},
                             timeout=20)
        resp.raise_for_status()
        rows = resp.json().get("results") or []
        return [{"name": row.get("title") or row["url"], "url": row["url"],
                 "text": row["content"].strip()[:WEB_TEXT_LIMIT], "origin": "web"}
                for row in rows if row.get("url") and (row.get("content") or "").strip()]
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as error:
        if raise_errors:
            raise
        print(f"[tools] web search failed: {type(error).__name__}")
        return []
