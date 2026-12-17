"""Load RAWG games into the ChromaDB knowledge base (offline step, safe to re-run).

Usage:
    python ingest.py               # ~1000 games (needs RAWG_API_KEY in .env)
    python ingest.py --count 300
    python ingest.py --full        # re-fetch and re-embed every listed game

The game list merges two RAWG orderings: best Metacritic score (60-100) and
most added by players, so popular games without a Metacritic score are
covered too. Re-runs only fetch and re-embed games that are new or whose
RAWG `updated` value changed.

Each game becomes one text ("Name. Released: ... Genres: ... Description: ...").
The embedding model only reads ~256 tokens, so long texts are split into
overlapping chunks that are embedded separately; tools.py merges the chunks
back into one result per game (measured gain: Hit@5 on end-of-description
queries 0.41 -> 0.87).
"""
import argparse
import os
import time
from pathlib import Path

import chromadb
import requests
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

RAWG_URL = "https://api.rawg.io/api/games"
ORDERINGS = ("-metacritic", "-added")
PAGE_SIZE = 40  # RAWG maximum
COLLECTION_NAME = "game_chunks"
LEGACY_COLLECTION = "games"  # old one-document-per-game collection, removed on ingest
CHUNK_SIZE, CHUNK_OVERLAP = 700, 100
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
DEFAULT_CHROMA_PATH = str(Path(__file__).resolve().parent / "chroma_db")


def chroma_path() -> str:
    return os.environ.get("GAMEMIND_CHROMA_PATH") or DEFAULT_CHROMA_PATH


def get_collection(path: str | None = None, embedding_function=None):
    """Open (or create) the games collection. Shared with tools.py."""
    client = chromadb.PersistentClient(path=path or chroma_path())
    kwargs = {"embedding_function": embedding_function} if embedding_function else {}
    return client.get_or_create_collection(COLLECTION_NAME, **kwargs)


def _names(items, key="name") -> str:
    return ", ".join(i[key] for i in (items or []) if i.get(key))


def _year(released) -> int:
    try:
        return int(str(released)[:4])
    except (TypeError, ValueError):
        return -1


def game_to_document(game: dict) -> dict:
    """Turn a RAWG game record into {"id", "text", "metadata", "facets"}.

    `facets` (updated, released_year, genres, platforms) are stored on every
    chunk so results can be filtered and re-ingestion can skip unchanged games.
    """
    name = game["name"]
    platforms = _names([p.get("platform", p) for p in game.get("platforms") or []])  # RAWG nests under "platform"
    parts = [f"{name}."]
    if game.get("released"):
        parts.append(f"Released: {game['released']}.")
    if game.get("genres"):
        parts.append(f"Genres: {_names(game['genres'])}.")
    if platforms:
        parts.append(f"Platforms: {platforms}.")
    if game.get("developers"):
        parts.append(f"Developers: {_names(game['developers'])}.")
    if game.get("publishers"):
        parts.append(f"Publishers: {_names(game['publishers'])}.")
    if game.get("metacritic"):
        parts.append(f"Metacritic: {game['metacritic']}.")
    if game.get("rating"):
        parts.append(f"RAWG rating: {game['rating']}/5.")
    if game.get("description_raw"):
        parts.append(f"Description: {game['description_raw'].strip()}")
    return {
        "id": str(game["id"]),
        "text": " ".join(parts),
        "metadata": {"name": name, "url": f"https://rawg.io/games/{game['slug']}"},
        "facets": {"updated": game.get("updated") or "", "released_year": _year(game.get("released")),
                   "genres": _names(game.get("genres")), "platforms": platforms},
    }


def chunk_document(doc: dict) -> list[dict]:
    """Split one game document into chunks: [{"id", "text", "metadata"}].

    Every chunk keeps the full game text in its metadata (so search can return
    the whole game) and later chunks are prefixed with the game name.
    """
    name = doc["metadata"]["name"]
    meta = {**doc["metadata"], **doc.get("facets", {}), "game_id": doc["id"], "full_text": doc["text"]}
    return [{"id": f"{doc['id']}-{i}", "text": piece if i == 0 else f"{name}: {piece}", "metadata": meta}
            for i, piece in enumerate(splitter.split_text(doc["text"]))]


def fetch_game_list(api_key: str, count: int = 1000, orderings=ORDERINGS) -> list[dict]:
    """List up to `count` games, taking pages from each ordering in turn (no duplicates)."""
    seen, games, done, page = set(), [], set(), 1
    while len(games) < count and len(done) < len(orderings):
        for ordering in orderings:
            if ordering in done:
                continue
            params = {"key": api_key, "page": page, "page_size": PAGE_SIZE, "ordering": ordering}
            if ordering == "-metacritic":
                params["metacritic"] = "60,100"
            resp = requests.get(RAWG_URL, params=params, timeout=30)
            if resp.status_code == 404:  # RAWG: "Invalid page." after the last page
                done.add(ordering)
                continue
            resp.raise_for_status()
            results = resp.json().get("results") or []
            if not results:
                done.add(ordering)
            for game in results:
                if game["id"] not in seen:
                    seen.add(game["id"])
                    games.append(game)
        page += 1
    return games[:count]


def fetch_details(api_key: str, listed: list[dict], pause: float = 0.2) -> list[dict]:
    """Full RAWG records (with descriptions) for listed games. A game that fails is skipped."""
    games = []
    for item in listed:
        try:
            resp = requests.get(f"{RAWG_URL}/{item['id']}", params={"key": api_key}, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as error:
            print(f"[ingest] skipped game {item['id']}: {type(error).__name__}")
            continue
        game = resp.json()
        if item.get("updated"):
            game["updated"] = item["updated"]  # keep the list's value so the next run compares like with like
        games.append(game)
        time.sleep(pause)
    return games


def fetch_games(api_key: str, count: int = 200, pause: float = 0.2) -> list[dict]:
    """v1 helper: the top `count` games by Metacritic, with full details."""
    return fetch_details(api_key, fetch_game_list(api_key, count, orderings=("-metacritic",)), pause)


def stored_versions(collection, ids=None) -> dict[str, str]:
    """{game_id: updated} for games already stored (all games when ids is None)."""
    where = {"game_id": {"$in": list(ids)}} if ids else None
    data = collection.get(where=where, include=["metadatas"])
    return {m["game_id"]: m.get("updated", "") for m in data["metadatas"]}


def plan_updates(listed: list[dict], stored: dict[str, str]) -> list[dict]:
    """Listed games that are new, changed, or have no `updated` value to compare."""
    return [g for g in listed if not g.get("updated") or stored.get(str(g["id"])) != g["updated"]]


def _mark_changed(collection) -> None:
    """Bump the collection's kb_version so cached keyword (BM25) indexes are rebuilt."""
    kept = {k: v for k, v in (collection.metadata or {}).items() if not k.startswith("hnsw:")}
    collection.modify(metadata={**kept, "kb_version": str(time.time_ns())})


def ingest(games: list[dict], collection=None, *, skip_unchanged: bool = True) -> int:
    """Upsert games as chunks into ChromaDB. Returns how many games were (re)stored.

    With skip_unchanged, a game whose stored `updated` equals the new one is
    left alone; games without an `updated` value are always re-stored.
    """
    collection = collection if collection is not None else get_collection()
    docs = [game_to_document(g) for g in games]
    if skip_unchanged and docs:
        stored = stored_versions(collection, [d["id"] for d in docs])
        docs = [d for d in docs if not d["facets"]["updated"] or stored.get(d["id"]) != d["facets"]["updated"]]
    if docs:
        # drop old chunks first, in case a game now has fewer chunks than before
        collection.delete(where={"game_id": {"$in": [d["id"] for d in docs]}})
        chunks = [c for d in docs for c in chunk_document(d)]
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )
        _mark_changed(collection)
    return len(docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--full", action="store_true", help="re-fetch and re-embed every listed game")
    args = parser.parse_args()
    api_key = os.environ.get("RAWG_API_KEY")
    if not api_key:
        raise SystemExit("RAWG_API_KEY is missing. Add it to your .env file.")
    client = chromadb.PersistentClient(path=chroma_path())
    if LEGACY_COLLECTION in [c.name if hasattr(c, "name") else c for c in client.list_collections()]:
        client.delete_collection(LEGACY_COLLECTION)
    collection = get_collection()
    print(f"Listing {args.count} games from RAWG...")
    listed = fetch_game_list(api_key, args.count)
    todo = listed if args.full else plan_updates(listed, stored_versions(collection))
    print(f"{len(listed)} listed, {len(todo)} new or changed")
    stored, batch = 0, 50  # store in batches so an interrupted run keeps its progress
    for start in range(0, len(todo), batch):
        stored += ingest(fetch_details(api_key, todo[start:start + batch]), collection,
                         skip_unchanged=not args.full)
        print(f"  {min(start + batch, len(todo))}/{len(todo)} fetched")
    print(f"Stored {stored} games in {chroma_path()} ({collection.count()} chunks)")


if __name__ == "__main__":
    main()
