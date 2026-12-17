"""Measure retrieval quality of search_games on the ingested ChromaDB data.

Ground truth is built from the data itself (no hand-labelled guesses):
  - "name" queries:        "Who developed <name>?"            -> expect <name>
  - "description" queries: first sentence of the RAWG description, game name
                           removed                            -> expect that game
Metrics: Hit@1, Hit@5, MRR (mean reciprocal rank), per query type and overall.

Usage:
    python eval_retrieval.py [--n 100] [--seed 7]   # v1 search_games only
    python eval_retrieval.py --compare              # vector-only vs hybrid (vector + BM25, RRF)
    python eval_retrieval.py --calibrate            # thresholds for the confidence gate and the
                                                    # answer cache (needs RAWG_API_KEY)
Results of --compare and --calibrate are saved as JSON in docs/results/.
"""
import argparse
import json
import os
import random
import re
import statistics
from pathlib import Path

import requests
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from ingest import RAWG_URL, get_collection
from memory import question_numbers, normalise_question
from tools import hybrid_search, search_games


CACHE_SAME = [  # (asked before, asked now): the same question, the cached answer may be reused
    ("Who developed Hades?", "Who developed Hades"),
    ("Who developed Hades?", "who developed hades?"),
    ("Who developed Hades?", "Who is the developer of Hades?"),
    ("When was Elden Ring released?", "When did Elden Ring come out?"),
    ("What platforms is Stardew Valley on?", "Which platforms is Stardew Valley available on?"),
    ("Compare Hades and Dead Cells", "Compare Hades with Dead Cells"),
    ("What is the Metacritic score of The Witcher 3: Wild Hunt?",
     "What Metacritic score did The Witcher 3: Wild Hunt get?"),
    ("Recommend games like Hollow Knight", "Recommend some games like Hollow Knight"),
]
CACHE_DIFFERENT = [  # different questions: reusing the answer would be wrong
    ("Who developed Hades?", "Who developed Hades II?"),
    ("Who developed Hades?", "Who published Hades?"),
    ("Who developed Hades?", "When was Hades released?"),
    ("When was Elden Ring released?", "When was Elden Ring Nightreign released?"),
    ("When was Dark Souls released?", "When was Dark Souls III released?"),
    ("What platforms is Stardew Valley on?", "What genre is Stardew Valley?"),
    ("Compare Hades and Dead Cells", "Compare Hades and Hollow Knight"),
    ("What is the Metacritic score of The Witcher 3: Wild Hunt?",
     "What is the Metacritic score of The Witcher 2?"),
    ("Recommend games like Hollow Knight", "Recommend games like Celeste"),
    ("Who developed Portal?", "Who developed Portal 2?"),
    ("When was Elden Ring released?", "When was Elden Ring announced?"),
    ("Is Hades multiplayer?", "Is Hades single-player?"),
    ("What platforms is Stardew Valley on?", "What platforms is Stardew Valley not on?"),
    ("Recommend games like Hollow Knight on Switch", "Recommend games like Hollow Knight on PC"),
    ("What is the Metacritic score of NBA 2K20?", "What is the Metacritic score of NBA 2K21?"),
]


def build_cases(collection, n, seed):
    data = collection.get(include=["metadatas"])
    unique = {m["game_id"]: m for m in data["metadatas"]}  # one entry per game
    rng = random.Random(seed)
    games = [(m, m["full_text"]) for _, m in sorted(unique.items())]
    rng.shuffle(games)
    cases = []
    for meta, text in games[:n]:
        name = meta["name"]
        cases.append({"type": "name", "query": f"Who developed {name}?", "expect": name})
        m = re.search(r"Description: (.+)", text)
        if m:
            sentence = re.split(r"(?<=[.!?])\s", m.group(1).strip())[0]
            sentence = re.sub(re.escape(name), "this game", sentence, flags=re.I)
            if len(sentence.split()) >= 8:
                cases.append({"type": "description", "query": sentence, "expect": name})
        tail = tail_sentence(text, name)
        if tail:
            cases.append({"type": "tail", "query": tail, "expect": name})
    return cases


def tail_sentence(text, name, skip_chars=1100):
    """A sentence from the END of long descriptions (beyond what the embedding
    model reads: ~256 tokens, roughly the first 1,000 characters)."""
    if len(text) < skip_chars + 200:
        return None
    for sentence in re.split(r"(?<=[.!?])\s", text[skip_chars:])[1:]:
        sentence = re.sub(re.escape(name), "this game", sentence.strip(), flags=re.I)
        if len(sentence.split()) >= 10:
            return sentence
    return None


def evaluate(cases, collection, k=5, search=search_games):
    rows = []
    for c in cases:
        names = [g["name"] for g in search(c["query"], collection=collection, k=k)]
        rank = names.index(c["expect"]) + 1 if c["expect"] in names else None
        rows.append({**c, "rank": rank})
    return rows


def summarize(rows):
    out = {}
    for label, subset in [("name", [r for r in rows if r["type"] == "name"]),
                          ("description", [r for r in rows if r["type"] == "description"]),
                          ("tail", [r for r in rows if r["type"] == "tail"]),
                          ("overall", rows)]:
        if not subset:
            continue
        n = len(subset)
        out[label] = {
            "queries": n,
            "hit@1": round(sum(r["rank"] == 1 for r in subset) / n, 3),
            "hit@5": round(sum(r["rank"] is not None for r in subset) / n, 3),
            "mrr": round(sum(1 / r["rank"] for r in subset if r["rank"]) / n, 3),
        }
    return out


def best_distance(query, collection):
    """Closest vector distance among the hybrid results (what the confidence gate looks at)."""
    distances = [r["vector_distance"] for r in hybrid_search(query, collection=collection)
                 if r["vector_distance"] is not None]
    return min(distances) if distances else None


def outside_kb_names(api_key, kb_ids, pages=(50, 51, 52)):
    """Real RAWG games ranked far below the ingested ones (not in the knowledge base)."""
    names = []
    for page in pages:
        resp = requests.get(RAWG_URL, params={"key": api_key, "page": page, "page_size": 40,
                                              "ordering": "-metacritic", "metacritic": "60,100"}, timeout=30)
        resp.raise_for_status()
        names += [g["name"] for g in resp.json().get("results", []) if str(g["id"]) not in kb_ids]
    return names


def best_threshold(inside, outside):
    """Distance threshold with the best balanced accuracy (inside <= t is 'high', outside > t is 'low')."""
    best = None
    for t in sorted(set(inside + outside)):
        high = sum(d <= t for d in inside) / len(inside)
        low = sum(d > t for d in outside) / len(outside)
        if best is None or (high + low) / 2 > best[1]:
            best = (t, (high + low) / 2, high, low)
    return {"threshold": round(best[0], 3), "balanced_accuracy": round(best[1], 3),
            "inside_kb_marked_high": round(best[2], 3), "outside_kb_marked_low": round(best[3], 3)}


def spread(values):
    values = sorted(values)
    return {"n": len(values), "min": round(values[0], 3), "median": round(statistics.median(values), 3),
            "max": round(values[-1], 3)}


def calibrate(collection, seed, n=60):
    """Measure distances for the knowledge-base confidence gate and the answer cache."""
    data = collection.get(include=["metadatas"])
    kb = {m["game_id"]: m["name"] for m in data["metadatas"]}
    inside_names = random.Random(seed).sample(sorted(kb.values()), min(n, len(kb)))
    outside_names = outside_kb_names(os.environ["RAWG_API_KEY"], set(kb))[:n]
    templates = ["Who developed {}?", "{} release date"]
    inside = [d for name in inside_names for t in templates
              if (d := best_distance(t.format(name), collection)) is not None]
    outside = [d for name in outside_names for t in templates
               if (d := best_distance(t.format(name), collection)) is not None]

    return {"kb_confidence": {"inside_kb": spread(inside), "outside_kb": spread(outside),
                              "outside_examples": outside_names[:8], **best_threshold(inside, outside)},
            "answer_cache": calibrate_cache()}


def calibrate_cache():
    """Cache threshold: half the distance of the closest different-question pair that the number
    guard does not already separate, measured on the normalised text the cache stores."""
    embed = DefaultEmbeddingFunction()

    def pair_distance(a, b):
        va, vb = embed([normalise_question(a), normalise_question(b)])
        return float(sum((x - y) ** 2 for x, y in zip(va, vb)))

    same = [pair_distance(a, b) for a, b in CACHE_SAME]
    different = [pair_distance(a, b) for a, b in CACHE_DIFFERENT]
    guarded = [question_numbers(a) != question_numbers(b) for a, b in CACHE_DIFFERENT]
    open_pairs = [(d, pair) for d, pair, g in zip(different, CACHE_DIFFERENT, guarded) if not g]
    closest = min(open_pairs)
    limit = round(closest[0] / 2, 3)
    return {"same_question": spread(same), "different_question": spread(different),
            "different_pairs_stopped_by_number_guard": sum(guarded),
            "closest_different_pair_without_number_difference": list(closest[1]),
            "closest_distance": round(closest[0], 3), "threshold": limit,
            "same_pairs_reused": sum(d <= limit and question_numbers(a) == question_numbers(b)
                                     for d, (a, b) in zip(same, CACHE_SAME)), "same_pairs": len(same),
            "different_pairs_reused": sum(d <= limit and not g for d, g in zip(different, guarded)),
            "different_pairs": len(different),
            "pairs": [{"asked_before": a, "asked_now": b, "distance": round(d, 3), "same": s}
                      for (a, b), d, s in [*[(p, d, True) for p, d in zip(CACHE_SAME, same)],
                                           *[(p, d, False) for p, d in zip(CACHE_DIFFERENT, different)]]]}


def save(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--compare", action="store_true", help="vector-only search vs hybrid search")
    ap.add_argument("--calibrate", action="store_true", help="measure confidence-gate and cache thresholds")
    ap.add_argument("--out", default="docs/results", help="folder for the JSON results")
    args = ap.parse_args()
    col = get_collection()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.calibrate:
        save(out / "calibration.json", calibrate(col, args.seed))
    elif args.compare:
        cases = build_cases(col, args.n, args.seed)
        games = len({m["game_id"] for m in col.get(include=["metadatas"])["metadatas"]})
        save(out / "retrieval_compare.json", {
            "games": games, "chunks": col.count(), "sampled_games": args.n, "queries": len(cases),
            "vector_only": summarize(evaluate(cases, col, search=search_games)),
            "hybrid": summarize(evaluate(cases, col, search=hybrid_search))})
    else:
        rows = evaluate(build_cases(col, args.n, args.seed), col)
        print(json.dumps(summarize(rows), indent=2))
        misses = [r for r in rows if r["rank"] is None][:5]
        for r in misses:
            print("MISS:", r["type"], "|", r["query"][:90], "->", r["expect"])
