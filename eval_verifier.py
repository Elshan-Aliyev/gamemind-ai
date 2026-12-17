"""Does the verifier catch wrong answers?

Correct answers are built from the game database itself, then corrupted in five
ways: wrong release date, wrong developer, wrong Metacritic score, a citation to
a source that does not exist, and no citation at all. The deterministic
grounding check (no LLM, no tokens) should pass every correct answer and fail
every corrupted one. With --live N, the LLM judge alone also scores N answers
that contain a wrong fact (plus 2 correct ones), to show what the code check
adds to an LLM-only judge.

Usage:
    python eval_verifier.py [--n 20] [--seed 3]
    python eval_verifier.py --live 6        # about 10,000 tokens on gpt-oss-120b
Results are saved to docs/results/verifier.json.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import config
import quality
from ingest import get_collection

FACTUAL = ("wrong_date", "wrong_developer", "wrong_metacritic")
_NAME_OK = re.compile(r"^[A-Z0-9][\w&.'’ -]*$")  # developer names the grounding check can read


def games_with_facts(collection, n, seed):
    """Games whose text gives a full release date, a developer and a Metacritic score."""
    unique = {m["game_id"]: m for m in collection.get(include=["metadatas"])["metadatas"]}
    games = []
    for meta in unique.values():
        text = meta["full_text"]
        released = re.search(r"Released: (\d{4}-\d{2}-\d{2})\.", text)
        developers = re.search(r"Developers: ([^.]+?)\.", text)
        metacritic = re.search(r"Metacritic: (\d{2,3})\.", text)
        developer = developers[1].split(",")[0].strip() if developers else ""
        if released and metacritic and _NAME_OK.match(developer):
            games.append({"name": meta["name"], "url": meta["url"], "text": text[:config.SOURCE_TEXT_LIMIT],
                          "released": released[1], "developer": developer, "metacritic": int(metacritic[1])})
    games.sort(key=lambda g: g["name"])
    random.Random(seed).shuffle(games)
    return games[:n]


def answer_variants(game, other):
    """The correct answer and five corrupted versions of it."""
    correct = (f"{game['name']} was developed by {game['developer']} and released on {game['released']} [S1]. "
               f"It has a Metacritic score of {game['metacritic']} [S1].")
    year = int(game["released"][:4])
    score = game["metacritic"]
    return {
        "correct": correct,
        "wrong_date": correct.replace(game["released"], f"{year + 1}{game['released'][4:]}"),
        "wrong_developer": correct.replace(f"by {game['developer']} and", f"by {other['developer']} and"),
        "wrong_metacritic": correct.replace(f"score of {score}", f"score of {score - 7 if score > 70 else score + 7}"),
        "missing_source": correct.replace("[S1]", "[S2]"),
        "no_citation": correct.replace(" [S1]", ""),
    }


def question_for(game):
    return f"Who developed {game['name']}, when was it released, and what is its Metacritic score?"


def run_offline(games):
    rows = []
    for i, game in enumerate(games):
        other = next(o for o in games[i + 1:] + games[:i] if o["developer"].lower() not in game["text"].lower())
        source = [{"name": game["name"], "url": game["url"], "text": game["text"]}]
        for kind, answer in answer_variants(game, other).items():
            check = quality.grounding_check(answer, source)
            rows.append({"game": game["name"], "kind": kind, "grounding_passed": check["passed"],
                         "issues": check["issues"][:2]})
    summary = {}
    for kind in ["correct", *FACTUAL, "missing_source", "no_citation"]:
        subset = [r for r in rows if r["kind"] == kind]
        key = "passed" if kind == "correct" else "caught"
        hits = sum(r["grounding_passed"] == (kind == "correct") for r in subset)
        summary[kind] = {"answers": len(subset), key: hits, "rate": round(hits / len(subset), 3)}
    return summary, rows


def run_live(games, n, pause):
    """The LLM judge alone on n answers with a wrong fact and 2 correct answers."""
    picks = [(games[i % len(games)], FACTUAL[i % len(FACTUAL)]) for i in range(n)]
    picks += [(games[-1], "correct"), (games[-2], "correct")]
    rows = []
    for i, (game, kind) in enumerate(picks):
        other = next(o for o in games if o["developer"].lower() not in game["text"].lower())
        answer = answer_variants(game, other)[kind]
        source = [{"name": game["name"], "url": game["url"], "text": game["text"]}]
        review = quality.llm_judge(question_for(game), answer, source)
        lowest = min(int(review[k]) for k in ("accuracy", "relevance", "completeness"))
        rows.append({"game": game["name"], "kind": kind, "accuracy": review["accuracy"],
                     "relevance": review["relevance"], "completeness": review["completeness"],
                     "judge_failed_it": lowest < quality.PASS_SCORE,
                     "grounding_failed_it": not quality.grounding_check(answer, source)["passed"],
                     "feedback": str(review.get("feedback", ""))[:200]})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        if i < len(picks) - 1:
            time.sleep(pause)
    wrong = [r for r in rows if r["kind"] != "correct"]
    return {"wrong_fact_answers": len(wrong),
            "caught_by_judge_alone": sum(r["judge_failed_it"] for r in wrong),
            "caught_by_grounding_check": sum(r["grounding_failed_it"] for r in wrong),
            "correct_answers": len(rows) - len(wrong),
            "correct_failed_by_judge": sum(r["judge_failed_it"] for r in rows if r["kind"] == "correct")}, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20, help="games to build answers from")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--live", type=int, default=0, help="also ask the LLM judge about N wrong-fact answers")
    ap.add_argument("--pause", type=int, default=10, help="seconds between live judge calls")
    ap.add_argument("--out", default="docs/results")
    args = ap.parse_args()
    games = games_with_facts(get_collection(), args.n, args.seed)
    summary, rows = run_offline(games)
    result = {"games": len(games), "grounding_check": summary}
    if args.live:
        result["llm_judge_alone"], result["live_rows"] = run_live(games, args.live, args.pause)
    result["offline_rows"] = rows
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verifier.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_rows")}, indent=2))
    print("saved", out / "verifier.json")


if __name__ == "__main__":
    main()
