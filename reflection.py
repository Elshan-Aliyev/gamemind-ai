"""Reflection agent (L2): learns from recent runs and updates the prompts.

It is due every 14 days or every 20 new research runs (the first time after
5 runs). The app starts it in the background when it is due; it can also be
run by hand or from a scheduled job:

    python reflection.py            # run now
    python reflection.py --if-due   # run only when due

It measures recent runs (approval rate, scores, grounding failures, cache
hits, latency, tokens, user feedback, and approval per prompt version), asks
the model for up to 3 lessons, saves them, and builds a new prompt version
from the 5 most recent lessons. The planner and summary agents read that
version (procedural memory) and every run records the version it used, so
the next reflection can compare versions.
"""
import argparse
import json
import threading
from datetime import datetime, timezone
from typing import TypedDict

from dotenv import load_dotenv

import config
import db
from llm import error_text, get_llm, tracked_invoke

load_dotenv()

INSTRUCTIONS = """You are the Reflection agent of GameMind AI.
Review the research runs of the last {days} days: the metrics, the metrics per prompt version,
and the verifier's feedback on answers that failed.
Suggest up to 3 short lessons that would improve future answers (planning searches, choosing
sources, writing cited answers). Only suggest lessons supported by the results, and do not repeat
the current lessons. If there are no clear problems, return an empty list.
Write each lesson as one short imperative sentence."""


class ReflectionResult(TypedDict):
    lessons: list[str]


_running = threading.Lock()


def _percent(part: int, whole: int) -> float:
    return round(part / whole * 100, 2) if whole else 0


def _average(values) -> float:
    numbers = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(numbers) / len(numbers), 2) if numbers else 0


def _score(run: dict, key: str):
    scores = run.get("scores")
    return scores.get(key) if isinstance(scores, dict) else None


def _approval(runs: list[dict]) -> float:
    return _percent(sum(run["status"] == "approved" for run in runs), len(runs))


def compute_metrics(runs: list[dict], days: int = 14) -> dict:
    """Metrics over research runs (v1 keys first), plus cache hits, cost and user feedback."""
    research = [run for run in runs if run.get("kind", "research") == "research"]
    traces = [run.get("trace") or [] for run in research]
    by_version: dict[str, list[dict]] = {}
    for run in research:
        by_version.setdefault(str(run.get("prompt_version") or 0), []).append(run)
    feedback = db.get_feedback_summary(days)
    return {
        "total_runs": len(research),
        "approval_rate": _approval(research),
        "average_accuracy": _average(_score(run, "accuracy") for run in research),
        "average_relevance": _average(_score(run, "relevance") for run in research),
        "average_completeness": _average(_score(run, "completeness") for run in research),
        "grounding_failure_rate": _percent(
            sum((_score(run, "grounding") or {}).get("passed") is False for run in research), len(research)),
        "cache_hits": sum(run.get("kind") == "cached" for run in runs),
        "avg_latency_ms": round(_average([sum(e.get("ms") or 0 for e in trace) for trace in traces if trace])),
        "avg_tokens": round(_average([sum((e.get("input_tokens") or 0) + (e.get("output_tokens") or 0)
                                          for e in trace) for trace in traces if trace])),
        "feedback_up": feedback["up"],
        "feedback_down": feedback["down"],
        "by_prompt_version": {
            version: {"runs": len(group), "approval_rate": _approval(group),
                      "average_accuracy": _average(_score(run, "accuracy") for run in group)}
            for version, group in sorted(by_version.items())},
    }


def run_reflection(*, llm=None, days: int = 14) -> dict:
    """Reflect on the last `days` days: {"metrics", "lessons" (all, oldest first), "prompt_version"}."""
    runs = db.get_recent_runs(days=days, limit=1000)
    metrics = compute_metrics(runs, days)
    version, current = db.get_current_prompt_version()
    if metrics["total_runs"] == 0:
        return {"metrics": metrics, "lessons": db.get_lessons(), "prompt_version": version}

    failed = [str(_score(run, "feedback")).strip() for run in runs
              if run.get("kind", "research") == "research" and run["status"] != "approved"
              and _score(run, "feedback")][:20]
    payload = json.dumps({"metrics": metrics, "feedback_on_failed_answers": failed,
                          "current_lessons": db.get_lessons()[-config.REFLECTION_LESSONS_IN_PROMPT:]},
                         ensure_ascii=False)
    model = (llm or get_llm("reflection")).with_structured_output(
        ReflectionResult, method="json_schema", strict=True, include_raw=True)
    event = {"retries": 0, "input_tokens": 0, "output_tokens": 0}
    out = tracked_invoke(event, lambda: model.invoke(
        [("system", INSTRUCTIONS.format(days=days)), ("human", payload)]))
    if out.get("parsed") is None:
        raise ValueError(f"reflection output could not be parsed: {out.get('parsing_error')}")
    for lesson in (out["parsed"].get("lessons") or [])[:3]:
        if isinstance(lesson, str) and lesson.strip():
            db.save_lesson(" ".join(lesson.split()))

    latest = db.get_lessons()[-config.REFLECTION_LESSONS_IN_PROMPT:]
    if latest and latest != current:
        version = db.create_prompt_version(latest, note=f"reflection on {metrics['total_runs']} runs, "
                                                        f"{event['input_tokens'] + event['output_tokens']} tokens")
    db.set_meta("last_reflection_at", datetime.now(timezone.utc).isoformat())
    db.set_meta("runs_at_last_reflection", str(db.count_runs(kind="research")))
    return {"metrics": metrics, "lessons": db.get_lessons(), "prompt_version": version}


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def reflection_due(now: datetime | None = None) -> tuple[bool, str]:
    """(due, reason). Due after REFLECTION_EVERY_RUNS new runs, or REFLECTION_EVERY_DAYS days with new runs."""
    total = db.count_runs(kind="research")
    last = db.get_meta("last_reflection_at")
    if last is None:
        if total >= config.REFLECTION_MIN_RUNS:
            return True, f"first reflection ({total} runs)"
        return False, f"not due: {total}/{config.REFLECTION_MIN_RUNS} runs before the first reflection"
    new_runs = total - int(db.get_meta("runs_at_last_reflection", "0") or 0)
    days = (_utc(now or datetime.now(timezone.utc)) - _utc(datetime.fromisoformat(last))).days
    if new_runs >= config.REFLECTION_EVERY_RUNS:
        return True, f"{new_runs} new runs"
    if new_runs > 0 and days >= config.REFLECTION_EVERY_DAYS:
        return True, f"{days} days since the last reflection"
    return False, (f"not due: {new_runs}/{config.REFLECTION_EVERY_RUNS} new runs, "
                   f"{days}/{config.REFLECTION_EVERY_DAYS} days")


def maybe_run_reflection(background: bool = True) -> str:
    """Start a reflection if one is due: "started", "running" or "not due: ..."."""
    due, reason = reflection_due()
    if not due:
        return reason
    if not _running.acquire(blocking=False):
        return "running"

    def work():
        try:
            run_reflection()
        except Exception as error:
            print(f"[reflection] failed: {error_text(error)}")
        finally:
            _running.release()

    if background:
        threading.Thread(target=work, name="gamemind-reflection", daemon=True).start()
    else:
        work()
    return "started"


def main():
    parser = argparse.ArgumentParser(description="GameMind reflection agent")
    when = parser.add_mutually_exclusive_group()
    when.add_argument("--if-due", action="store_true", help="run only when the schedule says it is due")
    when.add_argument("--force", action="store_true", help="run now (the default)")
    args = parser.parse_args()
    if args.if_due:
        print(maybe_run_reflection(background=False))
    else:
        print(json.dumps(run_reflection(), indent=2))


if __name__ == "__main__":
    main()
