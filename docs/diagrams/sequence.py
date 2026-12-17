"""UML sequence diagram of one question through GameMind AI v2 (matplotlib).
    python docs/diagrams/sequence.py   ->  docs/diagrams/sequence.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
INK, MUTED, LINE, RED, PURPLE = "#1F2933", "#52606D", "#3E4C59", "#B42318", "#6F4BA8"
STYLE = {"ui": ("#FFFFFF", "#323F4B"), "code": ("#EEF2F6", "#616E7C"), "llm": ("#E6F0FB", "#2F6DB5"),
         "data": ("#E8F5EC", "#3B8255")}
LANES = [("analyst", "Research Analyst", "«actor»", "ui"), ("ui", "Streamlit UI", "app.py", "ui"),
         ("wf", "Workflow", "graph.py (LangGraph)", "code"), ("planner", "Planner", "gpt-oss-120b", "llm"),
         ("memory", "Memory", "memory.py", "code"), ("research", "Research", "gpt-oss-20b", "llm"),
         ("tools", "Search tools", "ChromaDB, Tavily", "data"), ("summary", "Summary", "gpt-oss-20b", "llm"),
         ("verifier", "Verifier", "code + gpt-oss-120b", "llm"), ("db", "Run store", "db.py, SQLite", "data")]
# (from, to, text, kind): kind is call, return, self or retry; SPACE leaves an empty row
SPACE = ("", "", "", "space")
MESSAGES = [
    ("analyst", "ui", "asks a question", "call"),
    ("ui", "wf", "run_question(question, last 3 turns)", "call"),
    ("wf", "wf", "guard: remove personal data; block piracy, cheats, injection; rate limit", "self"),
    SPACE,
    ("wf", "planner", "make_plan(question, history, lessons)", "call"),
    ("planner", "wf", "plan: standalone question, type, 1-3 searches, web?", "return"),
    ("wf", "memory", "recall(standalone question)", "call"),
    ("memory", "wf", "miss  (a hit returns the cached answer and skips to save)", "return"),
    ("wf", "research", "run_research(plan)", "call"),
    SPACE,
    ("research", "tools", "search_knowledge_base(query)", "call"),
    ("tools", "research", "games + confidence", "return"),
    ("research", "tools", "search_web(query)  only if allowed", "call"),
    ("tools", "research", "web results", "return"),
    ("research", "wf", "up to 6 sources", "return"),
    ("wf", "summary", "write_answer(question, sources, type, lessons)", "call"),
    ("summary", "wf", "answer with [S1], [S2] citations", "return"),
    ("wf", "verifier", "check_quality(question, answer, sources)", "call"),
    ("verifier", "wf", "scores, grounding result, retry target", "return"),
    SPACE,
    ("wf", "summary", "rewrite with feedback  (accuracy or grounding)", "retry"),
    ("wf", "planner", "plan again with feedback  (relevance or completeness)", "retry"),
    ("wf", "db", "save_run(answer, scores, status, trace, prompt version)", "call"),
    ("wf", "memory", "remember(question)  approved answers only", "call"),
    ("wf", "ui", "answer, status, sources, plan, trace", "return"),
    ("ui", "analyst", "answer with status badge, sources and panels", "return"),
    ("analyst", "ui", "thumbs up / down", "call"),
    ("ui", "db", "save_feedback(run, rating)", "call"),
]
FRAGMENTS = [("search_knowledge_base", "web results", "loop", "at most 4 tool rounds"),
             ("rewrite with feedback", "plan again", "alt", "verifier failed and retries left (max 2)")]
GAP, ROW = 1.38, 0.34


def main(out: Path) -> None:
    x = {key: i * GAP for i, (key, *_) in enumerate(LANES)}
    rows = len(MESSAGES)
    fig, ax = plt.subplots(figsize=(13.6, 2.0 + ROW * (rows + 2)))
    bottom = -(0.35 + ROW * (rows + 1.3))
    ax.set_xlim(-0.75, x["db"] + 0.75)
    ax.set_ylim(bottom - 0.1, 1.25)
    ax.axis("off")
    for key, title, sub, kind in LANES:
        fill, edge = STYLE[kind]
        ax.add_patch(FancyBboxPatch((x[key] - 0.63, 0.12), 1.26, 0.62, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fill, ec=edge, lw=1.3))
        ax.text(x[key], 0.53, title, ha="center", va="center", fontsize=9.0 if len(title) < 15 else 8.2, fontweight="bold", color=INK)
        ax.text(x[key], 0.3, sub, ha="center", va="center", fontsize=7.0, color=edge if kind == "llm" else MUTED)
        ax.plot([x[key], x[key]], [0.12, bottom], color="#9AA5B1", lw=0.9, ls=(0, (4, 3)), zorder=0)
    y_of = [-(0.35 + ROW * (i + 1)) for i in range(rows)]
    for (a, b, label, kind), y in zip(MESSAGES, y_of):
        color = RED if kind == "retry" else LINE
        if kind == "space":
            continue
        if kind == "self":
            ax.plot([x[a], x[a] + 0.28, x[a] + 0.28, x[a] + 0.05], [y + 0.07, y + 0.07, y - 0.1, y - 0.1],
                    color=color, lw=1.1)
            ax.annotate("", xy=(x[a] + 0.02, y - 0.1), xytext=(x[a] + 0.1, y - 0.1),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, mutation_scale=9))
            ax.text(x[a] + 0.36, y, label, ha="left", va="center", fontsize=8.2, color=INK,
                    bbox=dict(fc="white", ec="none", pad=0.6))
            continue
        dashed = kind == "return"
        ax.annotate("", xy=(x[b], y), xytext=(x[a], y),
                    arrowprops=dict(arrowstyle="-|>" if not dashed else "->", color=color, lw=1.1,
                                    ls=(0, (5, 3)) if dashed or kind == "retry" else "-", mutation_scale=10,
                                    shrinkA=0, shrinkB=0))
        mid = (x[a] + x[b]) / 2
        ax.text(mid, y + 0.085, label, ha="center", va="bottom", fontsize=8.2,
                color=RED if kind == "retry" else INK, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.9))
    starts = {m[2]: i for i, m in enumerate(MESSAGES) if m[2]}
    for first_text, last_text, op, guard in FRAGMENTS:
        first = next(i for t, i in starts.items() if t.startswith(first_text))
        last = next(i for t, i in starts.items() if t.startswith(last_text))
        keys = [k for m in MESSAGES[first:last + 1] for k in m[:2]]
        left, right = min(x[k] for k in keys) - 0.42, max(x[k] for k in keys) + 0.42
        top, low = y_of[first] + ROW * 1.45, y_of[last] - ROW * 0.25
        color = RED if op == "alt" else PURPLE
        ax.add_patch(Rectangle((left, low), right - left, top - low, fill=False, ec=color, lw=1.0, zorder=0.5))
        ax.text(left + 0.04, top - 0.02, f" {op} ", ha="left", va="top", fontsize=8, fontweight="bold",
                color="white", bbox=dict(fc=color, ec=color, pad=1.2))
        ax.text(left + 0.2 + 0.075 * len(op), top - 0.025, f"[{guard}]", ha="left", va="top", fontsize=7.8, color=color)
    ax.text(-0.72, 1.22, "UML sequence diagram: one question through GameMind AI v2", fontsize=12.5,
            fontweight="bold", color=INK, va="top")
    ax.text(x["db"] + 0.72, 1.2, "solid: call   dashed: reply   red: targeted retry", fontsize=8, color=MUTED,
            va="top", ha="right")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(Path(__file__).with_name("sequence.png"))
