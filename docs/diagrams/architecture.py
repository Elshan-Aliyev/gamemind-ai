"""Draw the GameMind v2 architecture (as built) to SVG and PNG.

Usage: python docs/diagrams/architecture.py docs
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["svg.fonttype"] = "none"  # keep text as text in the SVG
plt.rcParams["font.family"] = "DejaVu Sans"

INK, MUTED = "#1F2933", "#52606D"
STYLE = {  # fill, edge
    "ui": ("#FFFFFF", "#323F4B"),
    "code": ("#EEF2F6", "#616E7C"),
    "llm": ("#E6F0FB", "#2F6DB5"),
    "data": ("#E8F5EC", "#3B8255"),
    "ext": ("#FDF1E1", "#B8731D"),
    "refl": ("#F0EAFA", "#6F4BA8"),
    "note": ("#FFFFFF", "#9AA5B1"),
}

fig = plt.figure(figsize=(16, 9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 160)
ax.set_ylim(0, 90)
ax.axis("off")


def box(x, y, w, h, kind, title, tag="", lines=(), title_size=10.5):
    fill, edge = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=fill, edgecolor=edge, linewidth=1.4,
                                linestyle="--" if kind == "refl" else "-"))
    top = y + h - 2.0
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=INK)
    if tag:
        top -= 2.4
        ax.text(x + w / 2, top, tag, ha="center", va="center", fontsize=8.3, color=edge, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, top - 2.5 - i * 2.05, line, ha="center", va="center", fontsize=7.9, color=MUTED)


def arrow(x1, y1, x2, y2, label="", rad=0.0, dashed=False, label_dx=0.0, label_dy=0.0, color="#3E4C59",
          both=False, fontsize=7.6):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<|-|>" if both else "-|>", mutation_scale=11,
                                 connectionstyle=f"arc3,rad={rad}", color=color, linewidth=1.25,
                                 linestyle=(0, (4, 3)) if dashed else "-", shrinkA=1, shrinkB=1))
    if label:
        ax.text((x1 + x2) / 2 + label_dx, (y1 + y2) / 2 + label_dy, label, ha="center", va="center",
                fontsize=fontsize, color=color, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))


# Title
ax.text(3, 87.3, "GameMind AI v2: multi-agent research workflow (LangGraph)", fontsize=16, fontweight="bold",
        color=INK, va="center")
ax.text(3, 84.0, "Planner (L1) hands work to Research, Summary and Verifier (L2); Reflection (L2) improves the "
        "prompts in the background. Every answer is checked against its sources before it is shown.",
        fontsize=9.2, color=MUTED, va="center")
ax.text(3, 81.1, "Early exits go straight to Save: blocked (guard) · out of scope (planner) · cached (recall) · "
        "error (any step; shown as a polite message, never a stack trace).", fontsize=8.6, color=MUTED, va="center")

# Band 1: user interface
box(3, 72.3, 153, 6.3, "ui", "Streamlit UI",
    lines=["chat with follow-ups · memory and cache switches · status badge · plan, grounding and trace panels · "
           "thumbs up / down feedback · saved research · reflection dashboard"])

# Band 2: workflow
W, G, X0, Y, H = 19.5, 2.75, 3.0, 48.5, 16.0
xs = [X0 + i * (W + G) for i in range(7)]
nodes = [
    ("code", "Guard", "code", ["remove personal data", "block piracy, cheat tools,", "prompt injection",
                               "per-session rate limit"]),
    ("llm", "Planner  L1", "gpt-oss-120b", ["standalone question", "in scope? question type", "1-3 searches, web?",
                                            "+ current lessons"]),
    ("code", "Recall", "code", ["episodic cache: same", "question and numbers,", "approved, at most", "14 days old"]),
    ("llm", "Research  L2", "gpt-oss-20b", ["tool loop (max 4 rounds)", "knowledge base first;",
                                            "web only if planned or", "the database is not confident"]),
    ("llm", "Summary  L2", "gpt-oss-20b", ["cited answer [S1], [S2]", "table for comparisons",
                                           "abstains without evidence", "+ current lessons"]),
    ("llm", "Verifier  L2", "code + gpt-oss-120b", ["1. grounding check: citations,", "dates, years, scores,",
                                                    "developers in the sources", "2. LLM judge: 3 scores"]),
    ("code", "Save", "code", ["run + trace + prompt version", "remember approved answer",
                              "start reflection when due"]),
]
for x, (kind, title, tag, lines) in zip(xs, nodes):
    box(x, Y, W, H, kind, title, tag, lines)
for i in range(6):
    arrow(xs[i] + W, Y + 7, xs[i + 1], Y + 7)


def elbow(points, color="#B42318"):
    ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]], color=color, linewidth=1.4)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=11, color=color,
                                 linewidth=1.4, shrinkA=0, shrinkB=0.5))


# Targeted retries: verifier -> summary (rewrite), verifier -> planner (plan again)
top = Y + H
elbow([(xs[5] + 3.5, top), (xs[5] + 3.5, top + 3.0), (xs[4] + W - 5.5, top + 3.0), (xs[4] + W - 5.5, top)])
ax.text(xs[4] + W + G / 2 - 1.0, top + 1.5, "rewrite", ha="center", va="center", fontsize=7.6, color="#B42318")
elbow([(xs[5] + W - 5.5, top), (xs[5] + W - 5.5, top + 5.4), (xs[1] + W / 2, top + 5.4), (xs[1] + W / 2, top)])
ax.text((xs[1] + W / 2 + xs[5] + W - 5.5) / 2, top + 6.5,
        "Verifier fails the answer: wrong or missing evidence -> plan again; wording or grounding -> rewrite "
        "(at most 2 retries, then 'unconfirmed')", ha="center", va="center", fontsize=7.8, color="#B42318")

# UI <-> workflow
arrow(xs[0] + W / 2, 72.3, xs[0] + W / 2, Y + H, "question +\nlast 3 turns", label_dx=0, label_dy=0.4)
arrow(xs[6] + W / 2, Y + H, xs[6] + W / 2, 72.3, "answer, status,\nsources, trace", label_dy=0.4)

# Band 3: memory panel, stores and tools
YB, HB = 27.5, 13.5
box(3, YB, W * 2 + G, HB, "note", "Memory", lines=[
    "working: LangGraph state of one run",
    "short-term: last 3 turns (follow-ups)",
    "episodic: run history + answer cache",
    "semantic: game knowledge base (RAG)",
    "procedural: lessons in versioned prompts"], title_size=10)
box(xs[2], YB, W, HB, "data", "Answer cache", "Chroma: episodes", ["approved answers", "embedded questions"])
box(xs[3], YB, W, HB, "code", "Hybrid search", "vector + BM25, fused (RRF)", ["confidence gate:", "weak match -> web allowed"])
box(xs[4], YB, W, HB, "ext", "Tavily web search", "external API", ["news, new releases", "max 2 searches per run"])
box(xs[5], YB, W * 2 + G, HB, "data", "SQLite", "episodic + procedural memory", [
    "runs, traces, scores, feedback", "lessons and prompt versions", "reflection schedule (meta)"])
arrow(xs[2] + W / 2, Y, xs[2] + W / 2, YB + HB, both=True)
arrow(xs[3] + W / 2, Y, xs[3] + W / 2, YB + HB, "search_knowledge_base", label_dy=0.2, fontsize=6.8)
arrow(xs[3] + W - 2, Y, xs[4] + 4, YB + HB, "search_web", label_dx=2.6, label_dy=1.6, fontsize=6.8)
arrow(xs[6] + W / 2, Y, xs[6] + W / 2, YB + HB)

# Band 4: knowledge base build, evaluation, reflection
YC, HC = 7.5, 13.0
box(3, YC, W, HC, "ext", "RAWG API", "external API", ["best Metacritic + most", "added games"])
box(xs[1], YC, W, HC, "code", "Incremental ingest", "ingest.py", ["skip unchanged games", "chunk (700 chars) + embed"])
box(xs[3], YC, W, HC, "data", "ChromaDB", "game_chunks", ["~1,000 games", "MiniLM embeddings"])
box(xs[4], YC, W, HC, "note", "Quality and ops", "", ["pytest (offline) in CI", "retrieval + verifier evals",
                                                       "Docker image, pinned deps"])
box(xs[5], YC, W * 2 + G, HC, "refl", "Reflection  L2  (background)", "gpt-oss-120b", [
    "due every 14 days or 20 new runs", "metrics by prompt version -> up to 3 lessons",
    "-> new prompt version for Planner and Summary"])
arrow(3 + W, YC + HC / 2, xs[1], YC + HC / 2)
arrow(xs[1] + W, YC + HC / 2, xs[3], YC + HC / 2, "upsert chunks", label_dy=1.6)
arrow(xs[3] + W / 2, YB, xs[3] + W / 2, YC + HC)
arrow(xs[5] + 6, YB, xs[5] + 6, YC + HC, "runs, scores,\nfeedback", label_dx=-0.2)
arrow(xs[6] + 12, YC + HC, xs[6] + 12, YB, "lessons,\nprompt version", label_dx=0.2)

# Legend
lx, ly = 3, 2.6
for kind, label in [("code", "code step"), ("llm", "LLM agent (Groq model)"), ("data", "data store"),
                    ("ext", "external API"), ("refl", "background agent")]:
    fill, edge = STYLE[kind]
    ax.add_patch(FancyBboxPatch((lx, ly - 1.1), 3.2, 2.2, boxstyle="round,pad=0,rounding_size=0.5",
                                facecolor=fill, edgecolor=edge, linewidth=1.2,
                                linestyle="--" if kind == "refl" else "-"))
    ax.text(lx + 4.2, ly, label, fontsize=8.2, color=MUTED, va="center")
    lx += 6.5 + len(label) * 1.05
ax.text(157, ly, "red arrows: targeted retries", fontsize=8.2, color="#B42318", va="center", ha="right")

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "architecture.svg")
fig.savefig(out / "architecture.png", dpi=170)
print("saved", out / "architecture.svg", out / "architecture.png")
