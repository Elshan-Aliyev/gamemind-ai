"""Data model diagram for the report: the SQLite tables and the two Chroma collections.

Writes data_model.dot and renders data_model.png next to this script.
Needs Graphviz (`dot`) on PATH or in C:/Program Files/Graphviz/bin.
    python docs/diagrams/data_model.py
"""
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
DOT = shutil.which("dot") or "C:/Program Files/Graphviz/bin/dot.exe"
FONT = "Segoe UI"
GREEN, GREEN_FILL = "#3B8255", "#E8F5EC"
PURPLE, PURPLE_FILL = "#6F4BA8", "#F0EAFA"
GREY = "#3E4C59"


def html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def entity(name: str, title: str, subtitle: str, rows: list[tuple[str, str, str]],
           color: str = GREEN, fill: str = GREEN_FILL) -> str:
    """One table node. rows: (port, field, description); ">port" marks the right cell."""
    cells = [f'<tr><td colspan="2" bgcolor="{fill}" align="left"><b>{html(title)}</b><br/>'
             f'<font point-size="9.5" color="{GREY}">{html(subtitle)}</font></td></tr>']
    for port, field, text in rows:  # a port starting with ">" sits on the right cell (edges leaving east)
        left = f' port="{port}"' if port and not port.startswith(">") else ""
        right = f' port="{port[1:]}"' if port.startswith(">") else ""
        cells.append(f'<tr><td align="left"{left}><b>{html(field)}</b></td>'
                     f'<td align="left" balign="left"{right}><font point-size="9.5" color="{GREY}">{lines(text)}</font></td></tr>')
    table = (f'<table border="1" cellborder="1" cellspacing="0" cellpadding="4" color="{color}">'
             + "".join(cells) + "</table>")
    return f"{name} [shape=plain, label=<{table}>];"


def lines(text: str) -> str:
    """Escape text; "|" starts a new left-aligned line."""
    return '<br align="left"/>'.join(html(part) for part in text.split("|"))


def link(a: str, b: str, label: str, dashed: bool = False) -> str:
    style = ", style=dashed" if dashed else ""
    return (f'{a} -> {b} [color="{GREY}"{style}, '
            f'label=<<font point-size="9.5" color="#52606D">{html(label)}</font>>];')


def build() -> str:
    runs = entity("runs", "research_runs", "episodic memory: one row per question (SQLite)", [
        ("id", "id", "INTEGER, primary key"),
        ("", "question", "TEXT, personal data removed"),
        ("", "standalone_question", "TEXT, follow-up rewritten by the Planner"),
        ("", "answer", "TEXT, cited answer"),
        (">src", "sources_json", "TEXT, sources shown with the answer"),
        ("", "scores_json", "TEXT, judge scores and grounding result"),
        ("", "status", "TEXT: approved, unconfirmed, cached,|blocked, out_of_scope, error"),
        ("", "kind", "TEXT: research, cached, blocked,|out_of_scope"),
        (">pv", "prompt_version", "INTEGER, lessons the agents used"),
        ("", "trace_json", "TEXT, steps, models, tokens, time"),
        ("", "created_at", "TEXT, UTC time"),
    ])
    feedback = entity("feedback", "feedback", "thumbs up / down from the analyst (SQLite)", [
        ("", "id", "INTEGER, primary key"),
        (">run", "run_id", "INTEGER, foreign key|to research_runs.id"),
        ("", "rating", "INTEGER, +1 or -1"),
        ("", "created_at", "TEXT, UTC time"),
    ])
    lessons = entity("lessons", "reflection_lessons", "lessons written by the Reflection agent (SQLite)", [
        ("", "id", "INTEGER, primary key"),
        ("", "lesson", "TEXT, unique (case ignored)"),
        ("", "created_at", "TEXT, UTC time"),
    ], PURPLE, PURPLE_FILL)
    versions = entity("versions", "prompt_versions", "procedural memory: lessons in the prompts (SQLite)", [
        ("id", "id", "INTEGER, primary key"),
        ("", "lessons_json", "TEXT, up to 5 lessons"),
        ("", "note", "TEXT, why the version was made"),
        ("", "created_at", "TEXT, UTC time"),
    ], PURPLE, PURPLE_FILL)
    meta = entity("meta", "meta", "reflection schedule (SQLite)", [
        ("", "key", "TEXT, primary key:|last_reflection_at,|runs_at_last_reflection"),
        ("", "value", "TEXT"),
    ], PURPLE, PURPLE_FILL)
    chunks = entity("chunks", "game_chunks (ChromaDB, ./chroma_db)", "semantic memory: 1,000 games, 2,851 chunks", [
        ("", "id", "<RAWG game id>-<chunk number>"),
        ("", "document", "chunk of about 700 characters (100 overlap)"),
        ("", "embedding", "384 numbers, all-MiniLM-L6-v2"),
        ("url", "metadata", "game_id, name, url, full_text,|released_year, genres, platforms, updated"),
        ("", "collection metadata", "kb_version: rebuilds the BM25|index after an ingest"),
    ])
    episodes = entity("episodes", "episodes (ChromaDB, ~/.gamemind-ai/episodes)", "episodic answer cache", [
        ("", "id", "run id as text"),
        ("", "document", "question in lower case,|no punctuation"),
        ("", "embedding", "384 numbers, all-MiniLM-L6-v2"),
        (">run", "metadata.run_id", "approved run in research_runs"),
    ])
    body = [
        feedback, episodes, "{rank=same; feedback; episodes}",
        runs, lessons, meta, "{rank=same; runs; lessons; meta}",
        versions, chunks, "{rank=same; versions; chunks}",
        link("feedback:run:e", "runs:id:w", "run_id"),
        link("episodes:run:e", "runs:id:w", "run_id"),
        link("runs:pv:e", "versions:id:w", "prompt_version"),
        link("lessons:e", "versions:w", "newest lessons", dashed=True),
        link("runs:src:e", "chunks:url:w", "cites url", dashed=True),
    ]
    text = "\n  ".join(body)
    return f"""digraph data_model {{
  graph [rankdir=LR, fontname="{FONT}", fontsize=15, labelloc=t, labeljust=l, pad=0.25, nodesep=0.3,
         ranksep=0.35, dpi=200, bgcolor=white, label=<<b>GameMind AI data model</b><br/><font point-size="10" color="#52606D">SQLite: ~/.gamemind-ai/gamemind.sqlite3. Knowledge base: ./chroma_db (shipped). Purple: written by the Reflection agent. Dashed: logical link.</font>>];
  node [fontname="{FONT}", fontsize=11];
  edge [fontname="{FONT}", penwidth=1.2, arrowsize=0.7];
  {text}
}}
"""


if __name__ == "__main__":
    dot_file = HERE / "data_model.dot"
    dot_file.write_text(build(), encoding="utf-8")
    subprocess.run([DOT, "-Tpng", str(dot_file), "-o", str(HERE / "data_model.png")], check=True)
    print("rendered data_model")
