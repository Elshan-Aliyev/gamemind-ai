"""Design diagrams for the report: hierarchy, one workflow per agent, UML components.

Writes Graphviz DOT files and renders them to PNG next to this script.
Needs Graphviz (`dot`) on PATH or in C:/Program Files/Graphviz/bin.
    python docs/diagrams/workflows.py
"""
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
DOT = shutil.which("dot") or "C:/Program Files/Graphviz/bin/dot.exe"
FONT = "Segoe UI"
STYLE = {  # fill, edge: the palette of docs/architecture.png
    "code": ("#EEF2F6", "#616E7C"), "llm": ("#E6F0FB", "#2F6DB5"), "data": ("#E8F5EC", "#3B8255"),
    "ext": ("#FDF1E1", "#B8731D"), "refl": ("#F0EAFA", "#6F4BA8"), "ui": ("#FFFFFF", "#323F4B"),
    "good": ("#E8F5EC", "#3B8255"), "bad": ("#FDECEA", "#B42318"), "plain": ("#FFFFFF", "#9AA5B1"),
}
RED, PURPLE, GREY = "#B42318", "#6F4BA8", "#3E4C59"


def html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def node(name, title, detail="", kind="code", model="", shape="box", width=None):
    fill, edge = STYLE[kind]
    parts = [f"<b>{html(title)}</b>"] if title else []
    if model:
        parts.append(f'<font color="{edge}" point-size="10"><b>{html(model)}</b></font>')
    parts += [f'<font point-size="10" color="#3E4C59">{html(line)}</font>' for line in detail.split("\n") if line]
    style = "rounded,filled" + (",dashed" if kind == "refl" else "") if shape == "box" else "filled"
    size = f", width={width}" if width else ""
    return (f'{name} [shape={shape}, style="{style}", fillcolor="{fill}", color="{edge}", '
            f'label=<{"<br/>".join(parts)}>{size}];')


def decision(name, text):
    lines = "<br/>".join(html(line) for line in text.split("\n"))
    return (f'{name} [shape=diamond, style=filled, fillcolor="#FFFFFF", color="#323F4B", '
            f'label=<<font point-size="10">{lines}</font>>, margin="0.02,0.02"];')


def start(name="start"):
    return f'{name} [shape=circle, style=filled, fillcolor="#1F2933", color="#1F2933", label="", width=0.2];'


def edge(a, b, label="", color=GREY, extra=""):
    text = "<br/>".join(html(line) for line in label.splitlines())
    lab = f', label=<<font point-size="9.5" color="#52606D">{text}</font>>' if label else ""
    return f'{a} -> {b} [color="{color}"{lab}{", " + extra if extra else ""}];'


def graph(name, title, body, rankdir="TB", extra=""):
    text = "\n  ".join(body)
    dot = f"""digraph "{name}" {{
  graph [rankdir={rankdir}, fontname="{FONT}", fontsize=15, labelloc=t, labeljust=l, pad=0.25,
         nodesep=0.35, ranksep=0.32, dpi=200, bgcolor=white, forcelabels=true,
         label=<<b>{html(title)}</b>>{extra}];
  node [fontname="{FONT}", fontsize=11.5, penwidth=1.4, margin="0.16,0.07"];
  edge [fontname="{FONT}", arrowsize=0.7, penwidth=1.2];
  {text}
}}
"""
    (HERE / f"{name}.dot").write_text(dot, encoding="utf-8")
    subprocess.run([DOT, "-Tpng", "-o", str(HERE / f"{name}.png"), str(HERE / f"{name}.dot")], check=True)


def hierarchy():
    graph("hierarchy", "Hierarchy: one planner (Level 1) and four workers (Level 2)", [
        node("planner", "Planner  (Level 1)", "understands the question and plans the work:\n"
             "standalone question, in scope?, question type,\n1-3 searches, web needed?", "llm", "gpt-oss-120b"),
        node("research", "Research  (Level 2)", "gathers evidence with two tools:\n"
             "search_knowledge_base, search_web", "llm", "gpt-oss-20b"),
        node("summary", "Summary  (Level 2)", "writes the answer from the evidence,\ncites every fact [S1], [S2]",
             "llm", "gpt-oss-20b"),
        node("verifier", "Verifier  (Level 2)", "grounding check in code,\nthen an LLM judge (3 scores)",
             "llm", "code + gpt-oss-120b"),
        node("reflection", "Reflection  (Level 2, background)", "reviews past runs every 14 days\n"
             "or 20 runs; writes lessons", "refl", "gpt-oss-120b"),
        "{rank=same; research; summary; verifier; reflection}",
        edge("planner", "research", "searches to run"),
        edge("planner", "summary", "answer format"),
        edge("planner", "verifier", "standalone question"),
        edge("verifier", "planner", "missing evidence:\nplan again", RED, 'style=dashed, constraint=false'),
        edge("verifier", "summary", "rewrite", RED, 'style=dashed, constraint=false'),
        edge("reflection", "planner", "lessons\n(prompt version)", PURPLE, 'style=dashed, constraint=false'),
    ], extra=", ranksep=0.9")


def planner():
    graph("wf_planner", "Planner agent workflow (planner.py)", [
        start(),
        node("inp", "Receive the question", "personal data already removed by the guard"),
        node("ctx", "Add context", "last 3 turns (short-term memory)\ncurrent lessons (procedural memory)\n"
             "verifier feedback when re-planning"),
        node("llm", "Write the plan", "strict JSON schema", "llm", "gpt-oss-120b"),
        decision("ok", "Model call\nsucceeded?"),
        node("fallback", "Fallback plan", "search the question as asked"),
        node("plan", "Plan", "standalone question, in scope?, question type,\n1-3 searches, web needed?, reason",
             "plain"),
        decision("scope", "About\ngames?"),
        node("oos", "Out of scope", "polite message, run saved", "bad"),
        node("next", "Hand over the plan", "to Recall (first try) or Research (re-plan)", "good"),
        edge("start", "inp"), edge("inp", "ctx"), edge("ctx", "llm"), edge("llm", "ok"),
        edge("ok", "plan", "yes"), edge("ok", "fallback", "no"), edge("fallback", "plan"),
        edge("plan", "scope"), edge("scope", "next", "yes"), edge("scope", "oos", "no"),
    ])


def research():
    graph("wf_research", "Research agent workflow (research.py)", [
        start(),
        node("inp", "Receive the plan", "1-3 searches, web needed?\nverifier feedback when re-planning"),
        node("llm", "Choose the next tool call", "tool loop, at most 4 rounds", "llm", "gpt-oss-20b"),
        decision("tool", "Which\ntool?"),
        node("kb", "search_knowledge_base", "vector + BM25 search fused with RRF\n"
             "confident if best distance <= 0.915", "data"),
        decision("web_ok", "Web\nallowed?"),
        node("web", "search_web (Tavily)", "only if planned or the knowledge\nbase was not confident; max 2 calls",
             "ext"),
        node("back", "Return the result to the model"),
        node("refuse", "Refuse the call", "tell the model the\nknowledge base is confident"),
        decision("searched", "Did the model\nsearch?"),
        node("direct", "Run the planned searches directly", "fallback when the model fails or never searches"),
        node("collect", "Collect sources", "round-robin over searches, unique URLs,\n"
             "at most 6 sources, 1,500 characters each"),
        node("out", "Sources and notes to Summary", "", "good"),
        edge("start", "inp"), edge("inp", "llm"), edge("llm", "tool"),
        edge("tool", "kb", "knowledge base"), edge("tool", "web_ok", "web"),
        edge("web_ok", "web", "yes"), edge("web_ok", "refuse", "no"),
        edge("kb", "back"), edge("web", "back"), edge("refuse", "back"),
        edge("llm", "back", "next round", extra="dir=back, tailport=w, headport=w"),
        edge("tool", "searched", "done"), edge("searched", "collect", "yes"), edge("searched", "direct", "no"),
        edge("direct", "collect"), edge("collect", "out"),
    ])


def summary():
    graph("wf_summary", "Summary agent workflow (summary.py)", [
        start(),
        node("inp", "Receive the evidence", "standalone question, sources, question type,\n"
             "lessons, verifier feedback when rewriting"),
        decision("any", "Any\nsources?"),
        node("abstain", "Abstain", "\"The GameMind database does not contain ...\"\nno model call", "plain"),
        node("fmt", "Pick the answer format", "fact, compare (table), recommendation,\nnews, other"),
        node("llm", "Write the answer", "sources only; cite every fact as [S1], [S2]", "llm", "gpt-oss-20b"),
        node("norm", "Clean the text", "plain hyphens, spaces and brackets"),
        node("out", "Answer to Verifier", "", "good"),
        edge("start", "inp"), edge("inp", "any"), edge("any", "fmt", "yes"), edge("any", "abstain", "no"),
        edge("fmt", "llm"), edge("llm", "norm"), edge("norm", "out"), edge("abstain", "out"),
    ])


def verifier():
    graph("wf_verifier", "Verifier workflow (quality.py + decide step in graph.py)", [
        start(),
        node("inp", "Receive question, answer, sources"),
        node("ground", "Grounding check (code, no LLM)", "every [S#] points to a real source;\n"
             "dates, years, Metacritic scores and developers\nin the answer appear in the cited sources"),
        decision("g_ok", "Grounding\npassed?"),
        decision("abst", "No sources and\nthe answer\nabstains?"),
        node("judge", "LLM judge", "accuracy, relevance, completeness (1-5)\n+ feedback, strict JSON", "llm",
             "gpt-oss-120b"),
        decision("answered", "Judge\nanswered?"),
        decision("pass", "All three\nscores >= 4?"),
        node("approved", "Approved", "answer shown; remembered in the cache", "good"),
        node("target", "Choose the retry", "relevance or completeness < 4: plan again\n"
             "accuracy < 4 only: rewrite"),
        node("rewrite", "Retry: rewrite", "feedback lists the unsupported facts"),
        decision("left", "Retries\nleft?\n(max 2)"),
        node("retry", "Retry", "Summary rewrites, or Planner re-plans,\nwith the verifier's feedback", "bad"),
        node("unconf", "Unconfirmed", "shown with a warning", "bad"),
        edge("start", "inp"), edge("inp", "ground"), edge("ground", "g_ok"),
        edge("g_ok", "abst", "yes"), edge("g_ok", "rewrite", "no"),
        edge("abst", "approved", "yes"), edge("abst", "judge", "no"),
        edge("judge", "answered"), edge("answered", "pass", "yes"), edge("answered", "unconf", "no"),
        edge("pass", "approved", "yes"), edge("pass", "target", "no"),
        edge("target", "left"), edge("rewrite", "left"),
        edge("left", "retry", "yes"), edge("left", "unconf", "no"),
    ])


def reflection():
    graph("wf_reflection", "Reflection agent workflow (reflection.py)", [
        start(),
        node("trig", "After each saved run: is reflection due?", "first after 5 runs, then every 20 new runs\n"
             "or 14 days with new runs; also 'Run reflection now'\nand python reflection.py --if-due"),
        decision("due", "Due and not\nrunning?"),
        node("skip", "Do nothing", "", "plain"),
        node("read", "Read the last 14 days of runs", "SQLite: answers, scores, traces, feedback", "data"),
        node("metrics", "Compute metrics", "approval rate, average scores, grounding failures,\n"
             "cache hits, latency, tokens, thumbs up / down,\nresults per prompt version"),
        decision("runs", "Any\nruns?"),
        node("zero", "Report zeros", "no model call", "plain"),
        node("llm", "Find common mistakes", "up to 3 lessons, strict JSON", "refl", "gpt-oss-120b"),
        node("save", "Save the lessons", "SQLite", "data"),
        decision("changed", "Newest 5\nlessons\nchanged?"),
        node("version", "New prompt version", "Planner and Summary read it\non every new question", "good"),
        node("meta", "Record the time and run count", "next due date is computed from it"),
        edge("start", "trig"), edge("trig", "due"), edge("due", "read", "yes (background)"),
        edge("due", "skip", "no"), edge("read", "metrics"), edge("metrics", "runs"),
        edge("runs", "llm", "yes"), edge("runs", "zero", "no"), edge("llm", "save"), edge("save", "changed"),
        edge("changed", "version", "yes"), edge("changed", "meta", "no"), edge("version", "meta"),
    ])


def components():
    def comp(name, title, detail, kind="code"):
        return node(name, title, detail, kind, shape="component")

    def db(name, title, detail):
        return node(name, title, detail, "data", shape="cylinder")

    dep = 'style=dashed, arrowhead=vee'
    graph("uml_components", "UML component diagram: GameMind AI v2", [
        node("analyst", "Research Analyst", "«actor»", "ui"),
        comp("ui", "Streamlit UI", "app.py", "ui"),
        comp("workflow", "Workflow", "graph.py (LangGraph)"),
        comp("guard", "Guardrails", "guardrails.py"),
        comp("planner", "Planner", "planner.py", "llm"),
        comp("memory", "Memory", "memory.py"),
        comp("research", "Research", "research.py", "llm"),
        comp("summary", "Summary", "summary.py", "llm"),
        comp("verifier", "Verifier", "quality.py", "llm"),
        comp("reflection", "Reflection", "reflection.py", "refl"),
        comp("tools", "Retrieval tools", "tools.py"),
        comp("llmc", "LLM client", "llm.py (retries, trace)"),
        comp("store", "Run store", "db.py"),
        comp("ingest", "Ingest (offline)", "ingest.py"),
        db("chunks", "ChromaDB", "game_chunks"),
        db("episodes", "ChromaDB", "episodes (answer cache)"),
        db("sqlite", "SQLite", "runs, lessons, prompt versions,\nfeedback, meta"),
        node("groq", "Groq API", "«external» gpt-oss-120b, gpt-oss-20b", "ext"),
        node("tavily", "Tavily API", "«external» web search", "ext"),
        node("rawg", "RAWG API", "«external» game data", "ext"),
        "{rank=same; guard; planner; memory; research; summary; verifier; reflection}",
        "guard -> planner -> memory -> research -> summary -> verifier -> reflection [style=invis];",
        "{rank=same; tools; llmc; store; ingest}",
        "{rank=same; chunks; episodes; sqlite; rawg}",
        "{rank=same; groq; tavily}",
        edge("analyst", "ui", "asks questions"),
        edge("ui", "workflow", "run_question()", extra=dep),
        edge("ui", "store", "history, feedback", extra=dep + ", constraint=false"),
        edge("ui", "reflection", "dashboard", extra=dep + ", constraint=false"),
        edge("workflow", "guard", "check_input()", extra=dep),
        edge("workflow", "planner", "make_plan()", extra=dep),
        edge("workflow", "memory", "recall(), remember()", extra=dep),
        edge("workflow", "research", "run_research()", extra=dep),
        edge("workflow", "summary", "write_answer()", extra=dep),
        edge("workflow", "verifier", "check_quality()", extra=dep),
        edge("workflow", "reflection", "maybe_run_reflection()", extra=dep),
        edge("workflow", "store", "save_run()", extra=dep),
        edge("research", "tools", "hybrid_search(), search_web()", extra=dep),
        edge("planner", "llmc", extra=dep), edge("research", "llmc", extra=dep),
        edge("summary", "llmc", extra=dep), edge("verifier", "llmc", extra=dep),
        edge("reflection", "llmc", "get_llm(role)", extra=dep),
        edge("reflection", "store", "runs, lessons", extra=dep),
        edge("memory", "episodes", extra=dep), edge("memory", "store", "lessons", extra=dep),
        edge("tools", "chunks", extra=dep), edge("tools", "tavily", extra=dep),
        edge("store", "sqlite", extra=dep), edge("llmc", "groq", extra=dep),
        edge("ingest", "rawg", extra=dep), edge("ingest", "chunks", "upsert chunks", extra=dep),
    ], extra=", ranksep=0.55, nodesep=0.3")


if __name__ == "__main__":
    for make in (hierarchy, planner, research, summary, verifier, reflection, components):
        make()
        print("rendered", make.__name__)
