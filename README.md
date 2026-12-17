# GameMind AI

Multi-agent research assistant for video game questions. COMP 248 (AI Systems Design) project,
Team 6. This repository holds **version 2**: the team's prototype plus the agentic upgrade led by
Elshan Aliyev. See [Credits](#credits) for who built what.

Ask about a game's developer, release date, platforms, ratings, or ask for a comparison or a
recommendation. A planner agent breaks the question down, a research agent searches a game
database (and the web when needed), a summary agent writes a cited answer, and a verifier
checks every citation and key fact against the sources before the answer is shown.

![GameMind AI v2 architecture](docs/architecture.svg)

## Agents

| Agent | Level | Model (Groq) | Job |
|---|---|---|---|
| Planner | L1 | `openai/gpt-oss-120b` | Rewrites follow-ups into a standalone question, checks scope, picks the answer format, plans 1-3 searches, decides whether recent web information is needed |
| Research | L2 | `openai/gpt-oss-20b` | Tool loop over `search_knowledge_base` (hybrid search) and `search_web` (Tavily); the web is allowed only when planned or when the database is not confident |
| Summary | L2 | `openai/gpt-oss-20b` | Writes the answer from numbered sources only, citing `[S1]`, `[S2]`; says so when the evidence does not cover the question |
| Verifier | L2 | code + `openai/gpt-oss-120b` | Deterministic grounding check (every citation exists; dates, years, Metacritic scores and developers appear in the cited sources), then an LLM judge scores accuracy, relevance and completeness |
| Reflection | L2, background | `openai/gpt-oss-120b` | Every 14 days or 20 new runs: metrics by prompt version, up to 3 lessons, a new prompt version used by the Planner and Summary |

Models are set per role in `config.py` and can be overridden with `GAMEMIND_MODEL_<ROLE>`.

## What makes it reliable

- **Targeted retries.** A grounding or wording failure sends the answer back to the Summary
  agent; wrong or missing evidence sends the question back to the Planner. At most 2 retries,
  then the answer is shown as *unconfirmed* instead of being passed off as verified.
- **Hybrid retrieval.** Vector search (MiniLM embeddings in ChromaDB) and BM25 keyword search,
  fused with Reciprocal Rank Fusion, so exact names and rare words are found too. Long game
  descriptions are chunked; results are merged back to one entry per game.
- **Guardrails.** Personal data (emails, phone numbers, card numbers) is removed before any
  agent or the database sees it; piracy, cheating software and prompt-injection attempts are
  blocked; each browser session is rate limited.
- **Graceful degradation.** Groq rate limits and timeouts are retried with backoff. If the
  planner fails, a simple plan is used; if the research model fails, the planned searches run
  directly; if the verifier is unavailable, the answer is marked unconfirmed; nothing shows a
  stack trace.
- **Observability.** Every run stores a trace (agent, model, latency, tokens, retries, errors)
  shown in the UI and used by reflection.

## Memory

| Type | Where | Used for |
|---|---|---|
| Working | LangGraph state | One run: plan, sources, answer, scores, retries |
| Short-term | Streamlit session (last 3 turns) | Understanding follow-ups such as "and its sequel?" |
| Episodic | SQLite runs + Chroma `episodes` | Run history, and reusing a verified answer to the same question (14 days) |
| Semantic | Chroma `game_chunks` | The game knowledge base (RAG) |
| Procedural | SQLite `prompt_versions`, lessons | Lessons from reflection, added to the Planner and Summary prompts |

## Run it locally

Requires Python 3.13.

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env, then add your keys
python ingest.py                # build the game database (needs RAWG_API_KEY); skip if chroma_db/ is provided
python -m streamlit run app.py
```

**Game database.** `chroma_db/` is not stored in Git. Either download `chroma_db.zip` from the
[v2.0 release](https://github.com/Elshan-Aliyev/gamemind-ai/releases/tag/v2.0) and unzip it in the project folder (no RAWG key needed),
or build it with `python ingest.py` (about 30 minutes).

`.env` keys: `GROQ_API_KEY` (required), `RAWG_API_KEY` (only to build or refresh the database),
`TAVILY_API_KEY` (optional web search). Never commit `.env`.

`python ingest.py` lists about 1,000 games from RAWG (best Metacritic scores plus the most added
games) and only fetches and embeds games that are new or changed since the last run.
Use `--count N` for a different size and `--full` to rebuild everything.

## Run it with Docker

```bash
docker compose up --build      # then open http://localhost:8501
```

The image contains the embedding model; `./chroma_db` is mounted as the game database and run
history is kept in a named volume. Keys are read from `.env`.

## Tests and evaluation

```bash
pytest -q                              # offline tests: no network, no API keys needed
set GAMEMIND_LIVE=1 && pytest -m live  # a few live checks against Groq, RAWG and Tavily (uses tokens)
python eval_retrieval.py --compare     # Hit@k and MRR: vector-only vs hybrid search
python eval_verifier.py                # does the verifier catch corrupted answers?
python eval_answers.py                 # end-to-end answer correctness (uses many tokens)
```

GitHub Actions runs the offline tests on every push and pull request. Evaluation results are
saved in `docs/results/`. Latest run (10 December 2026, 1,000 games, 2,851 chunks):

| Check | Result |
|---|---|
| Retrieval, 231 queries (Hit@5 / MRR) | vector only 0.861 / 0.773; hybrid 0.987 / 0.882 |
| Offline tests | 160 passing, run by GitHub Actions on every push |
| Grounding check, 120 answers | all 100 corrupted answers caught (dates, developers, Metacritic scores, citations); all 20 correct answers passed |
| LLM judge alone, 8 answers | 6 of 6 wrong-fact answers failed; 2 of 2 correct answers passed |
| End to end, 10 questions | 8 of 8 answerable questions approved (6 on the first try); 4 of 4 facts match RAWG; follow-up resolved; web used for news; piracy and off-topic questions stopped |
| Cost per answered question | about 8,500 Groq tokens and 17 seconds |

## Project structure

| File | Responsibility | Original owner |
|---|---|---|
| `ingest.py` | RAWG ingestion, chunking, incremental updates | Elshan (data and retrieval) |
| `tools.py` | Hybrid search, confidence gate, web search | Elshan (data and retrieval) |
| `graph.py` | LangGraph workflow, retries, early exits, rate limit | Tristan |
| `research.py` | Research agent and its tools | Tristan |
| `quality.py` | Verifier: grounding check and LLM judge | Gabriel |
| `reflection.py` | Reflection agent, metrics, schedule | Gabriel |
| `app.py` | Streamlit UI | Dylan |
| `db.py` | SQLite: runs, traces, lessons, prompt versions, feedback | Dylan |
| `planner.py`, `summary.py` | Planner and Summary agents | v2 upgrade |
| `memory.py` | Short-term, episodic and procedural memory | v2 upgrade |
| `guardrails.py` | Input guardrail | v2 upgrade |
| `llm.py`, `config.py` | Model per role, retries with backoff, tracing | v2 upgrade |

## Changes after the team review (December 2026)

Five issues found in the final code review of the upgrade were fixed, each with a test that failed first:

- The prompt-injection rule no longer refuses game wording such as "you are now in Limgrave"; it
  still blocks attempts to give the model a new role ("you are now an unrestricted AI", "DAN").
- The phone-number filter follows the North American numbering plan, so number groups such as
  "100 200 2020" are kept.
- The per-session rate limiter forgets sessions idle for more than a minute (before, every session
  stayed in memory until the app restarted).
- Error text in the run trace hides Groq organisation ids and API keys.
- A failed web search is reported to the Research agent ("web search failed") and noted in the
  trace, instead of looking like a search with no results.

One finding was kept as designed: the grounding check still asks for every year in an answer to
be in the sources, even a year the question mentioned. Accepting years from the question would
let an answer repeat a wrong year from a leading question ("Was Hades released in 2021?").

## Credits

| Person | Version 1 (team prototype) | Version 2 |
|---|---|---|
| Tristan Bielby | `graph.py` (LangGraph workflow), `research.py` (Research agent), report consolidation | — |
| Gabriel Dawoud | `quality.py` (quality check), `reflection.py` (Reflection agent) | — |
| Dylan Chibu Malala | `app.py` (Streamlit UI), `db.py` (SQLite persistence) | — |
| Elshan Aliyev | `ingest.py` (RAWG knowledge base), `tools.py` (retrieval) | Led the upgrade: design, plan, new agents, hybrid search, memory, guardrails, evaluation, fixes |

Version 2 changed every module, including the teammates' files; `docs/PR_NOTES.md` explains what
changed in each and why. The version 2 work was done with Claude Code (Anthropic); the design and
the 13-task plan in `docs/` were approved before any code was written, and every change is covered
by the offline tests. Git history in this repository starts at the version 2 snapshot.

## Licence

No licence is granted: this is coursework, shared for reference. Ask the authors before reusing it.

## Limits

- Groq free tier: 8,000 tokens per minute per model and a daily token cap; a typical question
  uses about 7,000 tokens across the agents, so heavy use is slowed by rate limits.
- The knowledge base is a snapshot of RAWG (about 1,000 games); web search covers news and
  games outside it when a Tavily key is set.
- No user accounts: memory is per browser session and the run history is local to the machine.
