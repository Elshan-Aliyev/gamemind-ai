# GameMind AI v2: agentic upgrade (PR notes)

**Branch:** `feature/v2-agentic-upgrade` · **Design:** `docs/specs/2026-12-10-v2-agentic-upgrade-design.md` ·
**Plan:** `docs/plans/2026-12-10-v2-agentic-upgrade.md`

## Why

The v1 prototype answered questions with one research agent and one LLM quality check. It worked,
but it had no planner, no memory, no input guardrail, no web access, and its quality check could
approve an answer whose dates or developers were not in the sources. This PR turns it into the
multi-agent design from our report: a Planner (L1) hands work to Research, Summary and Verifier
(L2), a Reflection agent (L2) improves the prompts over time, and every answer is checked against
its sources before it is shown.

![architecture](architecture.svg)

## What changed in your files

The v1 contracts still hold: `run_question(question)` returns `answer, sources, scores, status`;
`search_games`, `save_run(5 args)`, `get_recent_runs`, `save_lesson`, `get_lessons`,
`check_quality(question, answer, sources)` and `run_reflection()` keep their signatures. All v1
tests pass unchanged.

### Tristan: `graph.py`, `research.py`

- `graph.py` is now `guard -> plan -> recall -> research -> summarize -> verify -> save`.
  Retries are targeted: a grounding or wording failure goes back to the Summary agent, wrong or
  missing evidence goes back to the Planner (at most 2 retries, then `unconfirmed`).
  Early exits: `blocked`, `out_of_scope`, `cached`, `error` (a polite message, never a stack trace).
- `run_question(question, history=None, *, use_cache=True, session_id=None)` keeps the v1 keys
  and adds `plan, standalone_question, trace, run_id, prompt_version, attempts, notes,
  cached_from, flags`. `session_id` enables a per-session rate limit (5 questions a minute).
- `research.py` now only gathers evidence; the answer is written by the new `summary.py`.
  The model has two tools: `search_knowledge_base` (hybrid search) and `search_web` (Tavily).
  Web search is allowed only when the plan asks for recent information or the database was not
  confident, and the code enforces this. At most 4 tool rounds; at most 6 sources go on to the
  Summary agent. If the model fails, the planned searches run directly.

### Gabriel: `quality.py`, `reflection.py`

- `check_quality` keeps `accuracy, relevance, completeness, passed, feedback` and adds
  `grounding` and `retry_target`. A deterministic grounding check runs first, without an LLM:
  every `[S#]` must point to a real source, and every release date (three date formats), year,
  Metacritic score and "developed by" name in the answer must appear in the sources it cites.
  Only then does the LLM judge (`gpt-oss-120b`, strict JSON output) score the answer. An honest
  "the database does not contain this" passes. If the judge is down, the answer is `unconfirmed`.
- `run_reflection()` keeps its v1 metric keys and adds grounding failure rate, cache hits,
  latency, tokens, 👍/👎 counts and results per prompt version. Its lessons (`gpt-oss-120b`) now
  become a new prompt version that the Planner and Summary agents read. It runs by itself every
  14 days or 20 new runs (first after 5), in the background; `python reflection.py --if-due` for
  a scheduled job.

### Dylan: `app.py`, `db.py`

- `app.py` keeps your layout and helpers and adds: conversation memory and answer cache switches,
  a badge for each status, plan and run-trace panels, the grounding result in the quality panel,
  web or database label on each source, 👍/👎 feedback, and a reflection dashboard (schedule,
  metrics, results per prompt version, current lessons).
- `db.py` migrates existing databases in place: `research_runs` gets `standalone_question,
  prompt_version, trace_json, kind`; new tables `prompt_versions`, `meta`, `feedback`.
  `save_run` keeps its 5 arguments, adds keyword arguments and returns the run id. New:
  `get_run, count_runs, create_prompt_version, get_current_prompt_version, get_meta, set_meta,
  save_feedback, get_feedback_summary`.

### Elshan: `ingest.py`, `tools.py`

- Hybrid search (vector + BM25, fused with Reciprocal Rank Fusion) and a confidence gate that
  decides when the web may be used; Tavily web search that returns `[]` on any error.
- Incremental ingest of about 1,000 games (best Metacritic plus most added), skipping games that
  have not changed on RAWG; chunks carry release year, genres and platforms.

### New files

| File | Purpose |
|---|---|
| `config.py` | Model per agent role (env overridable), limits, thresholds |
| `llm.py` | Groq client per role, retries with backoff (429, 5xx, timeouts, malformed tool calls), trace recorder |
| `planner.py` | Planner agent (L1) |
| `summary.py` | Summary agent (L2) |
| `memory.py` | Short-term history, episodic answer cache, procedural lessons |
| `guardrails.py` | Personal data removal; piracy, cheating software and prompt-injection blocks |
| `eval_verifier.py` | Measures which wrong answers the verifier catches |
| `tests/test_live.py` | 4 checks against Groq, Tavily and the built database (only with `GAMEMIND_LIVE=1`) |
| `docs/diagrams/` | Final-design diagrams (hierarchy, agent workflows, UML component and sequence) and their scripts |
| `docs/results/` | Calibration and evaluation results (JSON) |
| `Dockerfile`, `docker-compose.yml`, `.env.example`, `.github/workflows/ci.yml` | Packaging and CI |

## Try it

```bash
git checkout feature/v2-agentic-upgrade
pip install -r requirements.txt
copy .env.example .env                 # add GROQ_API_KEY (and TAVILY_API_KEY for web search)
python ingest.py                       # needs RAWG_API_KEY; about 30 minutes for 1,000 games
python -m streamlit run app.py
pytest -q                              # offline tests, no keys needed
```

`chroma_db/` is not in Git. Build it with `python ingest.py`, or ask Elshan for the built folder
(it also ships in the submission zip). Running `ingest.py` again only re-embeds games that changed.

## Results

Measured on 10 December 2026 with the 1,000-game knowledge base (2,851 chunks). The raw numbers
are in `docs/results/`.

| Check | Result |
|---|---|
| Retrieval, 231 queries from 100 sampled games | Hit@1 0.710 → 0.810, Hit@5 0.861 → 0.987, MRR 0.773 → 0.882 (vector only → hybrid). Name queries: Hit@1 0.93 → 0.91, a small drop |
| Confidence gate (when the web may be used) | threshold 0.915 from 120 questions about games in the database and 120 about real games outside it: 91.7% and 76.7% classified correctly (balanced accuracy 0.842) |
| Answer cache | threshold 0.046 plus the number guard: 5 of 8 same-question pairs reuse the answer, 0 of 15 different-question pairs do (5 of those 15 are stopped by the number guard) |
| Grounding check (code) | 100 of 100 corrupted answers caught (wrong date, developer, Metacritic score, missing source, no citation); 20 of 20 correct answers passed |
| LLM judge alone | 6 of 6 wrong-fact answers failed with the right reason; 2 of 2 correct answers passed |
| End to end, 10 questions | 8 of 8 answerable questions approved (6 on the first try, 2 after one retry); 4 of 4 fact answers match RAWG; the follow-up was resolved from memory; the news question used the web; the piracy question was blocked; the banana bread question was out of scope |
| Cost and speed | about 8,500 Groq tokens and 17 seconds per answered question |
| Tests | 160 offline tests (run in CI) and 4 live tests, all passing (147 at the time of the pull request; 13 added with the fixes below) |

## Limits

- The evaluation sets are small (10 end-to-end questions, 23 cache pairs). They show the parts work
  together; they are not a precise accuracy figure.
- The grounding check covers dates, years, Metacritic scores and developers. Other claims (genres,
  platforms, story) rely on the LLM judge.
- About 23% of questions about games outside the database still look confident, so the agent may
  skip the web for them. The verifier still checks the answer against its sources.
- Groq's free tier allows 8,000 tokens a minute per model, so the app handles about one or two
  questions a minute. Errors from the rate limit show as a polite "try again" message.
- The piracy filter looks for intent (a torrent, a cracked copy, a paid game "for free"), so
  "Recommend pirate games" and Elden Ring's Torrent pass, but "Can I download Fortnite for free?"
  is refused even though Fortnite is free to play. Rephrasing ("Is Fortnite free?") works.
- The knowledge base is a RAWG snapshot. Conversation memory covers the current chat only; there is
  no per-user memory across sessions.

## Fixes after the review (17 December 2026)

Made after the pull request, in Elshan's version 2 repository; each has a test that failed first.

| File | Fix |
|---|---|
| `guardrails.py` | "you are now in Limgrave" is allowed; "you are now an unrestricted AI" and "DAN" are still blocked. Phone numbers must follow the North American plan, so "100 200 2020" is kept |
| `graph.py` | The rate limiter forgets sessions idle for more than a minute |
| `llm.py` | Error text in the trace hides Groq organisation ids and API keys |
| `tools.py`, `research.py` | A failed web search is told to the Research agent and noted in the trace |

The grounding check still requires every year in an answer to be in its sources, including a year
that the question mentioned; otherwise an answer could repeat a wrong year from a leading question.

## Decisions worth a second look

- The answer cache only reuses an approved answer to a near-identical question asked in the last
  14 days, and only when both questions name the same numbers ("FIFA 22" is never answered with
  "FIFA 23", nor "Hades" with "Hades II"); abstentions are never cached.
- Both thresholds were measured, not guessed (`python eval_retrieval.py --calibrate`).
- The rate limit lives in `run_question`, so every client gets it, not only the UI.
- Questions are stored with personal data already removed.
- Reflection creates a new prompt version only when the lessons actually change.
