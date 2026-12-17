"""Central settings for GameMind AI.

Every agent gets its model from here, so one place documents (and the
environment can override) which LLM each agent uses:

    GAMEMIND_MODEL_PLANNER=openai/gpt-oss-20b  python -m streamlit run app.py
"""
import os

# Model per agent. 120B where reasoning quality matters most (planning,
# judging, finding patterns across runs); 20B where the work is mostly
# reading and writing from evidence. Using two models also spreads the
# Groq free-tier limits, which are counted per model (8,000 tokens/min).
MODELS = {
    "planner": "openai/gpt-oss-120b",
    "research": "openai/gpt-oss-20b",
    "summary": "openai/gpt-oss-20b",
    "verifier": "openai/gpt-oss-120b",
    "reflection": "openai/gpt-oss-120b",
}


# gpt-oss reasoning effort per role: "low" where the task is mostly reading
# and routing (fewer tokens under the free-tier limits), "medium" where
# judgement matters.
REASONING_EFFORT = {
    "planner": "low",
    "research": "low",
    "summary": "medium",
    "verifier": "medium",
    "reflection": "medium",
}


def model_for(role: str) -> str:
    """Model for an agent role, overridable with GAMEMIND_MODEL_<ROLE>."""
    return os.environ.get(f"GAMEMIND_MODEL_{role.upper()}") or MODELS[role]


# Workflow
MAX_RETRIES = 2            # answer attempts = 1 + MAX_RETRIES
TOP_K = 5                  # games returned per knowledge-base search
MAX_TOOL_ROUNDS = 4        # research agent tool-calling rounds
LLM_TIMEOUT_S = 60         # per LLM request
MAX_INPUT_CHARS = 2000     # longest question accepted

# Memory
HISTORY_TURNS = 3          # short-term memory: turns passed to the planner
CACHE_MAX_AGE_DAYS = 14    # episodic cache: only reuse fresh answers
# Squared L2 distance between (normalised) question embeddings below which two
# questions count as the same question. Calibrated by eval_retrieval.py --calibrate
# (docs/results/calibration.json): half the closest different-question pair the
# number guard does not catch ("...Stardew Valley on?" / "...not on?", 0.092).
# Result: 5 of 8 same-question pairs reuse the answer, 0 of 15 different pairs do.
CACHE_MAX_DISTANCE = 0.046

# Retrieval
# Best vector distance above which the knowledge base is "not confident".
# Calibrated by eval_retrieval.py --calibrate (docs/results/calibration.json):
# 120 questions about games in the knowledge base (median 0.669) against 120 about
# real games outside it (median 1.096). 0.915 gives the best balanced accuracy, 0.842
# (91.7% of inside questions marked confident, 76.7% of outside ones marked not).
KB_LOW_CONFIDENCE_DISTANCE = 0.915
RRF_K = 60                 # reciprocal rank fusion constant
MAX_SOURCES = 6            # sources passed to the summary and verifier
SOURCE_TEXT_LIMIT = 1500   # characters kept per source
SNIPPET_CHARS = 400        # characters per result shown to the research agent
MAX_WEB_CALLS = 2          # Tavily searches per run

# Reflection schedule
REFLECTION_EVERY_DAYS = 14
REFLECTION_EVERY_RUNS = 20
REFLECTION_MIN_RUNS = 5    # first reflection only after this many runs
REFLECTION_LESSONS_IN_PROMPT = 5

# Streamlit
RATE_LIMIT_PER_MINUTE = 5  # questions per browser session
