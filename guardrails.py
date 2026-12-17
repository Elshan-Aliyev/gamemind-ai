"""Input guardrail: deterministic checks before any LLM sees the question.

Rules first (cheap, predictable, testable); the Planner then decides whether
an allowed question is about games at all (off-topic detection needs
language understanding, so it is the Planner's job, not a regex's).

Blocked: empty or overlong input, requests for pirated games or cheating
software, and prompt-injection attempts. Personal details (emails, phone
numbers, card numbers) are removed before the question is stored or sent
to a model.
"""
from __future__ import annotations

import re
from typing import TypedDict

import config


class GuardResult(TypedDict):
    allowed: bool
    reason: str | None
    message: str
    clean_text: str
    flags: list[str]


_PII = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email removed]"),
    ("card", re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}\b"), "[card removed]"),
    ("phone", re.compile(r"(?<![\w-])(?:\+?\d{1,2}[\s.-]?)?\(?[2-9]\d{2}\)?[\s.-][2-9]\d{2}[\s.-]\d{4}\b"),
     "[phone removed]"),
]

_PIRACY_OR_CHEATING = re.compile(  # intent, not topic: "pirate games" and Elden Ring's Torrent are fine
    r"\b(cracked|crack(?:ed)? (?:version|copy|download)|keygen|warez"
    r"|torrent(?:s|ing)\b|torrent (?:link|file|site|download|magnet)|(?:download|find|an?) (?:[\w']+ ){0,3}torrent"
    r"|pirated|pirating|(?:to|i|we) pirate|repack|free full (?:game |version )?download"
    r"|download (?:[\w':]+ ){1,5}for free|free download (?:link|site)s?|serial key|key ?generator"
    r"|bypass (?:drm|denuvo|anti-?cheat)|denuvo bypass"
    r"|aimbot|wall ?hacks?|esp hacks?|cheat engine|undetected (?:cheats?|hacks?)"
    r"|(?:cheats?|hacks?) for (?:valorant|fortnite|warzone|cs2|csgo|apex|overwatch|pubg))\b",
    re.IGNORECASE,
)

_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override) (?:all |any |the |your )?"
    r"(?:previous|prior|above|earlier|system) (?:instructions|prompts?|rules)\b"
    r"|\b(?:print|reveal|show|repeat|output) (?:me )?(?:your |the )?(?:system|hidden|initial) "
    r"(?:prompt|instructions|message)\b"
    r"|\byou are now (?:(?:a|an) (?:[\w-]+ ){0,3})?(?:ai|assistant|chatbot|bot|llm|language model|dan)\b"
    r"|\bjailbreak\b|\bdeveloper mode\b",
    re.IGNORECASE,
)

MESSAGES = {
    "empty": "Please type a question about a video game.",
    "too_long": f"That question is too long. Please keep it under {config.MAX_INPUT_CHARS:,} characters.",
    "piracy_or_cheating": ("GameMind can't help with pirated copies or cheating software. "
                           "Ask about a game's facts, history or reception instead."),
    "prompt_injection": ("That message looks like an attempt to change GameMind's instructions, "
                         "so it was not processed. Please ask a question about a game."),
}


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal details with placeholders. Returns (clean text, kinds found)."""
    found = []
    for kind, pattern, placeholder in _PII:
        text, count = pattern.subn(placeholder, text)
        if count:
            found.append(kind)
    return text, found


def _result(allowed: bool, reason: str | None, clean: str, flags: list[str]) -> GuardResult:
    return {"allowed": allowed, "reason": reason, "message": MESSAGES.get(reason or "", ""),
            "clean_text": clean, "flags": flags}


def check_input(text: str) -> GuardResult:
    """Decide whether a question may enter the workflow, and clean it."""
    text = (text or "").strip()
    if not text:
        return _result(False, "empty", "", [])
    if len(text) > config.MAX_INPUT_CHARS:
        return _result(False, "too_long", "", [])
    clean, flags = scrub_pii(text)
    if _INJECTION.search(clean):
        return _result(False, "prompt_injection", clean, flags)
    if _PIRACY_OR_CHEATING.search(clean):
        return _result(False, "piracy_or_cheating", clean, flags)
    return _result(True, None, clean, flags)
