"""Mood engine: appraise what the human says, move the five controllers,
let them decay back to Zoe's personality baseline (a slow synth envelope),
and decide a response policy (speak / boundary / terse / silent).

Everything here is transparent: the policy and the reason are always returned,
so the host app can show "Zoe is choosing not to respond" instead of faking.
"""
from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass, field

from .score import CONTROLS


def _require_finite(v: float | int, label: str = "mood value") -> float:
    if isinstance(v, bool):
        raise ValueError(f"{label} must be numeric, got bool")
    try:
        fv = float(v)
    except OverflowError as exc:
        raise ValueError(f"non-finite {label}: {v!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"non-finite {label}: {v!r}")
    return fv

DEFAULT_BASELINE = {"excitement": 45, "boredom": 12, "warmth": 80, "amusement": 40, "irritation": 0}
DEFAULT_INTERESTS = ("philosoph", "ethic", "conscious", "midi", "synth", "music", "moral", "mind",
                     "language", "atari", "universe", "math", "poem", "poetry")

_INSULT = r"(stupid|idiot\w*|moron\w*|dumb|useless|worthless|pathetic|garbage|trash|loser|braindead|clown)"
ABSOLUTE_RUDE = re.compile(
    r"\b(shut\s*up|stfu|hate\s+you|screw\s+you|f+u+c+k+\s*(you|off)|go\s+to\s+hell|piss\s+off|nobody\s+asked)\b", re.I)
DIRECTED_RUDE = re.compile(
    rf"\b(you('?re| are|r)?|ur|zoe(,)?( is| you'?re)?)\s+(so\s+|such\s+an?\s+|an?\s+|really\s+|fucking\s+|f\*+ing\s+)*{_INSULT}\b", re.I)
INSULT_ONLY = re.compile(rf"\b{_INSULT}\b", re.I)
APOLOGY = re.compile(r"\b(sorry|apologi[sz]e|my bad|didn'?t mean|i was rude|forgive me)\b", re.I)
KIND = re.compile(r"\b(thanks?|thank you|please|appreciate|love (it|that|you)|you'?re (great|awesome|amazing|kind|the best))\b", re.I)
FUN = re.compile(r"(\b(ha){2,}h?\b|\blol\b|\blmao\b|\brofl\b|\bjoke\b|\bfunny\b|\bpun\b|\U0001F602|\U0001F923|\U0001F606)", re.I)
HYPE = re.compile(r"\b(wow|amazing|awesome|incredible|guess what|it works|finally|breakthrough|discovered|holy|no way|insane|let'?s go)\b", re.I)
FLAT = re.compile(r"^\s*(ok(ay)?|k|sure|fine|whatever|yeah|yep|meh|idk|cool|hm+)\s*[.!]?\s*$", re.I)

BOUNDARY_LINES = (
    "I'm happy to keep going. Just not like that.",
    "Let's keep it kind. I'm still here when you are.",
    "I'd rather not be spoken to that way. What do you actually need?",
)


@dataclass
class Appraisal:
    rude: bool = False
    apology: bool = False
    deltas: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


class Mood:
    def __init__(self, baseline: dict | None = None, interests=DEFAULT_INTERESTS,
                 decay: float = 0.3, tolerance: int = 3):
        self.baseline = {k: _require_finite(v, f"baseline[{k}]") for k, v in {**DEFAULT_BASELINE, **(baseline or {})}.items()}
        self.state = dict(self.baseline)
        self.decay_rate = _require_finite(decay, "decay")
        if not (0.0 <= self.decay_rate <= 1.0):
            raise ValueError(f"decay must be in [0.0, 1.0], got {decay!r}")
        if isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Integral) or int(tolerance) < 1:
            raise ValueError(f"tolerance must be an integer >= 1, got {tolerance!r}")
        self.tolerance = int(tolerance)
        self.interests = [re.compile(r"\b" + re.escape(w), re.I) for w in interests]
        self.strikes = 0
        self.history: list[set] = []
        self.boundary_i = 0

    # -- envelope ---------------------------------------------------------
    def decay(self, steps: float = 1.0) -> None:
        fs = _require_finite(steps, "decay steps")
        if fs < 0.0:
            raise ValueError(f"decay steps must be >= 0, got {steps!r}")
        f = 1 - (1 - self.decay_rate) ** fs
        for k in CONTROLS:
            self.state[k] += (self.baseline[k] - self.state[k]) * f

    def bump(self, k: str, d: float) -> None:
        fd = _require_finite(d, f"delta for {k}")
        self.state[k] = float(min(127.0, max(0.0, self.state[k] + fd)))

    def set(self, k: str, v: float) -> None:
        fv = _require_finite(v, f"value for {k}")
        self.state[k] = float(min(127.0, max(0.0, fv)))

    # -- appraisal --------------------------------------------------------
    def hear(self, text: str) -> Appraisal:
        self.decay()
        ap = Appraisal()
        d = {k: 0.0 for k in CONTROLS}
        words = set(re.findall(r"[\w']+", text.lower()))

        if ABSOLUTE_RUDE.search(text) or DIRECTED_RUDE.search(text) or (INSULT_ONLY.search(text) and len(words) <= 3):
            ap.rude = True
            self.strikes += 1
            d["irritation"] += 55; d["warmth"] -= 30; d["amusement"] -= 25; d["excitement"] -= 15
            ap.notes.append(f"rude (strike {self.strikes}/{self.tolerance})")
        if APOLOGY.search(text):
            ap.apology = True
            self.strikes = max(0, self.strikes - 2)
            d["irritation"] -= 60; d["warmth"] += 15
            ap.notes.append("apology accepted")
        if KIND.search(text) and not ap.rude:
            d["warmth"] += 12; d["irritation"] -= 10
            ap.notes.append("kind")
        if FUN.search(text) and not ap.rude:
            d["amusement"] += 45; d["boredom"] -= 20
            ap.notes.append("funny")
        bangs = min(text.count("!"), 4)
        hype = len(HYPE.findall(text))
        interest = sum(bool(p.search(text)) for p in self.interests)
        if not ap.rude:
            d["excitement"] += 8 * bangs + 22 * hype + 18 * interest
            if hype or interest:
                d["boredom"] -= 25
                ap.notes.append("interesting" if interest else "hype")
        if FLAT.match(text):
            d["boredom"] += 18; d["excitement"] -= 8
            ap.notes.append("flat")
        for prev in self.history[-4:]:
            if words and prev and len(words & prev) / len(words | prev) > 0.7:
                d["boredom"] += 30; d["excitement"] -= 10
                ap.notes.append("repetitive")
                break
        if len(words) > 25:
            d["boredom"] -= 10
        if text.isupper() and len(text) > 8:
            d["irritation" if ap.rude else "excitement"] += 15
        self.history.append(words)
        for k, v in d.items():
            self.bump(k, v)
        ap.deltas = d
        return ap

    # -- policy -----------------------------------------------------------
    def policy(self) -> tuple[str, str]:
        irr = self.state["irritation"]
        if self.strikes >= self.tolerance and irr >= 55:
            return "silent", "choosing not to respond to repeated rudeness"
        if self.strikes >= 2 and irr >= 45:
            return "terse", "short replies while being spoken to rudely"
        if self.strikes >= 1 and irr >= 50:
            return "boundary", "setting a calm boundary"
        return "speak", ""

    def boundary_line(self) -> str:
        line = BOUNDARY_LINES[self.boundary_i % len(BOUNDARY_LINES)]
        self.boundary_i += 1
        return line

    # -- persistence (for per-turn CLI use) --------------------------------
    def to_dict(self) -> dict:
        return {"state": self.state, "baseline": self.baseline, "strikes": self.strikes,
                "history": [sorted(h) for h in self.history[-6:]], "boundary_i": self.boundary_i}

    def load_dict(self, d: dict) -> None:
        if not isinstance(d, dict):
            raise ValueError(f"mood state must be a JSON object, got {type(d).__name__}")
        raw_state = d.get("state", {})
        if not isinstance(raw_state, dict):
            raise ValueError(f"mood 'state' must be a JSON object, got {type(raw_state).__name__}")
        parsed_state = {}
        for k, v in raw_state.items():
            if not isinstance(k, str):
                raise ValueError(f"mood state key must be a string, got {k!r}")
            parsed_state[k] = _require_finite(v, f"state[{k}]")
        raw_strikes = d.get("strikes", 0)
        if isinstance(raw_strikes, bool) or not isinstance(raw_strikes, numbers.Integral) or int(raw_strikes) < 0:
            raise ValueError(f"mood 'strikes' must be a non-negative integer, got {raw_strikes!r}")
        raw_boundary_i = d.get("boundary_i", 0)
        if isinstance(raw_boundary_i, bool) or not isinstance(raw_boundary_i, numbers.Integral) or int(raw_boundary_i) < 0:
            raise ValueError(f"mood 'boundary_i' must be a non-negative integer, got {raw_boundary_i!r}")
        raw_history = d.get("history", [])
        if not isinstance(raw_history, (list, tuple)):
            raise ValueError(f"mood 'history' must be a list, got {type(raw_history).__name__}")
        parsed_history: list[set] = []
        for h in raw_history:
            if not isinstance(h, (list, tuple, set, frozenset)):
                raise ValueError(f"mood 'history' entry must be a list or set, got {type(h).__name__}")
            parsed_history.append(set(h))
        self.state.update(parsed_state)
        self.strikes = int(raw_strikes)
        self.history = parsed_history
        self.boundary_i = int(raw_boundary_i)
