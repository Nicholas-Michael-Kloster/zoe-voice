"""ZoeScore - a tiny MIDI-like event language for expressive speech.

Markup example::

    [cc excitement=110 warmth=90] Oh, that's brilliant! [laugh 80]
    [rest 400] [boredom=100] Anyway. [sigh] Where were we?

Events
  Say(text)            - a spoken phrase (like a MIDI note carrying lyrics)
  Sing(text, note, beats, bpm) - a sung phrase at a MIDI pitch & tempo
  CC(name, value)      - controller change, 0..127 (like MIDI CC 20-24)
  Vocal(name, vel)     - non-verbal "drum hit": breath gasp sigh hmm chuckle laugh
  Rest(ms, reason)     - deliberate silence
"""
from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass

MAX_REST_MS = 600_000
MAX_SING_BEATS = 1000.0
MAX_SING_DURATION_S = 600.0

CONTROLS = ("excitement", "boredom", "warmth", "amusement", "irritation")
SHORT = {"excitement": "EXC", "boredom": "BOR", "warmth": "WRM", "amusement": "AMU", "irritation": "IRR"}
ALIASES = {
    "exc": "excitement", "excited": "excitement", "excite": "excitement",
    "bor": "boredom", "bored": "boredom",
    "wrm": "warmth", "warm": "warmth",
    "amu": "amusement", "amused": "amusement", "fun": "amusement",
    "irr": "irritation", "irritated": "irritation", "annoyed": "irritation",
    "laughs": "laugh", "sighs": "sigh", "chuckles": "chuckle", "hm": "hmm", "gasps": "gasp",
    "inhale": "breath", "breathe": "breath",
}
CC_NUMBERS = {"excitement": 20, "boredom": 21, "warmth": 22, "amusement": 23, "irritation": 24}
VOCALS = ("breath", "gasp", "sigh", "hmm", "chuckle", "laugh")
# General-MIDI-drum-ish note numbers on channel 10
VOCAL_NOTES = {"breath": 36, "gasp": 37, "sigh": 38, "hmm": 40, "chuckle": 42, "laugh": 46}


@dataclass
class Say:
    text: str


@dataclass
class CC:
    name: str
    value: int

    def __post_init__(self) -> None:
        _require_finite(self.value, "CC.value")


@dataclass
class Vocal:
    name: str
    intensity: int = 90

    def __post_init__(self) -> None:
        _require_finite(self.intensity, "Vocal.intensity")


@dataclass
class Rest:
    ms: int
    reason: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.ms, bool) or not isinstance(self.ms, numbers.Integral):
            raise ValueError(f"Rest.ms must be an integer, got {self.ms!r}")
        ms_i = int(self.ms)
        if ms_i < 0 or ms_i > MAX_REST_MS:
            raise ValueError(f"Rest.ms must be in [0, {MAX_REST_MS}], got {self.ms!r}")


@dataclass
class Sing:
    text: str
    note: int = 64
    beats: float = 1.0
    bpm: float = 104.0

    def __post_init__(self) -> None:
        note_v = _require_finite(self.note, "Sing.note")
        if note_v < 0.0 or note_v > 127.0:
            raise ValueError(f"Sing.note must be in [0, 127], got {self.note!r}")
        beats_v = _require_finite(self.beats, "Sing.beats")
        if beats_v <= 0.0 or beats_v > MAX_SING_BEATS:
            raise ValueError(f"Sing.beats must be in (0, {MAX_SING_BEATS}], got {self.beats!r}")
        bpm_v = _require_finite(self.bpm, "Sing.bpm")
        if bpm_v <= 0.0:
            raise ValueError(f"Sing.bpm must be > 0, got {self.bpm!r}")
        dur_s = beats_v * 60.0 / bpm_v
        if not math.isfinite(dur_s) or dur_s > MAX_SING_DURATION_S:
            raise ValueError(
                f"Sing duration ({dur_s:.2f}s) exceeds max {MAX_SING_DURATION_S:.0f}s "
                f"(beats={self.beats!r}, bpm={self.bpm!r})"
            )


Event = Say | CC | Vocal | Rest | Sing

TAG = re.compile(r"\[([^\[\]]+)\]")
TOKEN_RE = re.compile(r"\\([\\\[\]])|\[((?:\\[\\\[\]]|[^\\\[\]]|\\(?![\\\[\]]))+)\]")
ESC_RE = re.compile(r"\\([\\\[\]])")


def _escape_markup(s: str) -> str:
    return s.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _unescape_markup(s: str) -> str:
    return ESC_RE.sub(r"\1", s)


# Plain-text cues an LLM tends to write, turned into vocal events.
SUBS = [
    (re.compile(r"\*\s*(laughs?|laughing)\s*\*|\b(?:ha){2,}h?\b|\blol\b|\blmao\b", re.I), "[laugh]"),
    (re.compile(r"\*\s*(chuckles?|giggles?)\s*\*|\bheh(?:eh)*\b", re.I), "[chuckle]"),
    (re.compile(r"\*\s*sighs?\s*\*|\bsigh\.{0,3}(?=\s|$)", re.I), "[sigh]"),
    (re.compile(r"\*\s*gasps?\s*\*", re.I), "[gasp]"),
    (re.compile(r"\*\s*(breathes|inhales)\s*\*", re.I), "[breath]"),
    (re.compile(r"\b[hu]?m{2,}\b[.,\u2026]*|\bhm+\b[.,\u2026]*", re.I), "[hmm]"),
]


def _require_finite(v: float | int, label: str = "value") -> float:
    if isinstance(v, bool):
        raise ValueError(f"{label} must be numeric, got bool")
    try:
        fv = float(v)
    except OverflowError as exc:
        raise ValueError(f"non-finite {label}: {v!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"non-finite {label}: {v!r}")
    return fv


def _parse_finite(raw: str, label: str = "value") -> float:
    try:
        fv = float(raw)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {label}: {raw!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"non-finite {label}: {raw!r}")
    return fv


def clamp(v: float) -> int:
    fv = _require_finite(v, "ZoeScore value")
    return int(max(0, min(127, round(fv))))


def canonical(name: str) -> str:
    n = name.lower().strip()
    return ALIASES.get(n, n)


def parse(markup: str, subs: bool = True) -> list[Event]:
    events: list[Event] = []
    pos = 0
    for m in TOKEN_RE.finditer(markup):
        if m.group(2) is not None:
            _text(events, markup[pos:m.start()], subs)
            events.extend(_tag(m.group(2)))
            pos = m.end()
    _text(events, markup[pos:], subs)
    return events


def _text(events: list, seg: str, subs: bool) -> None:
    if subs:
        for pat, rep in SUBS:
            seg = pat.sub(f" {rep} ", seg)
        if any(m.group(2) is not None for m in TOKEN_RE.finditer(seg)):
            events.extend(parse(seg, subs=False))
            return
    t = " ".join(_unescape_markup(seg).split())
    if re.search(r"\w", t):
        events.append(Say(t))


def _split_sing_tokens(body: str) -> list[tuple[str, bool]]:
    """Tokenize [sing ...] preserving double-quoted phrases, quote flags, and English apostrophes."""
    tokens: list[tuple[str, bool]] = []
    cur: list[str] = []
    in_quotes = False
    was_quoted = False
    for ch in body:
        if ch == '"':
            if not in_quotes:
                in_quotes = True
                if not cur:
                    was_quoted = True
            else:
                in_quotes = False
        elif not in_quotes and (ch.isspace() or ch == ","):
            if cur or was_quoted:
                tokens.append(("".join(cur), was_quoted))
                cur.clear()
                was_quoted = False
        else:
            cur.append(ch)
    if cur or was_quoted:
        tokens.append(("".join(cur), was_quoted))
    return tokens


def _tag(body: str) -> list[Event]:
    raw_toks = body.split()
    toks = body.replace(",", " ").split()
    if not toks:
        return []
    head = canonical(toks[0])
    if head in VOCALS:
        if len(toks) > 1:
            try:
                val = float(toks[1])
            except (ValueError, OverflowError):
                val = 90.0
            else:
                if not math.isfinite(val):
                    raise ValueError(f"non-finite {head} intensity: {toks[1]!r}")
            return [Vocal(head, clamp(val))]
        return [Vocal(head, 90)]
    if head in ("rest", "pause", "silence", "wait"):
        if len(raw_toks) > 1:
            dur_tok = raw_toks[1]
            reason_toks = list(raw_toks[2:])
            if dur_tok.endswith(","):
                dur_tok = dur_tok[:-1]
            else:
                m_dur = re.fullmatch(
                    r"([+-]?(?:\d+(?:\.\d+)?|\.\d+|inf|infinity|nan)),(.+)",
                    dur_tok,
                    re.I,
                )
                if m_dur:
                    dur_tok = m_dur.group(1)
                    reason_toks = [m_dur.group(2)] + reason_toks
            try:
                val = float(dur_tok)
            except (ValueError, OverflowError):
                ms = 500
            else:
                if not math.isfinite(val):
                    raise ValueError(f"non-finite {head} duration: {dur_tok!r}")
                if val < 0.0 or val > MAX_REST_MS:
                    raise ValueError(f"{head} duration ms must be in [0, {MAX_REST_MS}], got {dur_tok!r}")
                ms = int(val)
            return [Rest(ms, _unescape_markup(" ".join(reason_toks)))]
        return [Rest(500, "")]
    if head == "sing":
        stoks = _split_sing_tokens(body)[1:]
        note = 64
        beats = 1.0
        bpm = 104.0
        words: list[str] = []
        pos_nums: list[float] = []
        has_kw_num = False
        for tok, is_quoted in stoks:
            if is_quoted:
                words.append(tok)
            elif "=" in tok:
                k, v = tok.split("=", 1)
                kl = k.lower().strip()
                if kl in ("note", "midi", "pitch"):
                    note = clamp(_parse_finite(v, f"sing {kl}"))
                    has_kw_num = True
                elif kl in ("beats", "beat", "dur"):
                    beats_v = _parse_finite(v, f"sing {kl}")
                    if beats_v <= 0.0 or beats_v > MAX_SING_BEATS:
                        raise ValueError(f"sing {kl} must be in (0, {MAX_SING_BEATS}], got {v!r}")
                    beats = max(0.05, beats_v)
                    has_kw_num = True
                elif kl == "bpm":
                    bpm_v = _parse_finite(v, "sing bpm")
                    if bpm_v <= 0.0:
                        raise ValueError(f"sing bpm must be > 0, got {v!r}")
                    bpm = max(20.0, bpm_v)
                    has_kw_num = True
                elif kl in ("text", "lyric", "lyrics"):
                    words.append(v)
                else:
                    raise ValueError(f"unknown ZoeScore sing parameter '{k}' in [{body}]")
            elif has_kw_num or len(pos_nums) >= 3 or words:
                words.append(tok)
            elif re.fullmatch(r"[+-]?(?:inf|infinity|nan)", tok, re.I):
                if pos_nums:
                    pos_nums.append(_parse_finite(tok, "sing numeric parameter"))
                else:
                    words.append(tok)
            elif re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", tok):
                if len(stoks) == 1 and ("e" in tok or "E" in tok):
                    words.append(tok)
                else:
                    pos_nums.append(_parse_finite(tok, "sing numeric parameter"))
            else:
                words.append(tok)
        if pos_nums:
            note = clamp(pos_nums[0])
            if len(pos_nums) > 1:
                beats_v = _require_finite(pos_nums[1], "sing beats")
                if beats_v <= 0.0 or beats_v > MAX_SING_BEATS:
                    raise ValueError(f"sing beats must be in (0, {MAX_SING_BEATS}], got {pos_nums[1]!r}")
                beats = max(0.05, beats_v)
            if len(pos_nums) > 2:
                bpm_v = _require_finite(pos_nums[2], "sing bpm")
                if bpm_v <= 0.0:
                    raise ValueError(f"sing bpm must be > 0, got {pos_nums[2]!r}")
                bpm = max(20.0, bpm_v)
        lyric = _unescape_markup(" ".join(w for w in words if w)).strip() or "la"
        return [Sing(text=lyric, note=note, beats=beats, bpm=bpm)]
    out: list[Event] = []
    for tok in toks:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = canonical(k)
            if k in CONTROLS:
                out.append(CC(k, clamp(_parse_finite(v, f"CC {k}"))))
    if not out:
        raise ValueError(f"unknown ZoeScore tag [{body}]")
    return out


def to_markup(events: list[Event]) -> str:
    parts = []
    for ev in events:
        if isinstance(ev, Say):
            parts.append(_escape_markup(ev.text))
        elif isinstance(ev, CC):
            parts.append(f"[{ev.name}={ev.value}]")
        elif isinstance(ev, Vocal):
            parts.append(f"[{ev.name} {ev.intensity}]")
        elif isinstance(ev, Rest):
            reason = _escape_markup(ev.reason) if ev.reason else ""
            parts.append(f"[rest {ev.ms}{' ' + reason if reason else ''}]")
        elif isinstance(ev, Sing):
            esc = _escape_markup(ev.text)
            needs_quotes = (
                not esc
                or any(c.isspace() or c in '=",' for c in esc)
                or bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|inf|infinity|nan)", esc, re.I))
            )
            txt = f'"{esc.replace(chr(34), chr(39))}"' if needs_quotes else esc
            parts.append(f"[sing note={ev.note} beats={ev.beats:g} bpm={ev.bpm:g} {txt}]")
    return " ".join(parts)


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?\u2026])\s+", text.strip()) if s]
