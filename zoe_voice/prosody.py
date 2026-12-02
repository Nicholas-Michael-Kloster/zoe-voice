"""Maps the five controllers to sound: rate, pitch, pitch movement, loudness,
pauses and EQ - plus automatic non-verbal "drum hits"."""
from __future__ import annotations

from .score import CONTROLS, Say, Vocal


def params(state: dict, spec: dict) -> dict:
    e, b, w, a, i = (state[k] / 127.0 for k in CONTROLS)
    post = spec.get("post", {})
    return {
        "speed": spec.get("speed", 1.0) * (1 + 0.20 * e - 0.16 * b + 0.06 * i),
        "pitch_st": post.get("pitch_st", 0.0) + 1.6 * e - 1.1 * b + 0.4 * a - 0.6 * i,
        "pitch_var": max(0.0, 0.25 + 1.4 * e + 0.5 * a - 0.4 * b - 0.3 * i),   # sentence-to-sentence melody
        "gain_db": -1.0 + 2.0 * e - 2.5 * b + 1.0 * i,
        "pause_s": max(0.08, 0.22 + 0.40 * b - 0.08 * e - 0.06 * i),
        "low_db": post.get("warmth_db", 0.0) + 2.5 * (w - 0.5) - 1.5 * i,     # body / chest
        "presence_db": post.get("presence_db", 0.0) + 2.5 * i + 1.0 * e - 1.0 * b,  # edge
        "high_db": post.get("high_db", 0.0) + 1.5 * e - 2.0 * b,               # air / sparkle
        "e": e, "b": b, "w": w, "a": a, "i": i,
    }


def decorate(events: list, state: dict, rng) -> list:
    """Add breaths, gasps, sighs, chuckles and laughs that the mood calls for.
    If the author already placed vocals, their choices win."""
    if any(isinstance(ev, Vocal) for ev in events):
        return events
    e, b, a = state["excitement"], state["boredom"], state["amusement"]
    pre, out = [], list(events)
    first_say = next((j for j, ev in enumerate(out) if isinstance(ev, Say)), None)
    if b > 95:
        pre.append(Vocal("sigh", int(b)))
    elif b > 75:
        pre.append(Vocal("breath", 55))
    if e > 105:
        pre.append(Vocal("gasp", int(e)))
    elif e > 85:
        pre.append(Vocal("breath", 80))
    if a > 95 and first_say is not None:
        out.insert(first_say + 1, Vocal("laugh", int(a)))
    elif a > 72:
        if rng.random() < 0.5 or first_say is None:
            pre.append(Vocal("chuckle", int(a)))
        else:
            out.insert(first_say + 1, Vocal("chuckle", int(a)))
    return pre + out
