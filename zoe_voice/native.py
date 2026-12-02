"""Zoe's native formant voice, with every physical constant lifted into a genome.

This is a parameterized port of `guiai/gem/zoe_voice.py` from the zoe-monorepo
(Rosenberg-Klatt glottis -> 5-formant cascade + nasal/fricative branches). With
`native()` genome values it reproduces the original synthesis; every gene can be
randomized, mutated or crossed over to "flip all areas" and audition new voices.

No recordings of anyone are involved: a genome is ~17 numbers describing a
physical voice (pitch, vocal-tract length, formant offsets, glottal shape,
breath, jitter, nasality, melody, accent toggles). Its `lineage` records how it was made.

The phoneme inventory and grapheme rules are loaded from the monorepo
(ZOE_MONOREPO, default /media/cowboy/research/zoe-monorepo).
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import signal

MONOREPO = Path(os.environ.get("ZOE_MONOREPO", "/media/cowboy/research/zoe-monorepo"))
_PHON = None
MAX_NATIVE_SR = 384_000
MAX_NATIVE_DURATION_S = 600.0
MAX_NATIVE_SAMPLES = 30_000_000

# gene: (low, high, Zoe-native default, plain-words meaning)
GENES: dict[str, tuple[float, float, float, str]] = {
    "pitch_hz":      (150.0, 285.0, 232.0, "speaking pitch"),
    "rate":          (0.85, 1.15, 1.0, "speaking rate"),
    "tract":         (0.86, 1.14, 1.0, "vocal-tract scale (higher = smaller, brighter)"),
    "f1":            (0.92, 1.08, 1.0, "F1 offset (jaw openness)"),
    "f2":            (0.92, 1.08, 1.0, "F2 offset (tongue front/back)"),
    "f3":            (0.92, 1.08, 1.0, "F3 offset (lip rounding / r-colour)"),
    "f45":           (0.90, 1.10, 1.0, "F4-F5 offset (head resonance)"),
    "bandwidth":     (0.70, 1.50, 1.0, "formant bandwidth (low = ringing, high = soft-focus)"),
    "open_quotient": (0.45, 0.80, 0.62, "glottal open quotient (low = pressed, high = lax)"),
    "speed_ratio":   (0.60, 0.85, 0.72, "glottal pulse skew"),
    "breath":        (0.0, 0.07, 0.018, "aspiration noise"),
    "jitter":        (0.0008, 0.008, 0.0028, "pitch micro-jitter (roughness)"),
    "nasal":         (0.5, 1.6, 1.0, "nasal coupling"),
    "nasal_hz":      (230.0, 330.0, 280.0, "nasal resonance"),
    "brightness":    (0.4, 2.0, 1.0, "upper-formant articulation"),
    "fricative":     (0.6, 1.4, 1.0, "consonant noise level"),
    "melody":        (0.5, 1.8, 1.0, "intonation range"),
}
# Animal genes: all 0 for Zoe's native voice, so the original synthesis is unchanged.
ANIMAL_GENES: dict[str, tuple[float, float, float, str]] = {
    "purr":         (0.0, 0.8, 0.0, "purr flutter (cat)"),
    "purr_hz":      (18.0, 32.0, 25.0, "purr rate"),
    "syrinx":       (0.0, 0.5, 0.0, "second voice box singing at once (songbird syrinx)"),
    "syrinx_ratio": (1.12, 1.6, 1.33, "interval of the second voice"),
    "whistle":      (0.0, 0.9, 0.0, "pure-tone whistle source (dolphin, bird)"),
    "subharmonic":  (0.0, 0.5, 0.0, "half-pitch rumble (whale, elephant, growl)"),
    "vibrato":      (0.0, 120.0, 0.0, "vibrato depth in cents (warble, howl)"),
    "vibrato_hz":   (3.0, 14.0, 5.5, "vibrato rate"),
}
ALL_GENES = {**GENES, **ANIMAL_GENES}
FLAGS = {"rhotic": True, "cot_caught_merger": False}

ANIMALS: dict[str, tuple[dict, str]] = {
    "cat":      ({"pitch_hz": 272, "tract": 1.13, "purr": 0.45, "purr_hz": 25, "nasal": 1.35, "melody": 1.6,
                  "breath": 0.03}, "small bright tract, purr flutter, meow glides"),
    "songbird": ({"pitch_hz": 285, "tract": 1.14, "syrinx": 0.35, "syrinx_ratio": 1.33, "vibrato": 90,
                  "vibrato_hz": 12, "whistle": 0.45, "melody": 1.8, "rate": 1.12}, "two voices at once, fast warble"),
    "dolphin":  ({"pitch_hz": 280, "whistle": 0.8, "melody": 1.8, "bandwidth": 0.72, "vibrato": 40,
                  "vibrato_hz": 9, "breath": 0.0}, "pure whistle, swooping"),
    "whale":    ({"pitch_hz": 152, "tract": 0.86, "rate": 0.86, "melody": 1.8, "subharmonic": 0.35,
                  "bandwidth": 1.4, "vibrato": 25, "vibrato_hz": 3.2}, "huge tract, slow, rumbling song"),
    "owl":      ({"pitch_hz": 165, "tract": 0.9, "whistle": 0.5, "breath": 0.05, "melody": 0.7, "rate": 0.9,
                  "open_quotient": 0.75}, "soft hooting, round, calm"),
    "wolf":     ({"pitch_hz": 205, "melody": 1.8, "vibrato": 30, "vibrato_hz": 5, "rate": 0.86,
                  "open_quotient": 0.7, "tract": 0.94}, "long howling glides"),
    "elephant": ({"pitch_hz": 150, "tract": 0.86, "subharmonic": 0.5, "jitter": 0.006, "nasal": 1.5},
                 "deep rumble, trunk-nasal"),
    "raven":    ({"pitch_hz": 190, "open_quotient": 0.46, "jitter": 0.008, "nasal": 1.5, "brightness": 1.8,
                  "bandwidth": 0.75}, "pressed, gravelly, clever"),
}


def phonetics():
    global _PHON
    if _PHON is None:
        env_repo = os.environ.get("ZOE_MONOREPO")
        if env_repo:
            p = Path(env_repo) / "guiai-lab" / "guiai" / "gem" / "zoe_phonetics.py"
            if p.exists():
                spec = importlib.util.spec_from_file_location("zoe_phonetics_native", p)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[spec.name] = mod
                    prev_dont_write = sys.dont_write_bytecode
                    sys.dont_write_bytecode = True
                    try:
                        spec.loader.exec_module(mod)
                    finally:
                        sys.dont_write_bytecode = prev_dont_write
                    _PHON = mod
                    return _PHON
        from . import _phonetics
        _PHON = _phonetics
    return _PHON


# -- genome operations ---------------------------------------------------------
_POSITIVE_GENES: frozenset[str] = frozenset({
    "pitch_hz", "rate", "tract", "f1", "f2", "f3", "f45",
    "bandwidth", "open_quotient", "speed_ratio", "nasal_hz",
    "purr_hz", "syrinx_ratio", "vibrato_hz",
})
_NONNEG_GENES: frozenset[str] = frozenset({
    "breath", "jitter", "nasal", "brightness", "fricative", "melody",
    "purr", "syrinx", "whistle", "subharmonic", "vibrato",
})


def _require_finite_num(
    name: str,
    val,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fv = float(val)
    except (ValueError, OverflowError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite number, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fv}")
    return fv


def _require_int_param(name: str, val, *, positive: bool = False) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    iv = int(val)
    if positive and iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def native() -> dict:
    g = {k: v[2] for k, v in ALL_GENES.items()}
    g.update(FLAGS)
    g["lineage"] = "Zoe native default"
    return g


def complete(g: dict | None) -> dict:
    out = native()
    if g:
        for k, v in g.items():
            if k in ALL_GENES:
                out[k] = _require_finite_num(
                    f"gene[{k!r}]",
                    v,
                    strictly_positive=k in _POSITIVE_GENES,
                    non_negative=k in _NONNEG_GENES,
                )
            elif k in FLAGS:
                if not isinstance(v, (bool, np.bool_)):
                    raise ValueError(f"gene[{k!r}] must be a boolean, got {v!r}")
                out[k] = bool(v)
            elif k == "lineage":
                out[k] = v
    return out


def animal(name: str) -> dict:
    if name not in ANIMALS:
        raise KeyError(f"unknown animal {name}; try {', '.join(ANIMALS)}")
    g = complete(ANIMALS[name][0])
    g["lineage"] = f"animal:{name}"
    return g


def randomize(seed: int, locks=(), base: dict | None = None, amount: float = 1.0, wild: bool = False) -> dict:
    """amount >= 1: fresh uniform roll of every unlocked gene (the 'randomize button').
    amount < 1: mutate around `base` by that fraction of each gene's range."""
    seed = _require_int_param("seed", seed)
    amount_v = _require_finite_num("amount", amount, non_negative=True)
    rng = np.random.default_rng(seed)
    src = complete(base) if base else native()
    g = dict(src)
    fresh = amount_v >= 1.0
    for k, (lo, hi, _d, _) in (ALL_GENES if wild else GENES).items():
        if k in locks:
            continue
        g[k] = float(rng.uniform(lo, hi)) if fresh else float(np.clip(src[k] + rng.normal(0, 0.35 * amount_v * (hi - lo)), lo, hi))
    for k in FLAGS:
        if k in locks:
            continue
        g[k] = bool(rng.random() < 0.5) if fresh else (not src[k] if rng.random() < 0.5 * amount_v else src[k])
    g["lineage"] = f"random(seed={seed})" if fresh else f"mutate(seed={seed}, amount={amount_v:g}) of [{src.get('lineage', '?')[:80]}]"
    return g


def crossover(a: dict, b: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    a, b = complete(a), complete(b)
    g = {}
    for k in ALL_GENES:
        w = rng.uniform(0, 1)
        g[k] = float(a[k] * w + b[k] * (1 - w))
    for k in FLAGS:
        g[k] = a[k] if rng.random() < 0.5 else b[k]
    g["lineage"] = f"cross(seed={seed})"
    return g


def describe(g: dict) -> str:
    g = complete(g)
    w = []
    p = g["pitch_hz"]
    w.append("low-pitched" if p < 185 else "high-pitched" if p > 255 else "mid-pitched")
    t = g["tract"] * (g["f1"] + g["f2"] + g["f3"]) / 3
    if t > 1.05: w.append("small bright timbre")
    elif t < 0.95: w.append("darker, fuller timbre")
    if g["breath"] > 0.04: w.append("breathy")
    elif g["breath"] < 0.008: w.append("very clear")
    if g["open_quotient"] < 0.53: w.append("firm, pressed")
    elif g["open_quotient"] > 0.72: w.append("relaxed, soft")
    if g["jitter"] > 0.0055: w.append("a little gravelly")
    elif g["jitter"] < 0.0015: w.append("very smooth")
    if g["nasal"] > 1.3: w.append("nasal")
    if g["melody"] > 1.4: w.append("very melodic")
    elif g["melody"] < 0.7: w.append("flat, deadpan")
    if g["rate"] > 1.08: w.append("quick")
    elif g["rate"] < 0.92: w.append("unhurried")
    if g["bandwidth"] > 1.25: w.append("soft-focus")
    elif g["bandwidth"] < 0.8: w.append("crisp, ringing")
    if g["brightness"] > 1.5: w.append("airy")
    elif g["brightness"] < 0.6: w.append("mellow")
    if g["purr"] > 0.15: w.append("purring")
    if g["syrinx"] > 0.12: w.append("two-voiced (bird syrinx)")
    if g["whistle"] > 0.3: w.append("whistly")
    if g["subharmonic"] > 0.15: w.append("rumbling undertone")
    if g["vibrato"] > 50: w.append("warbling" if g["vibrato_hz"] > 8 else "howling vibrato")
    if not g["rhotic"]: w.append("drops r's (British-style)")
    if g["cot_caught_merger"]: w.append("cot/caught merged (Western-US-style)")
    return ", ".join(w)


def express(g: dict, p: dict) -> dict:
    """Bend a genome with the mood engine's parameters (see prosody.params)."""
    g = dict(g)
    g["melody"] = float(np.clip(g["melody"] * np.clip(p["pitch_var"] / 0.9, 0.35, 2.0), 0.2, 2.6))
    g["breath"] = float(g["breath"] + 0.03 * p["b"] + 0.01 * p["w"])
    g["open_quotient"] = float(np.clip(g["open_quotient"] - 0.08 * p["i"] + 0.05 * p["b"], 0.4, 0.85))
    g["jitter"] = float(g["jitter"] + 0.002 * p["i"])
    g["brightness"] = float(g["brightness"] * (1 + 0.4 * p["e"] - 0.3 * p["b"]))
    return g


# -- synthesis (parameterized port of zoe_voice.py) ------------------------------
def _resonator(freq_hz, bw_hz, sr):
    lo_f = min(80.0, 0.20 * float(sr))
    f = float(np.clip(freq_hz, lo_f, 0.44 * sr))
    bw = float(np.clip(bw_hz, 36.0, 3200.0))
    r = min(0.997, max(0.05, math.exp(-math.pi * bw / float(sr))))
    th = 2.0 * math.pi * f / float(sr)
    a1, a2 = -2.0 * r * math.cos(th), r * r
    return max(1e-5, 1.0 + a1 + a2), a1, a2


def _bandpass(center_hz, bw_hz, sr):
    lo_f = min(180.0, 0.20 * float(sr))
    f = float(np.clip(center_hz, lo_f, 0.44 * sr))
    bw = float(np.clip(bw_hz, 140.0, 5000.0))
    r = min(0.995, max(0.15, math.exp(-math.pi * bw / float(sr))))
    th = 2.0 * math.pi * f / float(sr)
    a1, a2 = -2.0 * r * math.cos(th), r * r
    gain = max(1e-4, (1.0 - r * r) * abs(math.sin(th)) * 0.55)
    return np.array([gain, 0.0, -gain]), np.array([1.0, a1, a2])


def _rosenberg(phase, oq, speed_ratio):
    ph = np.mod(phase, 1.0)
    tp = oq * speed_ratio
    g = np.zeros_like(ph)
    om = ph < tp
    cm = (ph >= tp) & (ph < oq)
    g[om] = 0.5 * (1.0 - np.cos(math.pi * ph[om] / max(tp, 1e-6)))
    g[cm] = np.cos(0.5 * math.pi * (ph[cm] - tp) / max(oq - tp, 1e-6))
    return g


def _smooth_step(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def plan_frames(text: str, g: dict, pitch_hz: float, rate: float):
    g = complete(g)
    pitch_hz = _require_finite_num("pitch_hz", pitch_hz, strictly_positive=True)
    rate = _require_finite_num("rate", rate, strictly_positive=True)
    P = phonetics()
    parsed = P.text_to_phonemes(text, rhotic=bool(g["rhotic"]), cot_caught_merger=bool(g["cot_caught_merger"]))
    stream = list(parsed["phoneme_stream"])
    inton = str(parsed["intonation"])
    rs = 1.0 / float(np.clip(rate, 0.55, 1.8))
    m = g["melody"]
    frames = [{"symbol": "SIL", "duration_sec": 0.045, "f0_hz": pitch_hz, "amp": 0.0}]
    total = max(1, sum(1 for s in stream if s in P.PHONEME_INVENTORY))
    seen = 0
    for word in parsed["words"]:
        for si, syl in enumerate(word["syllables"]):
            stressed = si == 0
            for sym in syl:
                spec = P.PHONEME_INVENTORY[sym]
                prog = seen / float(max(1, total - 1))
                seen += 1
                decl = 1.07 - 0.14 * prog if m == 1.0 else 1.0 + (0.07 - 0.14 * prog) * m
                stress = 1.0 + 0.04 * m if (stressed and spec.kind == "vowel") else 1.0
                if inton == "question" and prog > 0.72:
                    q = 1.0 + 0.24 * m * ((prog - 0.72) / 0.28) ** 1.3
                elif inton == "exclaim" and prog < 0.35:
                    q = 1.0 + 0.06 * m
                else:
                    q = 1.0
                dur = (spec.duration_ms / 1000.0) * rs * (1.10 if stressed else 0.94)
                frames.append({"symbol": sym, "duration_sec": max(0.032, dur), "f0_hz": float(pitch_hz * decl * stress * q),
                               "amp": 0.94 if spec.kind == "vowel" else 0.80})
        frames.append({"symbol": "SIL", "duration_sec": 0.040 * rs, "f0_hz": float(pitch_hz * 0.95), "amp": 0.0})
    frames.append({"symbol": "SIL", "duration_sec": (0.12 * rs) if "PAU_LONG" in stream else 0.06,
                   "f0_hz": pitch_hz * 0.92, "amp": 0.0})
    return frames


def synthesize(text: str, g: dict | None = None, sr: int = 24000, seed: int = 2026,
               pitch_hz: float | None = None, rate: float | None = None) -> np.ndarray:
    P = phonetics()
    g = complete(g)
    sr = _require_int_param("sr", sr, positive=True)
    if sr > MAX_NATIVE_SR:
        raise ValueError(f"sr must be <= {MAX_NATIVE_SR}, got {sr}")
    seed = _require_int_param("seed", seed)
    f0_v = g["pitch_hz"] if pitch_hz is None else _require_finite_num("pitch_hz", pitch_hz, strictly_positive=True)
    rate_v = g["rate"] if rate is None else _require_finite_num("rate", rate, strictly_positive=True)
    frames = plan_frames(text, g, f0_v, rate_v)
    total_sec = sum(float(fr["duration_sec"]) for fr in frames)
    if not math.isfinite(total_sec) or total_sec > MAX_NATIVE_DURATION_S:
        raise ValueError(f"total duration ({total_sec:.2f}s) exceeds maximum {MAX_NATIVE_DURATION_S}s")
    fscale = np.array([g["tract"] * g["f1"], g["tract"] * g["f2"], g["tract"] * g["f3"],
                       g["tract"] * g["f45"], g["tract"] * g["f45"]])
    bws = g["bandwidth"]
    rng = np.random.default_rng(seed)
    tl, cur = [], 0
    for fr in frames:
        n = max(16, int(round(float(fr["duration_sec"]) * sr)))
        if cur + n > MAX_NATIVE_SAMPLES:
            raise ValueError(f"sample count ({cur + n}) exceeds maximum {MAX_NATIVE_SAMPLES}")
        tl.append({**fr, "start": cur, "end": cur + n, "length": n})
        cur += n
    N = max(64, cur)
    if N > MAX_NATIVE_SAMPLES:
        raise ValueError(f"sample count ({N}) exceeds maximum {MAX_NATIVE_SAMPLES}")
    f0 = np.zeros(N); voicing = np.zeros(N); amp = np.zeros(N)
    ftraj = np.zeros((5, N)); btraj = np.zeros((5, N))
    noise_env = np.zeros(N); nasal_env = np.zeros(N); burst = np.zeros(N)

    for idx, seg in enumerate(tl):
        st, en, L = seg["start"], seg["end"], seg["length"]
        sym = seg["symbol"]
        f0[st:en] = seg["f0_hz"]
        amp[st:en] = seg["amp"]
        if sym == "SIL":
            ref = (760.0, 1400.0, 2780.0, 3850.0, 4700.0)
            rbw = (75.0, 110.0, 160.0, 220.0, 280.0)
            for k in range(5):
                ftraj[k, st:en] = ref[k] * fscale[k]
                btraj[k, st:en] = rbw[k] * bws
            continue
        spec = P.PHONEME_INVENTORY[sym]
        t_local = np.linspace(0.0, 1.0, L)
        if spec.offglide_formants is not None:
            w = _smooth_step((t_local - 0.28) / 0.56)
            for k in range(3):
                ftraj[k, st:en] = (spec.formants[k] * (1.0 - w) + spec.offglide_formants[k] * w) * fscale[k]
            for k in range(3, 5):
                ftraj[k, st:en] = spec.formants[k] * fscale[k]
        elif sym == "HH" and idx + 1 < len(tl) and tl[idx + 1]["symbol"] in P.PHONEME_INVENTORY:
            nxt = P.PHONEME_INVENTORY[tl[idx + 1]["symbol"]]
            for k in range(5):
                ftraj[k, st:en] = nxt.formants[k] * fscale[k]
        else:
            for k in range(5):
                ftraj[k, st:en] = spec.formants[k] * fscale[k]
        for k in range(5):
            btraj[k, st:en] = spec.bandwidths[k] * bws
        if spec.nasal_gain > 0.0:
            nasal_env[st:en] = spec.nasal_gain * g["nasal"]
        if spec.category.startswith("plosive") or spec.category.startswith("affricate"):
            cl = int(0.36 * L)
            bn = max(32, min(int(0.011 * sr), L - cl - 16))
            bst = st + cl
            ben = min(en, bst + bn)
            if spec.voiced:
                voicing[st:bst] = 0.25
                voicing[ben:en] = np.linspace(0.45, 1.0, max(1, en - ben))
            else:
                vot = int((spec.vot_ms / 1000.0) * sr)
                voicing[ben:en] = np.clip((np.arange(en - ben) - max(4, vot * 0.5)) / max(12.0, vot * 0.5), 0.0, 0.75)
            b_n = max(8, ben - bst)
            raw = rng.standard_normal(b_n) * np.hanning(b_n)
            fb, fa = _bandpass(spec.noise_center_hz, spec.noise_bw_hz, sr)
            burst[bst:ben] = signal.lfilter(fb, fa, raw)[: ben - bst] * spec.burst_gain
            if spec.category.startswith("affricate"):
                noise_env[bst:en] = spec.noise_gain
            else:
                asp = min(en, ben + int(0.024 * sr))
                noise_env[bst:asp] = spec.noise_gain * np.linspace(1.0, 0.0, max(1, asp - bst))
        else:
            voicing[st:en] = 1.0 if spec.voiced else 0.0
            noise_env[st:en] = spec.noise_gain

    def smooth(arr, ms):
        wn = max(3, int((ms / 1000.0) * sr) | 1)
        ker = np.hanning(wn)
        ker /= ker.sum()
        return signal.fftconvolve(arr, ker, mode="same")

    f0s = np.maximum(smooth(f0, 38.0), 90.0)
    vs = np.clip(smooth(voicing, 12.0), 0.0, 1.0)
    am = np.clip(smooth(amp, 14.0), 0.0, 1.2)
    for k in range(5):
        ftraj[k] = smooth(ftraj[k], 22.0)
        btraj[k] = smooth(btraj[k], 22.0)

    bj, aj = signal.butter(1, min(24.0, 0.4 * sr) / (0.5 * sr))
    jit = signal.lfilter(bj, aj, rng.standard_normal(N)) * g["jitter"]
    tt = np.arange(N) / float(sr)
    if g["vibrato"] > 0:
        f0s = f0s * 2.0 ** ((g["vibrato"] / 1200.0) * np.sin(2 * np.pi * g["vibrato_hz"] * tt))
    phase = np.cumsum(f0s * (1.0 + jit) / float(sr))
    flow = _rosenberg(phase, g["open_quotient"], g["speed_ratio"])
    if g["whistle"] > 0:
        flow = (1 - g["whistle"]) * flow + g["whistle"] * (0.5 - 0.5 * np.cos(2 * np.pi * phase))
    if g["subharmonic"] > 0:
        flow = flow + g["subharmonic"] * _rosenberg(phase / 2.0, g["open_quotient"], g["speed_ratio"])
    if g["syrinx"] > 0:
        ph2 = np.cumsum(f0s * g["syrinx_ratio"] * (1.0 + jit[::-1]) / float(sr))
        flow = flow + g["syrinx"] * _rosenberg(ph2, g["open_quotient"], g["speed_ratio"])
    if g["purr"] > 0:
        flow = flow * (1.0 - g["purr"] * 0.5 * (1.0 + np.sin(2 * np.pi * g["purr_hz"] * tt)))
    bb, ab = _bandpass(2100.0, 1900.0, sr)
    breath = signal.lfilter(bb, ab, rng.standard_normal(N)) * (g["breath"] * (0.3 + flow))
    graw = flow + breath
    src = np.empty_like(graw)
    src[0] = 0.0
    src[1:] = graw[1:] - 0.94 * graw[:-1]
    src *= vs * am

    fric = burst.copy()
    raw_noise = rng.standard_normal(N)
    for seg in tl:
        if seg["symbol"] == "SIL":
            continue
        spec = P.PHONEME_INVENTORY[seg["symbol"]]
        if spec.noise_gain > 0.0:
            st, en = seg["start"], seg["end"]
            nf, na = _bandpass(spec.noise_center_hz, spec.noise_bw_hz, sr)
            fric[st:en] += signal.lfilter(nf, na, raw_noise[st:en]) * noise_env[st:en]

    block = max(1, int(round(0.004 * sr)))
    zis = [np.zeros(2) for _ in range(5)]
    zin = np.zeros(2)
    oral = np.zeros(N); nas = np.zeros(N)
    nb0, na1, na2 = _resonator(g["nasal_hz"], 95.0, sr)
    for st in range(0, N, block):
        en = min(N, st + block)
        mid = (st + en) // 2
        s = src[st:en]
        for k in range(5):
            b0, a1, a2 = _resonator(ftraj[k, mid], btraj[k, mid], sr)
            s, zis[k] = signal.lfilter([b0], [1.0, a1, a2], s, zi=zis[k])
        oral[st:en] = s
        if float(np.max(nasal_env[st:en])) > 0.01:
            ns, zin = signal.lfilter([nb0], [1.0, na1, na2], src[st:en], zi=zin)
            nas[st:en] = ns * nasal_env[st:en]
    bz = [np.zeros(2), np.zeros(2)]
    bright = np.zeros(N)
    for st in range(0, N, block):
        en = min(N, st + block)
        mid = (st + en) // 2
        s2, bz[0] = signal.lfilter(*_bandpass(ftraj[1, mid], btraj[1, mid], sr), src[st:en], zi=bz[0])
        s3, bz[1] = signal.lfilter(*_bandpass(ftraj[2, mid], btraj[2, mid], sr), src[st:en], zi=bz[1])
        bright[st:en] = (0.08 * s2 + 0.04 * s3) * g["brightness"]

    mono = oral * (1.0 - 0.55 * nasal_env) + 0.85 * nas + bright + 0.34 * g["fricative"] * fric
    hp_wn = 55.0 / (0.5 * float(sr))
    if hp_wn < 0.99:
        bd, ad = signal.butter(1, hp_wn, btype="highpass")
        mono = signal.lfilter(bd, ad, mono)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    pk = max(float(np.max(np.abs(mono))), 1e-6)
    return (np.tanh((mono / pk) * 1.15) * 0.78).astype(np.float32)
