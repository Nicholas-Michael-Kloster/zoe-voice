"""Zoe's Physical Vocal Anatomy Engine (Lungs + Two-Mass Larynx + Kelly-Lochbaum Vocal & Nasal Tracts).

Unlike a formant filter bank, sound here emerges from simulated anatomy:
  - Lungs: finite air volume (liters) that drains with real glottal airflow and
    forces physical inhales when breath runs low.
  - Larynx: two-mass coupled vocal folds driven by Bernoulli intraglottal
    pressure, midline collision, phonation threshold pressure, and aspiration
    turbulence (plus optional animal adaptations: purr, bilateral syrinx,
    whistle mode, false vocal folds).
  - Vocal tract: 44-segment Kelly-Lochbaum waveguide (epilarynx -> pharynx ->
    oral cavity -> lips) coupled at a 3-way velopharyngeal junction to an
    independently sized nasal tract. Every phoneme is a physical mouth posture
    (tongue body, jaw, lips, lip rounding, tongue tip, velum, glottis).
  - Non-verbals (breath, gasp, sigh, hmm, chuckle, laugh) are produced by the
    same body, so they automatically match Zoe's exact throat and vocal folds.

Zero recordings of any human are involved. Every anatomy is a small genome of
physical dimensions and tissue constants.
"""
from __future__ import annotations

import ctypes
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dsp import SR, limit, normalize
from .native import phonetics

_DIR = Path(__file__).resolve().parent
_C_SRC = _DIR / "_anatomy.c"
_SO = _DIR / "libzoe_anatomy.so"
_LIB = None

N_TRACT = 44
CTRL_DT = 0.002  # 500 Hz articulator / lung control rate
MAX_BODY_DURATION_S = 600.0
MAX_BODY_SR = 384_000
MAX_BODY_SAMPLES = 30_000_000
MAX_BODY_CTRL = int(MAX_BODY_DURATION_S / CTRL_DT) + 100
IDX = np.arange(N_TRACT, dtype=np.float64)


class _BodyConfig(ctypes.Structure):
    _fields_ = [(k, ctypes.c_double) for k in (
        "tract_length_cm", "nose_length_cm", "fold_mass_ratio", "fold_damping",
        "tissue_loss", "lung_capacity_l", "purr_depth", "purr_hz",
        "syrinx_mix", "syrinx_ratio", "whistle_mode", "false_folds",
        "vibrato_cents", "vibrato_hz",
        "trachea_length_cm", "piriform_vol_cm3", "flutter",
    )]


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _SO.exists() or (_C_SRC.exists() and _C_SRC.stat().st_mtime > _SO.stat().st_mtime):
        res = subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(_C_SRC), "-lm", "-o", str(_SO)],
            capture_output=True,
        )
        if res.returncode != 0:
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", str(_C_SRC), "-lm", "-o", str(_SO)],
                check=True,
            )
    lib = ctypes.CDLL(str(_SO))
    pd, pf = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    lib.synth_body.argtypes = (
        [ctypes.POINTER(_BodyConfig), ctypes.c_int, ctypes.c_double, ctypes.c_int,
         ctypes.c_uint64, ctypes.c_double]
        + [pd] * 10 + [pf, ctypes.c_int] + [pd] * 4
    )
    lib.synth_body.restype = ctypes.c_int
    lib.tract_impulse_response.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        pd, ctypes.c_double, ctypes.c_int, pf, ctypes.c_int,
    ]
    lib.tract_impulse_response.restype = ctypes.c_int
    lib.tract_impulse_response_v2.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        pd, ctypes.c_double, ctypes.c_int, pf, ctypes.c_int,
    ]
    lib.tract_impulse_response_v2.restype = ctypes.c_int
    _LIB = lib
    return _LIB


# ---------------------------------------------------------------------------
# 1. Anatomy Genome (physical dimensions, tissue properties, animal extensions)
# ---------------------------------------------------------------------------
# gene: (low, high, Zoe-body default, plain-words meaning)
BODY_GENES: dict[str, tuple[float, float, float, str]] = {
    "tract_length_cm": (12.8, 19.2, 15.6, "throat-to-lips length in cm (shorter = brighter, longer = deeper)"),
    "nose_length_cm":  (9.0,  14.2, 11.2, "nasal cavity length in cm"),
    "pharynx_width":   (0.78, 1.28, 1.00, "throat width scale (wider = fuller, warmer)"),
    "mouth_width":     (0.82, 1.24, 1.00, "oral cavity width scale"),
    "fold_pitch_hz":   (145.0, 285.0, 224.0, "vocal fold natural pitch (length & tension)"),
    "fold_mass_ratio": (0.18, 0.45, 0.28, "upper/lower vocal fold mass ratio (timbre & brightness)"),
    "fold_damping":    (0.09, 0.26, 0.14, "vocal fold tissue damping (low = clear/ringing, high = velvety)"),
    "fold_adduction":  (-0.14, 0.30, 0.05, "resting glottal gap (negative = firm/pressed, positive = breathy)"),
    "tissue_loss":     (0.0018, 0.0060, 0.0032, "vocal tract wall absorption (low = ringing, high = soft)"),
    "lung_capacity_l": (1.5,  4.0,  2.6,  "functional lung capacity in liters (small = more frequent breaths)"),
    "lung_pressure":   (0.80, 1.30, 1.02, "baseline speaking diaphragm pressure"),
    "artic_speed":     (0.75, 1.35, 1.05, "tongue & lip muscle speed (low = relaxed, high = crisp)"),
    "speech_rate":     (0.86, 1.15, 1.00, "speaking cadence rate"),
    "melody":          (0.50, 1.75, 1.00, "pitch intonation range"),
    "nasality":        (0.00, 0.30, 0.04, "resting velum opening (subtle nasal resonance)"),
    "trachea_length_cm": (0.0, 26.0, 19.5, "subglottal trachea length in cm (chest resonance; 0 = off)"),
    "piriform_vol_cm3":  (0.0, 3.0,  1.2,  "piriform fossa side-cavity volume cm^3 (4 kHz warmth notch)"),
    "flutter":           (0.0, 1.2,  0.28, "Klatt physiological F0 flutter (4.7/7.1/12.7 Hz aliveness)"),
}

BODY_ANIMAL_GENES: dict[str, tuple[float, float, float, str]] = {
    "purr_depth":    (0.0,  0.80, 0.0,  "feline diaphragmatic/laryngeal purr flutter"),
    "purr_hz":       (18.0, 32.0, 25.0, "purr oscillation rate (Hz)"),
    "syrinx_mix":    (0.0,  0.55, 0.0,  "avian bilateral second vocal membrane (syrinx)"),
    "syrinx_ratio":  (1.12, 1.60, 1.33, "interval ratio of the second syrinx membrane"),
    "whistle_mode":  (0.0,  0.90, 0.0,  "pure aerodynamic whistle tone (dolphin / bird)"),
    "false_folds":   (0.0,  0.55, 0.0,  "ventricular (false vocal fold) subharmonic rumble"),
    "vibrato_cents": (0.0, 110.0, 0.0,  "strap-muscle vibrato depth in cents"),
    "vibrato_hz":    (3.0,  14.0, 5.5,  "vibrato rate (Hz)"),
}

ALL_BODY_GENES = {**BODY_GENES, **BODY_ANIMAL_GENES}
BODY_FLAGS = {"rhotic": True, "cot_caught_merger": False}

BODY_ANIMALS: dict[str, tuple[dict, str]] = {
    "cat":      ({"tract_length_cm": 13.0, "fold_pitch_hz": 268, "purr_depth": 0.48, "purr_hz": 25.0,
                  "nasality": 0.22, "melody": 1.55, "lung_capacity_l": 1.7},
                 "short bright tract, 25 Hz purr during speech & breath, agile glides"),
    "songbird": ({"tract_length_cm": 12.8, "fold_pitch_hz": 285, "syrinx_mix": 0.40, "syrinx_ratio": 1.33,
                  "whistle_mode": 0.45, "vibrato_cents": 85, "vibrato_hz": 12.0, "artic_speed": 1.3},
                 "dual-membrane syrinx singing two pitches at once, rapid warble"),
    "dolphin":  ({"tract_length_cm": 13.4, "fold_pitch_hz": 280, "whistle_mode": 0.82, "tissue_loss": 0.0018,
                  "melody": 1.75, "vibrato_cents": 40, "vibrato_hz": 9.0, "fold_adduction": -0.05},
                 "clean aerodynamic whistle, ringing tract, wide swoops"),
    "whale":    ({"tract_length_cm": 19.2, "nose_length_cm": 14.0, "fold_pitch_hz": 148, "false_folds": 0.42,
                  "lung_capacity_l": 4.0, "speech_rate": 0.86, "melody": 1.7, "vibrato_cents": 28, "vibrato_hz": 3.2},
                 "long resonant throat, huge lungs, subharmonic false-fold song"),
    "owl":      ({"tract_length_cm": 17.2, "fold_pitch_hz": 168, "whistle_mode": 0.55, "fold_adduction": 0.22,
                  "tissue_loss": 0.0052, "melody": 0.72, "speech_rate": 0.90},
                 "soft hollow hooting tract, breathy, calm and round"),
    "wolf":     ({"tract_length_cm": 17.0, "fold_pitch_hz": 202, "melody": 1.75, "vibrato_cents": 32,
                  "vibrato_hz": 5.0, "lung_capacity_l": 3.5, "speech_rate": 0.88, "pharynx_width": 1.18},
                 "deep chesty pharynx, big lungs, sustained howling glides"),
    "elephant": ({"tract_length_cm": 19.2, "nose_length_cm": 14.2, "fold_pitch_hz": 145, "false_folds": 0.52,
                  "nasality": 0.28, "lung_capacity_l": 4.0, "pharynx_width": 1.25},
                 "long nasal trunk resonance, heavy false-fold rumble"),
    "raven":    ({"tract_length_cm": 15.2, "fold_pitch_hz": 188, "fold_adduction": -0.14, "fold_damping": 0.09,
                  "nasality": 0.24, "tissue_loss": 0.0020, "artic_speed": 1.32},
                 "tightly pressed folds, ringing crisp tract, clever gravelly edge"),
}


_POSITIVE_BODY_GENES: frozenset[str] = frozenset({
    "tract_length_cm", "nose_length_cm", "pharynx_width", "mouth_width",
    "fold_pitch_hz", "fold_mass_ratio", "lung_capacity_l", "lung_pressure",
    "artic_speed", "speech_rate", "purr_hz", "syrinx_ratio", "vibrato_hz",
})
_NONNEG_BODY_GENES: frozenset[str] = frozenset({
    "fold_damping", "tissue_loss", "melody", "nasality",
    "purr_depth", "syrinx_mix", "whistle_mode", "false_folds", "vibrato_cents",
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


def _require_sr(val, name: str = "sr") -> int:
    sr_i = _require_int_param(name, val, positive=True)
    if sr_i > MAX_BODY_SR:
        raise ValueError(f"{name} must be <= {MAX_BODY_SR}, got {sr_i}")
    return sr_i


def body_default() -> dict:
    g = {k: v[2] for k, v in ALL_BODY_GENES.items()}
    g.update(BODY_FLAGS)
    g["lineage"] = "Zoe physical anatomy default"
    return g


def complete(g: dict | None) -> dict:
    out = body_default()
    if g:
        for k, v in g.items():
            if k in ALL_BODY_GENES:
                out[k] = _require_finite_num(
                    f"gene[{k!r}]",
                    v,
                    strictly_positive=k in _POSITIVE_BODY_GENES,
                    non_negative=k in _NONNEG_BODY_GENES,
                )
            elif k in BODY_FLAGS:
                if not isinstance(v, (bool, np.bool_)):
                    raise ValueError(f"gene[{k!r}] must be a boolean, got {v!r}")
                out[k] = bool(v)
            elif k == "lineage":
                out[k] = v
    return out


def animal(name: str) -> dict:
    if name not in BODY_ANIMALS:
        raise KeyError(f"unknown body animal '{name}'; try {', '.join(BODY_ANIMALS)}")
    g = complete(BODY_ANIMALS[name][0])
    g["lineage"] = f"body-animal:{name}"
    return g


def randomize(seed: int, locks=(), base: dict | None = None, amount: float = 1.0, wild: bool = False) -> dict:
    seed = _require_int_param("seed", seed)
    amount_v = _require_finite_num("amount", amount, non_negative=True)
    rng = np.random.default_rng(seed)
    src = complete(base) if base else body_default()
    g = dict(src)
    fresh = amount_v >= 1.0
    pool = ALL_BODY_GENES if wild else BODY_GENES
    for k, (lo, hi, _d, _) in pool.items():
        if k in locks:
            continue
        if fresh:
            g[k] = float(rng.uniform(lo, hi))
        else:
            g[k] = float(np.clip(src[k] + rng.normal(0, 0.35 * amount_v * (hi - lo)), lo, hi))
    for k in BODY_FLAGS:
        if k in locks:
            continue
        g[k] = bool(rng.random() < 0.5) if fresh else (not src[k] if rng.random() < 0.5 * amount_v else src[k])
    g["lineage"] = (f"body-random(seed={seed})" if fresh
                    else f"body-mutate(seed={seed}, amount={amount_v:g}) of [{src.get('lineage', '?')[:70]}]")
    return g


def crossover(a: dict, b: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    a, b = complete(a), complete(b)
    g = {}
    for k in ALL_BODY_GENES:
        w = rng.uniform(0.0, 1.0)
        g[k] = float(a[k] * w + b[k] * (1.0 - w))
    for k in BODY_FLAGS:
        g[k] = a[k] if rng.random() < 0.5 else b[k]
    g["lineage"] = f"body-cross(seed={seed})"
    return g


def describe(g: dict) -> str:
    g = complete(g)
    w = []
    p = g["fold_pitch_hz"]
    w.append("low-voiced" if p < 185 else "high-voiced" if p > 252 else "mid-voiced")
    L = g["tract_length_cm"]
    if L < 14.3:
        w.append(f"short bright throat ({L:.1f} cm)")
    elif L > 17.0:
        w.append(f"long deep throat ({L:.1f} cm)")
    else:
        w.append(f"{L:.1f} cm throat")
    if g["pharynx_width"] > 1.15:
        w.append("full chesty pharynx")
    elif g["pharynx_width"] < 0.86:
        w.append("slender pharynx")
    if g["fold_adduction"] > 0.16:
        w.append("breathy folds")
    elif g["fold_adduction"] < -0.05:
        w.append("firm pressed folds")
    if g["fold_damping"] > 0.20:
        w.append("velvety")
    elif g["fold_damping"] < 0.11:
        w.append("clear ringing")
    if g["lung_capacity_l"] < 1.9:
        w.append("small lungs (quick breaths)")
    elif g["lung_capacity_l"] > 3.3:
        w.append("deep lungs")
    if g["nasality"] > 0.16:
        w.append("nasal")
    if g["melody"] > 1.35:
        w.append("melodic")
    elif g["melody"] < 0.72:
        w.append("deadpan")
    if g["artic_speed"] > 1.2:
        w.append("crisp articulation")
    elif g["artic_speed"] < 0.85:
        w.append("relaxed articulation")
    if g["purr_depth"] > 0.15:
        w.append("purring")
    if g["syrinx_mix"] > 0.12:
        w.append("two-voiced syrinx")
    if g["whistle_mode"] > 0.30:
        w.append("whistly")
    if g["false_folds"] > 0.15:
        w.append("false-fold rumble")
    if g["vibrato_cents"] > 45:
        w.append("warbling" if g["vibrato_hz"] > 8 else "vibrato")
    if not g["rhotic"]:
        w.append("non-rhotic")
    return ", ".join(w)


def express(g: dict, p: dict) -> tuple[dict, float]:
    """Bend Zoe's physical anatomy with mood parameters.
    Returns (bent_genome, smile_factor)."""
    g = dict(complete(g))
    e, b, w, a, i = p["e"], p["b"], p["w"], p["a"], p["i"]
    g["lung_pressure"] = float(np.clip(g["lung_pressure"] * (1.0 + 0.24 * e - 0.28 * b + 0.14 * i), 0.45, 1.55))
    g["fold_adduction"] = float(np.clip(g["fold_adduction"] + 0.14 * b + 0.05 * w - 0.16 * i - 0.04 * e, -0.22, 0.48))
    g["artic_speed"] = float(np.clip(g["artic_speed"] * (1.0 + 0.22 * e - 0.22 * b + 0.15 * i), 0.55, 1.65))
    g["melody"] = float(np.clip(g["melody"] * np.clip(p["pitch_var"] / 0.9, 0.35, 2.0), 0.25, 2.4))
    g["pharynx_width"] = float(np.clip(g["pharynx_width"] * (1.0 + 0.08 * (w - 0.5) - 0.06 * i), 0.72, 1.38))
    g["fold_damping"] = float(np.clip(g["fold_damping"] + 0.04 * (w - 0.5) - 0.03 * i, 0.07, 0.32))
    # Smiling literally spreads the lips slightly, raising upper formants gently!
    smile = float(np.clip(0.35 * a + 0.15 * w + 0.12 * e - 0.25 * i, -0.15, 0.45))
    return g, smile


# ---------------------------------------------------------------------------
# 2. Articulator Geometry -> 44-Segment Oral Vocal Tract Diameters (cm)
# ---------------------------------------------------------------------------
def tract_shape(
    tongue_pos: float = 22.0,
    tongue_diam: float = 1.50,
    jaw: float = 0.50,
    lip_diam: float = 1.50,
    lip_round: float = 0.0,
    tip_pos: float = 36.0,
    tip_diam: float = 2.50,
    pharynx_w: float = 1.0,
    mouth_w: float = 1.0,
) -> np.ndarray:
    """Compute the 44-segment cross-sectional diameters (cm) from glottis (0) to lips (43)."""
    tongue_pos = _require_finite_num("tongue_pos", tongue_pos, non_negative=True)
    tongue_diam = _require_finite_num("tongue_diam", tongue_diam, non_negative=True)
    jaw = _require_finite_num("jaw", jaw, non_negative=True)
    lip_diam = _require_finite_num("lip_diam", lip_diam, non_negative=True)
    lip_round = _require_finite_num("lip_round", lip_round, non_negative=True)
    tip_pos = _require_finite_num("tip_pos", tip_pos, non_negative=True)
    tip_diam = _require_finite_num("tip_diam", tip_diam, non_negative=True)
    pharynx_w = _require_finite_num("pharynx_w", pharynx_w, strictly_positive=True)
    mouth_w = _require_finite_num("mouth_w", mouth_w, strictly_positive=True)
    d = np.empty(N_TRACT, dtype=np.float64)
    d[:5] = 0.88 + 0.08 * np.linspace(0.0, 1.0, 5)        # epilaryngeal tube
    d[5:17] = (1.55 - 0.25 * jaw) * pharynx_w             # pharynx
    d[17:39] = (1.35 + 0.95 * jaw) * mouth_w              # oral cavity
    d[39:] = lip_diam

    # Smooth lip opening transition; lip rounding pulls the narrowing inward
    lip_start = 40.0 - 2.2 * lip_round
    for i in range(36, N_TRACT):
        if i >= lip_start:
            u = np.clip((i - lip_start) / max(1.0, 43.0 - lip_start), 0.0, 1.0)
            u = 0.5 - 0.5 * np.cos(np.pi * u)
            d[i] = d[i] * (1.0 - u) + lip_diam * u

    # Tongue body (raised cosine constriction + incompressible muscle volume conservation)
    t_span = 11.0
    dist = np.abs(IDX - tongue_pos)
    mask = dist < t_span
    w = np.zeros(N_TRACT, dtype=np.float64)
    w[mask] = 0.5 * (1.0 + np.cos(np.pi * dist[mask] / t_span))
    d = d * (1.0 - w) + tongue_diam * w

    front_shift = (tongue_pos - 20.0) / 10.0
    tight = np.clip(1.6 - tongue_diam, 0.0, 1.4)
    if front_shift > 0.0:
        d += np.exp(-0.5 * ((IDX - 11.0) / 4.5) ** 2) * (1.05 * front_shift * tight) * pharynx_w
    else:
        d += np.exp(-0.5 * ((IDX - 31.0) / 5.5) ** 2) * (0.95 * (-front_shift) * tight) * mouth_w

    # Independent tongue tip / blade constriction (stops, fricatives, /L/, /R/)
    if tip_diam < 2.2:
        c_span = 4.5
        cd = np.abs(IDX - tip_pos)
        cm = cd < c_span
        cw = np.zeros(N_TRACT, dtype=np.float64)
        cw[cm] = 0.5 * (1.0 + np.cos(np.pi * cd[cm] / c_span))
        target = np.minimum(d, tip_diam)
        d = d * (1.0 - cw) + target * cw

    return np.clip(d, 0.0, 3.6)


# ---------------------------------------------------------------------------
# 3. 44-Phoneme Articulatory Posture Map (calibrated against physical tube IR)
# ---------------------------------------------------------------------------
# Posture tuple: (tongue_pos, tongue_diam, jaw, lip_diam, lip_round, tip_pos, tip_diam)
VOWEL_POSTURES: dict[str, tuple[float, float, float, float, float, float, float]] = {
    # 12 Monophthongs (verified against female Peterson-Barney / Hillenbrand formants in Kelly-Lochbaum tube)
    "IY":  (28.62, 0.56, 0.25, 2.27, 0.00, 36.0, 2.50),  # beet   -> (311, 2786, 3296) Hz
    "IH":  (27.69, 0.82, 0.27, 2.06, 0.00, 36.0, 2.50),  # bit    -> (431, 2481, 3070) Hz
    "EH":  (26.31, 1.09, 0.64, 2.65, 0.00, 36.0, 2.50),  # bet    -> (604, 2285, 2924) Hz
    "AE":  (22.93, 1.35, 1.04, 2.70, 0.00, 36.0, 2.50),  # bat    -> (803, 1904, 2824) Hz
    "AA":  (14.27, 0.59, 0.76, 2.47, 0.00, 36.0, 2.50),  # father -> (847, 1225, 2903) Hz
    "AO":  (16.14, 0.64, 0.68, 0.81, 0.65, 36.0, 2.50),  # caught -> (536,  967, 2092) Hz
    "UH":  (16.61, 0.91, 0.40, 0.69, 0.61, 36.0, 2.50),  # book   -> (469, 1160, 2104) Hz
    "UW":  (16.93, 0.66, 0.25, 0.48, 0.91, 36.0, 2.50),  # boot   -> (369,  949, 2112) Hz
    "AH":  (11.64, 0.88, 0.86, 1.58, 0.00, 36.0, 2.50),  # but    -> (759, 1397, 2789) Hz
    "AX":  (24.35, 1.51, 0.45, 1.07, 0.11, 36.0, 2.50),  # sofa   -> (560, 1620, 2751) Hz
    "ER":  (15.46, 1.08, 0.29, 1.23, 0.69, 34.2, 0.55),  # bird   -> (486, 1471, 1896) Hz
    "AXR": (16.50, 1.18, 0.35, 1.25, 0.55, 34.5, 0.62),  # butter -> rhotic schwa
}

# 5 Closing Diphthongs + 3 Centring R-Colored Diphthongs: (onset_posture, offglide_posture)
DIPHTHONG_POSTURES: dict[str, tuple[tuple, tuple]] = {
    "EY":  ((28.63, 1.01, 0.86, 2.52, 0.00, 36.0, 2.50), (28.71, 0.66, 0.25, 2.17, 0.00, 36.0, 2.50)),  # say
    "AY":  (VOWEL_POSTURES["AA"], VOWEL_POSTURES["IH"]),                                                 # sky
    "OY":  (VOWEL_POSTURES["AO"], VOWEL_POSTURES["IH"]),                                                 # voice
    "AW":  (VOWEL_POSTURES["AA"], VOWEL_POSTURES["UH"]),                                                 # sound
    "OW":  ((17.94, 0.72, 0.89, 0.83, 0.75, 36.0, 2.50), VOWEL_POSTURES["UW"]),                         # zoe
    "IHR": (VOWEL_POSTURES["IH"], VOWEL_POSTURES["ER"]),                                                 # near
    "EHR": (VOWEL_POSTURES["EH"], VOWEL_POSTURES["ER"]),                                                 # air
    "UHR": (VOWEL_POSTURES["UH"], VOWEL_POSTURES["ER"]),                                                 # pure
}

# Consonant physical specs
# manner: stop | fric | affric | nasal | liquid | glide | glottal
# place:  bilabial | labiodental | dental | alveolar | postalveolar | palatal | velar | glottal
CONSONANTS: dict[str, dict] = {
    # 6 Plosives / Stops
    "P":  dict(manner="stop", place="bilabial", voiced=False, lip=0.0, tpos=42, tfreq=1350, tbw=1100, tgain=0.35, burst=0.95, vot=0.036),
    "B":  dict(manner="stop", place="bilabial", voiced=True,  lip=0.0, tpos=42, tfreq=1050, tbw=900,  tgain=0.14, burst=0.65, vot=0.010),
    "T":  dict(manner="stop", place="alveolar", voiced=False, tip=(37.5, 0.0), tpos=38, tfreq=4300, tbw=1700, tgain=0.45, burst=1.15, vot=0.040),
    "D":  dict(manner="stop", place="alveolar", voiced=True,  tip=(37.5, 0.0), tpos=38, tfreq=3500, tbw=1500, tgain=0.16, burst=0.72, vot=0.012),
    "K":  dict(manner="stop", place="velar",    voiced=False, tongue=(24.5, 0.0), tpos=28, tfreq=2400, tbw=1200, tgain=0.42, burst=1.10, vot=0.042),
    "G":  dict(manner="stop", place="velar",    voiced=True,  tongue=(24.5, 0.0), tpos=28, tfreq=2100, tbw=1100, tgain=0.16, burst=0.70, vot=0.012),
    # 9 Fricatives
    "F":  dict(manner="fric", place="labiodental",  voiced=False, tip=(41.5, 0.14), lip=0.52, tpos=42, tfreq=5400, tbw=2400, tgain=0.72),
    "V":  dict(manner="fric", place="labiodental",  voiced=True,  tip=(41.5, 0.18), lip=0.58, tpos=42, tfreq=4500, tbw=2100, tgain=0.42),
    "TH": dict(manner="fric", place="dental",       voiced=False, tip=(40.2, 0.16), lip=1.15, tpos=41, tfreq=5800, tbw=2600, tgain=0.62),
    "DH": dict(manner="fric", place="dental",       voiced=True,  tip=(40.2, 0.20), lip=1.20, tpos=41, tfreq=4600, tbw=2200, tgain=0.38),
    "S":  dict(manner="fric", place="alveolar",     voiced=False, tip=(38.2, 0.11), lip=1.35, tpos=39, tfreq=6600, tbw=1800, tgain=1.25),
    "Z":  dict(manner="fric", place="alveolar",     voiced=True,  tip=(38.2, 0.16), lip=1.35, tpos=39, tfreq=5900, tbw=1700, tgain=0.78),
    "SH": dict(manner="fric", place="postalveolar", voiced=False, tip=(34.5, 0.18), lip=0.82, lround=0.75, tpos=35, tfreq=3050, tbw=1200, tgain=1.25),
    "ZH": dict(manner="fric", place="postalveolar", voiced=True,  tip=(34.5, 0.22), lip=0.88, lround=0.70, tpos=35, tfreq=2850, tbw=1150, tgain=0.78),
    "HH": dict(manner="glottal", place="glottal",   voiced=False, tpos=2, tfreq=2000, tbw=1800, tgain=0.42),
    # 2 Affricates
    "CH": dict(manner="affric", place="postalveolar", voiced=False, tip=(34.5, 0.0), lip=0.85, lround=0.70, tpos=35, tfreq=3400, tbw=1400, tgain=1.15, burst=0.95),
    "JH": dict(manner="affric", place="postalveolar", voiced=True,  tip=(34.5, 0.0), lip=0.90, lround=0.65, tpos=35, tfreq=3100, tbw=1300, tgain=0.72, burst=0.68),
    # 3 Nasals (velum wide open + oral closure -> physical nasal radiation!)
    "M":  dict(manner="nasal", place="bilabial", voiced=True, lip=0.0, velum=0.98),
    "N":  dict(manner="nasal", place="alveolar", voiced=True, tip=(37.5, 0.0), velum=0.96),
    "NG": dict(manner="nasal", place="velar",    voiced=True, tongue=(23.5, 0.0), velum=0.96),
    # 2 Liquids + 2 Glides (verified postures)
    "L":  dict(manner="liquid", place="alveolar",   voiced=True, posture=(18.95, 1.13, 0.56, 1.35, 0.07, 38.8, 0.48)),
    "R":  dict(manner="liquid", place="rhotic",     voiced=True, posture=(12.74, 0.95, 0.33, 0.95, 0.76, 33.6, 0.42)),
    "W":  dict(manner="glide",  place="labiovelar", voiced=True, posture=(17.08, 0.57, 0.20, 0.44, 0.94, 36.0, 2.50)),
    "Y":  dict(manner="glide",  place="palatal",    voiced=True, posture=(29.06, 0.63, 0.26, 2.07, 0.00, 36.0, 2.50)),
}

NEUTRAL_POSTURE = VOWEL_POSTURES["AX"]


def _vowel_postures(sym: str) -> tuple[tuple, tuple]:
    if sym in VOWEL_POSTURES:
        p = VOWEL_POSTURES[sym]
        return p, p
    if sym in DIPHTHONG_POSTURES:
        return DIPHTHONG_POSTURES[sym]
    return NEUTRAL_POSTURE, NEUTRAL_POSTURE


# ---------------------------------------------------------------------------
# 4. Physical Speech & Non-Verbal Planner (with Real Lung Breathing)
# ---------------------------------------------------------------------------
@dataclass
class BodyTelemetry:
    lung_vol: np.ndarray        # liters per 2ms frame
    p_sub: np.ndarray           # subglottal pressure per 2ms frame
    p_oral: np.ndarray          # trapped intra-oral pressure per 2ms frame
    glottal_amp: np.ndarray     # vocal fold RMS per 2ms frame
    diam_oral: np.ndarray       # (n_ctrl, 44) vocal tract profile over time
    velum: np.ndarray           # velum opening over time
    f0_hz: np.ndarray           # target pitch curve
    lung_drive: np.ndarray      # diaphragm effort (>0 exhale, <0 inhale)
    breaths_taken: int
    start_lung_l: float
    end_lung_l: float
    min_lung_l: float
    lung_cap_l: float
    snapshots: list             # [(time_s, label, diam_44, velum, lung_l, p_sub, f0)]


class BodyState:
    """Persistent lung state across sentences so Zoe genuinely runs low on air
    across a long paragraph and catches her breath where a speaker would."""

    def __init__(self, genome: dict | None = None):
        self.genome = complete(genome)
        self.lung_vol = 0.85 * self.genome["lung_capacity_l"]

    def reset(self):
        self.lung_vol = 0.85 * self.genome["lung_capacity_l"]


def _smooth_param(arr: np.ndarray, tau_s: float) -> np.ndarray:
    """First-order physical muscle-inertia low-pass filter (bidirectional zero-lag)."""
    if tau_s <= CTRL_DT * 0.5 or len(arr) < 4:
        return arr.copy()
    alpha = 1.0 - np.exp(-CTRL_DT / tau_s)
    y = arr.copy()
    for i in range(1, len(y)):
        y[i] = y[i - 1] + alpha * (y[i] - y[i - 1])
    for i in range(len(y) - 2, -1, -1):
        y[i] = y[i + 1] + alpha * (y[i] - y[i + 1])
    return y


def _add_inhale(frames: list[dict], dur_s: float, effort: float, pitch_hz: float):
    """Append a real physical inhale gesture (negative lung drive, wide open glottis)."""
    frames.append(dict(
        label="INHALE", dur=dur_s, kind="inhale",
        p0=(22.0, 1.55, 0.52, 1.45, 0.0, 36.0, 2.50),
        p1=(22.0, 1.55, 0.52, 1.45, 0.0, 36.0, 2.50),
        velum=0.15, f0_0=pitch_hz, f0_1=pitch_hz,
        drive=-effort, x0=1.45, tpos=-1.0, tgain=0.0, tfreq=2000.0, tbw=1800.0, burst=0.0,
    ))


def _plan_utterance(
    text: str,
    g: dict,
    pitch_hz: float,
    rate: float,
    smile: float,
    init_lung_l: float,
    target_duration_s: float | None = None,
) -> tuple[list[dict], int]:
    """Convert English text into timed physical articulator gestures + real inhales."""
    P = phonetics()
    parsed = P.text_to_phonemes(text, rhotic=bool(g["rhotic"]), cot_caught_merger=bool(g["cot_caught_merger"]))
    inton = str(parsed["intonation"])
    rs = 1.0 / float(np.clip(rate, 0.55, 1.85))
    mel = g["melody"]
    base_drive = g["lung_pressure"]
    base_x0 = g["fold_adduction"]
    base_vel = g["nasality"]
    cap = g["lung_capacity_l"]

    # Flatten words -> phonemes with word-boundary markers for natural breathing
    items = []  # list of ("word_end",) or (sym, stressed)
    for winfo in parsed["words"]:
        for si, syl in enumerate(winfo["syllables"]):
            for sym in syl:
                if sym in P.PHONEME_INVENTORY:
                    items.append((sym, si == 0))
        items.append(("WORD_GAP", False))

    total_ph = max(1, sum(1 for sym, _ in items if sym != "WORD_GAP"))
    frames: list[dict] = []
    est_lung = init_lung_l
    breaths = 0

    # If starting very low on air, take a real prep breath first
    if est_lung < 0.42 * cap:
        _add_inhale(frames, 0.28 * rs, 0.95, pitch_hz)
        est_lung = min(cap * 0.90, est_lung + 0.48 * cap)
        breaths += 1
    else:
        frames.append(dict(
            label="SIL", dur=0.035, kind="sil",
            p0=NEUTRAL_POSTURE, p1=NEUTRAL_POSTURE, velum=base_vel,
            f0_0=pitch_hz, f0_1=pitch_hz, drive=0.0, x0=0.8,
            tpos=-1.0, tgain=0.0, tfreq=2500.0, tbw=1500.0, burst=0.0,
        ))

    def next_vowel_posture(idx: int) -> tuple:
        for j in range(idx + 1, min(len(items), idx + 5)):
            s2 = items[j][0]
            if s2 in VOWEL_POSTURES or s2 in DIPHTHONG_POSTURES:
                return _vowel_postures(s2)[0]
        return NEUTRAL_POSTURE

    def apply_smile(post: tuple) -> tuple:
        if abs(smile) < 0.02:
            return post
        tp, td, jw, ld, lr, cp, cd = post
        # Smiling spreads non-closed lips slightly and eases heavy rounding
        if ld > 0.25:
            ld = float(np.clip(ld * (1.0 + 0.16 * smile), 0.35, 2.9))
            lr = float(np.clip(lr * (1.0 - 0.20 * max(0.0, smile)), 0.0, 1.0))
        return (tp, td, jw, ld, lr, cp, cd)

    seen = 0
    for idx, (sym, stressed) in enumerate(items):
        if sym == "WORD_GAP":
            # Check if Zoe is running low on breath at a word boundary!
            remaining_ph = total_ph - seen
            if est_lung < 0.36 * cap and remaining_ph >= 3:
                _add_inhale(frames, float(np.clip(0.24 * rs, 0.16, 0.38)), 1.0, pitch_hz)
                est_lung = min(cap * 0.88, est_lung + 0.45 * cap)
                breaths += 1
            else:
                frames.append(dict(
                    label="GAP", dur=0.028 * rs, kind="gap",
                    p0=next_vowel_posture(idx), p1=next_vowel_posture(idx),
                    velum=base_vel, f0_0=pitch_hz * 0.96, f0_1=pitch_hz * 0.96,
                    drive=0.12 * base_drive, x0=base_x0 + 0.35,
                    tpos=-1.0, tgain=0.0, tfreq=2500.0, tbw=1500.0, burst=0.0,
                ))
            continue

        spec = P.PHONEME_INVENTORY[sym]
        prog = seen / float(max(1, total_ph - 1))
        seen += 1

        # Prosodic f0 contour (declination + stress + question/exclamation + gentle lung exhaustion droop)
        decl = 1.0 + (0.07 - 0.14 * prog) * mel
        stress_m = (1.0 + 0.045 * mel) if (stressed and spec.kind == "vowel") else 1.0
        if inton == "question" and prog > 0.70:
            qlift = 1.0 + 0.24 * mel * ((prog - 0.70) / 0.30) ** 1.25
        elif inton == "exclaim" and prog < 0.35:
            qlift = 1.0 + 0.07 * mel
        else:
            qlift = 1.0
        f0 = float(pitch_hz * decl * stress_m * qlift)
        dur = max(0.036, (spec.duration_ms / 1000.0) * rs * (1.10 if stressed else 0.94))

        # Estimate breath drained by this segment
        est_lung = max(0.05, est_lung - dur * (0.28 if spec.voiced else 0.42) * base_drive)

        if spec.kind == "vowel":
            p0, p1 = _vowel_postures(sym)
            p0, p1 = apply_smile(p0), apply_smile(p1)
            frames.append(dict(
                label=sym, dur=dur, kind="vowel",
                p0=p0, p1=p1, velum=base_vel, f0_0=f0, f0_1=f0 * (1.02 if inton == "question" and prog > 0.8 else 0.985),
                drive=base_drive * (1.05 if stressed else 0.94), x0=base_x0,
                tpos=-1.0, tgain=0.0, tfreq=2500.0, tbw=1500.0, burst=0.0,
            ))
            continue

        c = CONSONANTS[sym]
        manner = c["manner"]
        nv = apply_smile(next_vowel_posture(idx))

        if manner in ("liquid", "glide"):
            p = apply_smile(c["posture"])
            frames.append(dict(
                label=sym, dur=dur, kind=manner,
                p0=p, p1=p, velum=base_vel, f0_0=f0, f0_1=f0,
                drive=base_drive * 0.90, x0=base_x0 + 0.02,
                tpos=-1.0, tgain=0.0, tfreq=2500.0, tbw=1500.0, burst=0.0,
            ))
        elif manner == "nasal":
            tp, td, jw, ld, lr, cp, cd = nv
            if "lip" in c:
                ld = c["lip"]
            if "tip" in c:
                cp, cd = c["tip"]
            if "tongue" in c:
                tp, td = c["tongue"]
            p = (tp, td, jw, ld, lr, cp, cd)
            frames.append(dict(
                label=sym, dur=dur, kind="nasal",
                p0=p, p1=p, velum=c["velum"], f0_0=f0, f0_1=f0,
                drive=base_drive * 0.92, x0=base_x0 + 0.02,
                tpos=-1.0, tgain=0.0, tfreq=2500.0, tbw=1500.0, burst=0.0,
            ))
        elif manner == "glottal":  # /HH/: open glottis + mouth already shaped for the next vowel!
            frames.append(dict(
                label=sym, dur=dur, kind="fric",
                p0=nv, p1=nv, velum=base_vel, f0_0=f0, f0_1=f0,
                drive=base_drive * 0.95, x0=1.20,
                tpos=c["tpos"], tgain=c["tgain"], tfreq=c["tfreq"], tbw=c["tbw"], burst=0.0,
            ))
        elif manner == "fric":
            tp, td, jw, ld, lr, cp, cd = nv
            if "tip" in c:
                cp, cd = c["tip"]
            if "lip" in c:
                ld = c["lip"]
            if "lround" in c:
                lr = c["lround"]
            p = (tp, td, min(jw, 0.35), ld, lr, cp, cd)
            frames.append(dict(
                label=sym, dur=dur, kind="fric",
                p0=p, p1=p, velum=0.0, f0_0=f0, f0_1=f0,
                drive=base_drive * (0.95 if c["voiced"] else 1.05),
                x0=(base_x0 + 0.06) if c["voiced"] else 1.35,
                tpos=c["tpos"], tgain=c["tgain"], tfreq=c["tfreq"], tbw=c["tbw"], burst=0.0,
            ))
        elif manner in ("stop", "affric"):
            # Two-phase physical gesture: (1) occlusion + intra-oral pressure buildup, (2) release burst + VOT/frication
            tp, td, jw, ld, lr, cp, cd = nv
            if "lip" in c:
                ld = c["lip"]
            if "tip" in c:
                cp, cd = c["tip"]
            if "tongue" in c:
                # Velar coarticulation: front before front vowels (key), back before back vowels (cot)
                ktp = 27.5 if nv[0] > 23.0 else 22.5
                tp, td = ktp, 0.0
            if "lround" in c:
                lr = c["lround"]
            p_closed = (tp, td, min(jw, 0.25), ld, lr, cp, cd)

            # Release posture: constriction pops open cleanly toward next vowel
            if manner == "affric":
                p_rel = (tp, td, 0.32, c.get("lip", 0.85), c.get("lround", 0.7), cp, 0.20)
                hold_s = dur * 0.42
                rel_s = dur * 0.58
            else:
                p_rel = nv
                hold_s = max(0.022, dur * 0.45)
                rel_s = max(0.016, c.get("vot", 0.024) * rs)

            # Phase 1: occlusion (traps intra-oral pressure P_oral behind closure!)
            frames.append(dict(
                label=sym + "_hold", dur=hold_s, kind="stop_hold",
                p0=p_closed, p1=p_closed, velum=0.0, f0_0=f0 * 0.94, f0_1=f0 * 0.94,
                drive=base_drive * (0.85 if c["voiced"] else 1.05),
                x0=(base_x0 + 0.05) if c["voiced"] else 1.35,
                tpos=c["tpos"], tgain=0.0, tfreq=c["tfreq"], tbw=c["tbw"], burst=0.0,
            ))
            # Phase 2: release burst + VOT aspiration (or affricate frication)
            frames.append(dict(
                label=sym + "_rel", dur=rel_s, kind="stop_rel",
                p0=p_rel, p1=nv if manner == "stop" else p_rel, velum=0.0, f0_0=f0, f0_1=f0,
                drive=base_drive * 1.0,
                x0=(base_x0 + 0.04) if c["voiced"] else 1.25,
                tpos=c["tpos"], tgain=c["tgain"], tfreq=c["tfreq"], tbw=c["tbw"], burst=c["burst"],
            ))

    # Phrase-final relaxation (lungs release pressure naturally)
    frames.append(dict(
        label="END", dur=0.07, kind="sil",
        p0=NEUTRAL_POSTURE, p1=NEUTRAL_POSTURE, velum=base_vel,
        f0_0=pitch_hz * 0.88, f0_1=pitch_hz * 0.85,
        drive=0.0, x0=0.85, tpos=-1.0, tgain=0.0, tfreq=2500.0, tbw=1500.0, burst=0.0,
    ))
    if target_duration_s is not None and target_duration_s > 0.0:
        tdur = max(0.008, float(target_duration_s))
        for fr in frames:
            if fr["kind"] in ("sil", "gap"):
                fr["dur"] = min(fr["dur"], 0.015)
            elif fr["kind"] == "inhale":
                fr["dur"] = min(fr["dur"], 0.04)
        sil_frames = [fr for fr in frames if fr["kind"] in ("sil", "gap", "inhale")]
        sil_total = sum(fr["dur"] for fr in sil_frames)
        if sil_total > 0.25 * tdur and sil_total > 0.0:
            s_scale = (0.25 * tdur) / sil_total
            for fr in sil_frames:
                fr["dur"] *= s_scale
            sil_total = sum(fr["dur"] for fr in sil_frames)
        vocal_budget = max(0.004, tdur - sil_total)
        vowel_frames = [fr for fr in frames if fr["kind"] == "vowel"]
        cons_frames = [fr for fr in frames if fr["kind"] not in ("sil", "gap", "inhale", "vowel")]
        if vowel_frames:
            c_total = sum(fr["dur"] for fr in cons_frames)
            c_cap = 0.38 * vocal_budget
            if c_total > c_cap and c_total > 0.0:
                c_scale = c_cap / c_total
                c_floor = min(0.012, c_cap / max(1, len(cons_frames)))
                for fr in cons_frames:
                    fr["dur"] = max(c_floor, fr["dur"] * c_scale)
                c_total = sum(fr["dur"] for fr in cons_frames)
                if c_total > c_cap:
                    adj = c_cap / c_total
                    for fr in cons_frames:
                        fr["dur"] *= adj
                    c_total = sum(fr["dur"] for fr in cons_frames)
            v_budget = max(0.002, vocal_budget - c_total)
            v_cur = max(1e-6, sum(fr["dur"] for fr in vowel_frames))
            v_scale = v_budget / v_cur
            v_floor = min(0.02, v_budget / max(1, len(vowel_frames)))
            for fr in vowel_frames:
                fr["dur"] = max(v_floor, fr["dur"] * v_scale)
            v_sum = sum(fr["dur"] for fr in vowel_frames)
            if v_sum > v_budget and v_sum > 0.0:
                v_adj = v_budget / v_sum
                for fr in vowel_frames:
                    fr["dur"] *= v_adj
        elif cons_frames:
            c_cur = max(1e-6, sum(fr["dur"] for fr in cons_frames))
            c_scale = vocal_budget / c_cur
            c_floor = min(0.012, vocal_budget / max(1, len(cons_frames)))
            for fr in cons_frames:
                fr["dur"] = max(c_floor, fr["dur"] * c_scale)
            c_sum = sum(fr["dur"] for fr in cons_frames)
            if c_sum > vocal_budget and c_sum > 0.0:
                c_adj = vocal_budget / c_sum
                for fr in cons_frames:
                    fr["dur"] *= c_adj
    return frames, breaths


def _compile_and_run(
    frames: list[dict],
    g: dict,
    sr: int,
    seed: int,
    init_lung_l: float,
    breaths_planned: int = 0,
    pitch_contour_hz=None,
) -> tuple[np.ndarray, BodyTelemetry]:
    """Rasterize timed physical gestures to 500 Hz control arrays, apply muscle inertia,
    and run the C Kelly-Lochbaum + two-mass larynx + lung engine."""
    sr = _require_sr(sr, "sr")
    total_s = sum(float(f["dur"]) for f in frames)
    if not math.isfinite(total_s) or total_s < 0.0 or total_s > MAX_BODY_DURATION_S:
        raise ValueError(f"utterance duration ({total_s:.2f}s) exceeds maximum {MAX_BODY_DURATION_S}s")
    n_ctrl = max(4, int(round(total_s / CTRL_DT)) + 1)
    if n_ctrl > MAX_BODY_CTRL:
        raise ValueError(f"control frame count ({n_ctrl}) exceeds maximum {MAX_BODY_CTRL}")
    n_out = max(64, int(round((n_ctrl - 1) * CTRL_DT * sr)))
    if n_out > MAX_BODY_SAMPLES:
        raise ValueError(f"output sample count ({n_out}) exceeds maximum {MAX_BODY_SAMPLES}")

    tp_a = np.zeros(n_ctrl); td_a = np.zeros(n_ctrl); jw_a = np.zeros(n_ctrl)
    ld_a = np.zeros(n_ctrl); lr_a = np.zeros(n_ctrl); cp_a = np.zeros(n_ctrl); cd_a = np.zeros(n_ctrl)
    vel_a = np.zeros(n_ctrl); f0_a = np.zeros(n_ctrl); dr_a = np.zeros(n_ctrl); x0_a = np.zeros(n_ctrl)
    tpos_a = np.full(n_ctrl, -1.0); tgain_a = np.zeros(n_ctrl)
    tfreq_a = np.full(n_ctrl, 3500.0); tbw_a = np.full(n_ctrl, 1600.0); burst_a = np.zeros(n_ctrl)

    snap_indices = []  # (ctrl_i, label)
    cur = 0
    for fr in frames:
        n = max(1, int(round(fr["dur"] / CTRL_DT)))
        en = min(n_ctrl, cur + n)
        if en <= cur:
            continue
        L = en - cur
        u = np.linspace(0.0, 1.0, L)
        # Diphthongs hold onset briefly then glide cleanly across middle 65%
        ug = np.clip((u - 0.22) / 0.58, 0.0, 1.0)
        ug = ug * ug * (3.0 - 2.0 * ug)
        p0, p1 = fr["p0"], fr["p1"]
        tp_a[cur:en] = p0[0] + ug * (p1[0] - p0[0])
        td_a[cur:en] = p0[1] + ug * (p1[1] - p0[1])
        jw_a[cur:en] = p0[2] + ug * (p1[2] - p0[2])
        ld_a[cur:en] = p0[3] + ug * (p1[3] - p0[3])
        lr_a[cur:en] = p0[4] + ug * (p1[4] - p0[4])
        cp_a[cur:en] = p0[5] + ug * (p1[5] - p0[5])
        cd_a[cur:en] = p0[6] + ug * (p1[6] - p0[6])
        vel_a[cur:en] = fr["velum"]
        f0_a[cur:en] = fr["f0_0"] + u * (fr["f0_1"] - fr["f0_0"])
        dr_a[cur:en] = fr["drive"]
        x0_a[cur:en] = fr["x0"]
        tpos_a[cur:en] = fr["tpos"]
        tgain_a[cur:en] = fr["tgain"]
        tfreq_a[cur:en] = fr["tfreq"]
        tbw_a[cur:en] = fr["tbw"]
        if fr["burst"] > 0.0:
            # Crisp burst pulse at the start of the stop release
            bn = min(L, max(2, int(round(0.009 / CTRL_DT))))
            burst_a[cur : cur + bn] = fr["burst"]
        if fr["kind"] in ("vowel", "nasal", "fric", "stop_hold", "inhale", "vocal"):
            snap_indices.append(((cur + en) // 2, fr["label"]))
        cur = en

    if cur < n_ctrl:
        for arr in (tp_a, td_a, jw_a, ld_a, lr_a, cp_a, cd_a, vel_a, f0_a, dr_a, x0_a, tpos_a, tgain_a, tfreq_a, tbw_a):
            arr[cur:] = arr[max(0, cur - 1)]

    # Physical muscle-inertia smoothing: tongue body is heavier (~18ms), tip & lips faster (~8ms)
    # Preserve genuine stop/nasal full seals (0.0 cm) so lips/tongue actually close!
    seal_ld = ld_a < 0.02
    seal_cd = cd_a < 0.02
    seal_td = td_a < 0.02
    sp = float(np.clip(g["artic_speed"], 0.5, 2.0))
    tp_a  = _smooth_param(tp_a,  0.018 / sp)
    td_a  = _smooth_param(td_a,  0.014 / sp)
    jw_a  = _smooth_param(jw_a,  0.018 / sp)
    ld_a  = _smooth_param(ld_a,  0.007 / sp)
    lr_a  = _smooth_param(lr_a,  0.014 / sp)
    cp_a  = _smooth_param(cp_a,  0.007 / sp)
    cd_a  = _smooth_param(cd_a,  0.005 / sp)
    vel_a = _smooth_param(vel_a, 0.012 / sp)
    f0_a  = _smooth_param(f0_a,  0.020)
    if pitch_contour_hz is not None:
        if callable(pitch_contour_hz):
            f0_a = np.asarray([float(pitch_contour_hz(i * CTRL_DT)) for i in range(n_ctrl)], dtype=np.float64)
            if not np.all(np.isfinite(f0_a)):
                raise ValueError("pitch_contour_hz must produce finite values (no NaN/Inf)")
        else:
            arr = np.asarray(pitch_contour_hz, dtype=np.float64).ravel()
            if not np.all(np.isfinite(arr)):
                raise ValueError("pitch_contour_hz must contain only finite values (no NaN/Inf)")
            if arr.size == 1:
                f0_a[:] = float(arr[0])
            elif arr.size > 1:
                f0_a = np.interp(
                    np.linspace(0.0, 1.0, n_ctrl),
                    np.linspace(0.0, 1.0, arr.size),
                    arr,
                )
        f0_a = _smooth_param(np.clip(f0_a, 50.0, 880.0), 0.018)
    dr_a  = _smooth_param(dr_a,  0.008)
    x0_a  = _smooth_param(x0_a,  0.007)
    ld_a[seal_ld] = np.minimum(ld_a[seal_ld], 0.01)
    cd_a[seal_cd] = np.minimum(cd_a[seal_cd], 0.01)
    td_a[seal_td] = np.minimum(td_a[seal_td], 0.01)

    # Build 44-segment oral tract diameters per 2ms frame
    diam = np.empty((n_ctrl, N_TRACT), dtype=np.float64)
    pw, mw = g["pharynx_width"], g["mouth_width"]
    for i in range(n_ctrl):
        diam[i] = tract_shape(tp_a[i], td_a[i], jw_a[i], ld_a[i], lr_a[i], cp_a[i], cd_a[i], pw, mw)

    # Run C physical simulation
    lib = _load_lib()
    cfg = _BodyConfig(
        g["tract_length_cm"], g["nose_length_cm"], g["fold_mass_ratio"], g["fold_damping"],
        g["tissue_loss"], g["lung_capacity_l"], g["purr_depth"], g["purr_hz"],
        g["syrinx_mix"], g["syrinx_ratio"], g["whistle_mode"], g["false_folds"],
        g["vibrato_cents"], g["vibrato_hz"],
        g["trachea_length_cm"], g["piriform_vol_cm3"], g["flutter"],
    )
    n_out = max(64, int(round((n_ctrl - 1) * CTRL_DT * sr)))
    out = np.zeros(n_out, dtype=np.float32)
    lv = np.zeros(n_ctrl, dtype=np.float64)
    ps = np.zeros(n_ctrl, dtype=np.float64)
    po = np.zeros(n_ctrl, dtype=np.float64)
    ga = np.zeros(n_ctrl, dtype=np.float64)

    pd, pf = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
    def as_d(x):
        return np.ascontiguousarray(x, dtype=np.float64).ctypes.data_as(pd)

    lib.synth_body(
        ctypes.byref(cfg), n_ctrl, CTRL_DT, sr, int(seed) & 0xFFFFFFFFFFFFFFFF, float(init_lung_l),
        as_d(diam), as_d(vel_a), as_d(f0_a), as_d(dr_a), as_d(x0_a),
        as_d(tpos_a), as_d(tgain_a), as_d(tfreq_a), as_d(tbw_a), as_d(burst_a),
        out.ctypes.data_as(pf), n_out,
        lv.ctypes.data_as(pd), ps.ctypes.data_as(pd), po.ctypes.data_as(pd), ga.ctypes.data_as(pd),
    )

    # Gentle high-pass (remove sub-50Hz rumble) + loudness-consistent soft saturation
    # Scale by 99.2nd percentile so a single 2ms stop burst never squashes all vowels
    from scipy.signal import butter, lfilter
    hp_wn = 55.0 / (0.5 * sr)
    if hp_wn < 0.99:
        b, a = butter(1, hp_wn, btype="highpass")
        y = lfilter(b, a, out.astype(np.float64))
    else:
        y = out.astype(np.float64)
    ref = max(float(np.percentile(np.abs(y), 99.2)), float(np.max(np.abs(y))) * 0.25, 1e-6)
    if ref > 1e-5:
        y = np.tanh((y / ref) * 0.95) * 0.80
    audio = limit(y.astype(np.float32), 0.92)

    snaps = [(round(ci * CTRL_DT, 3), lbl, diam[ci].copy(), float(vel_a[ci]),
              float(lv[ci]), float(ps[ci]), float(f0_a[ci]))
             for ci, lbl in snap_indices[:24]]
    tel = BodyTelemetry(
        lung_vol=lv, p_sub=ps, p_oral=po, glottal_amp=ga, diam_oral=diam,
        velum=vel_a, f0_hz=f0_a, lung_drive=dr_a, breaths_taken=breaths_planned,
        start_lung_l=float(lv[0]), end_lung_l=float(lv[-1]), min_lung_l=float(lv.min()),
        lung_cap_l=float(g["lung_capacity_l"]), snapshots=snaps,
    )
    return audio, tel


def synthesize(
    text: str,
    g: dict | None = None,
    sr: int = SR,
    seed: int = 2026,
    pitch_hz: float | None = None,
    rate: float | None = None,
    smile: float = 0.0,
    state: BodyState | None = None,
    return_telemetry: bool = False,
    pitch_contour_hz=None,
    target_duration_s: float | None = None,
):
    g = complete(g)
    sr_i = _require_sr(sr, "sr")
    seed_i = _require_int_param("seed", seed)
    f0 = g["fold_pitch_hz"] if pitch_hz is None else _require_finite_num("pitch_hz", pitch_hz, strictly_positive=True)
    rt = g["speech_rate"] if rate is None else _require_finite_num("rate", rate, strictly_positive=True)
    sm = _require_finite_num("smile", smile)
    if target_duration_s is not None:
        target_duration_s = _require_finite_num("target_duration_s", target_duration_s, strictly_positive=True)
        if target_duration_s > MAX_BODY_DURATION_S:
            raise ValueError(f"target_duration_s must be <= {MAX_BODY_DURATION_S}, got {target_duration_s}")
        if int(round(target_duration_s * sr_i)) > MAX_BODY_SAMPLES:
            raise ValueError(
                f"target_duration_s * sr exceeds maximum {MAX_BODY_SAMPLES} samples"
            )
    init_lung = state.lung_vol if state is not None else 0.85 * g["lung_capacity_l"]
    frames, breaths = _plan_utterance(text, g, f0, rt, sm, init_lung, target_duration_s=target_duration_s)
    audio, tel = _compile_and_run(frames, g, sr_i, seed_i, init_lung, breaths, pitch_contour_hz=pitch_contour_hz)
    if state is not None:
        state.lung_vol = tel.end_lung_l
    return (audio, tel) if return_telemetry else audio


# ---------------------------------------------------------------------------
# 5. Physical Body Non-Verbals (breath, gasp, sigh, hmm, chuckle, laugh)
# ---------------------------------------------------------------------------
def synth_vocal(
    name: str,
    intensity: int,
    f0: float,
    g: dict | None = None,
    sr: int = SR,
    seed: int = 0,
    state: BodyState | None = None,
) -> np.ndarray:
    """Produce non-verbal sounds directly from Zoe's physical lungs, folds,
    oral tract, and nose — so they match her exact body."""
    g = complete(g)
    sr_i = _require_sr(sr, "sr")
    seed_i = _require_int_param("seed", seed)
    inten = _require_finite_num("intensity", intensity, non_negative=True)
    f0_v = _require_finite_num("f0", f0, strictly_positive=True)
    k = float(np.clip(inten / 127.0, 0.1, 1.0))
    rng = np.random.default_rng(seed_i)
    init_lung = state.lung_vol if state is not None else 0.80 * g["lung_capacity_l"]
    frames: list[dict] = []
    breaths = 0

    def seg(label, dur, posture, velum, f0_0, f0_1, drive, x0, tgain=0.0):
        frames.append(dict(
            label=label, dur=dur, kind="vocal", p0=posture, p1=posture, velum=velum,
            f0_0=f0_0, f0_1=f0_1, drive=drive, x0=x0, tpos=2.0, tgain=tgain,
            tfreq=1900.0, tbw=1800.0, burst=0.0,
        ))

    open_ah = VOWEL_POSTURES["AH"]
    open_ae = VOWEL_POSTURES["AE"]
    # Sealed lips + neutral tongue for /hmm/ (100% nasal radiation!)
    hum_p = (21.0, 1.45, 0.25, 0.0, 0.0, 36.0, 2.50)

    if name == "breath":
        _add_inhale(frames, 0.32 + 0.20 * k, 0.75 + 0.40 * k, f0_v)
        breaths = 1
    elif name == "gasp":
        _add_inhale(frames, 0.20 + 0.06 * k, 1.35 + 0.35 * k, f0_v * 1.1)
        breaths = 1
    elif name == "sigh":
        _add_inhale(frames, 0.30, 0.85, f0_v)
        breaths = 1
        seg("SIGH_PAUSE", 0.04, open_ah, 0.12, f0_v, f0_v, 0.0, 0.9)
        seg("SIGH_EXHALE", 0.55 + 0.35 * k, open_ah, 0.18, f0_v * 1.04, f0_v * 0.76, 0.75 + 0.25 * k, 0.42, tgain=0.32)
        seg("SIGH_TAIL", 0.14, open_ah, 0.15, f0_v * 0.74, f0_v * 0.70, 0.20, 0.85, tgain=0.22)
    elif name == "hmm":
        seg("HMM_1", 0.22 + 0.10 * k, hum_p, 1.0, f0_v * 0.94, f0_v * 1.07, 0.85, g["fold_adduction"])
        seg("HMM_2", 0.24 + 0.14 * k, hum_p, 1.0, f0_v * 1.07, f0_v * 0.91, 0.78, g["fold_adduction"] + 0.04)
        seg("HMM_END", 0.05, hum_p, 0.5, f0_v * 0.90, f0_v * 0.88, 0.0, 0.7)
    elif name == "chuckle":
        n_ha = 2 + int(round(k * 1.5))
        for i in range(n_ha):
            fs = f0_v * (1.14 * (0.95 ** i))
            seg("CH_H", 0.038, hum_p, 0.85, fs, fs, 0.75, 1.10, tgain=0.28)
            seg("CH_V", 0.065 + 0.02 * k, (21.0, 1.3, 0.45, 0.55, 0.0, 36.0, 2.5), 0.55,
                fs, fs * 0.92, 0.90 * (0.88 ** i), g["fold_adduction"] + 0.12)
            seg("CH_G", 0.045 + 0.02 * rng.random(), hum_p, 0.5, fs * 0.9, fs * 0.9, 0.08, 0.75)
    elif name == "laugh":
        n_ha = 3 + int(round(k * 3.5))
        for i in range(n_ha):
            amp = 0.88 ** i
            fs = f0_v * (1.28 + 0.22 * k) * (0.94 ** i)
            p_v = open_ae if i % 2 == 0 else open_ah
            seg("LA_H", 0.042 + 0.015 * rng.random(), p_v, 0.12, fs, fs, 0.95 * amp, 1.25, tgain=0.45)
            seg("LA_A", 0.080 + 0.030 * k + 0.02 * rng.random(), p_v, 0.10,
                fs * 1.04, fs * 0.90, (1.15 + 0.20 * k) * amp, g["fold_adduction"] + 0.12)
            seg("LA_G", 0.050 + 0.035 * rng.random(), p_v, 0.10, fs * 0.9, fs * 0.9, 0.10, 0.95)
        if k > 0.55:
            _add_inhale(frames, 0.28, 0.95, f0_v)
            breaths = 1
    else:
        raise ValueError(f"unknown body vocal '{name}'")

    audio, tel = _compile_and_run(frames, g, sr_i, seed_i, init_lung, breaths)
    if state is not None:
        state.lung_vol = tel.end_lung_l
    levels = {"breath": 0.22, "gasp": 0.34, "sigh": 0.45, "hmm": 0.46, "chuckle": 0.52, "laugh": 0.65}
    return normalize(audio, levels[name] * (0.65 + 0.35 * k))


# ---------------------------------------------------------------------------
# 6. ASCII Anatomy X-Ray & Formant Measurement
# ---------------------------------------------------------------------------
def tract_impulse_response_v2(
    diam_44: np.ndarray,
    velum: float = 0.0,
    tract_cm: float = 15.6,
    nose_cm: float = 11.2,
    tissue_loss: float = 0.0042,
    piriform_vol: float = 1.4,
    sr: int = SR,
    n_out: int = 1024,
) -> np.ndarray:
    """Compute the physical vocal-tract impulse response including MRI nasal cavity
    and optional piriform fossa side-branch antiformant."""
    velum_v = _require_finite_num("velum", velum, non_negative=True)
    tract_v = _require_finite_num("tract_cm", tract_cm, strictly_positive=True)
    nose_v = _require_finite_num("nose_cm", nose_cm, strictly_positive=True)
    loss_v = _require_finite_num("tissue_loss", tissue_loss, non_negative=True)
    piri_v = _require_finite_num("piriform_vol", piriform_vol, non_negative=True)
    sr_i = _require_sr(sr, "sr")
    n_i = _require_int_param("n_out", n_out, positive=True)
    d = np.ascontiguousarray(np.asarray(diam_44, dtype=np.float64))
    if d.ndim != 1 or d.shape != (N_TRACT,) or not np.all(np.isfinite(d)) or np.any(d < 0.0):
        raise ValueError(f"diam_44 must be a finite non-negative 1D array of length {N_TRACT}")
    lib = _load_lib()
    ir = np.zeros(n_i, dtype=np.float32)
    lib.tract_impulse_response_v2(
        tract_v, nose_v, loss_v, piri_v,
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), velum_v,
        sr_i, ir.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n_i,
    )
    return ir


def measure_formants(diam_44: np.ndarray, velum: float = 0.0, g: dict | None = None) -> list[float]:
    from scipy.signal import find_peaks
    velum_v = _require_finite_num("velum", velum, non_negative=True)
    if isinstance(diam_44, (str, bytes)):
        raise ValueError(f"diam_44 must be a 1D numeric sequence of length {N_TRACT}")
    try:
        arr = np.asarray(diam_44)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"diam_44 must be a 1D numeric sequence of length {N_TRACT}") from exc
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"diam_44 must contain numeric values, got dtype {arr.dtype}")
    d = np.ascontiguousarray(arr, dtype=np.float64)
    if d.ndim != 1 or d.shape != (N_TRACT,):
        raise ValueError(f"diam_44 must have shape ({N_TRACT},), got {d.shape}")
    if not np.all(np.isfinite(d)):
        raise ValueError("diam_44 must contain only finite values (no NaN/Inf)")
    if np.any(d < 0.0):
        raise ValueError("diam_44 diameters must be >= 0")
    g = complete(g)
    lib = _load_lib()
    ir = np.zeros(2048, dtype=np.float32)
    lib.tract_impulse_response_v2(
        g["tract_length_cm"], g["nose_length_cm"], g["tissue_loss"], g["piriform_vol_cm3"],
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), velum_v,
        SR, ir.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 2048,
    )
    spec = 20.0 * np.log10(np.abs(np.fft.rfft(ir, 8192)) + 1e-12)
    freqs = np.fft.rfftfreq(8192, 1.0 / SR)
    m = (freqs >= 160.0) & (freqs <= 4400.0)
    off = int(np.argmax(m))
    pks, _ = find_peaks(spec[m], distance=24, prominence=1.45)
    return [round(float(freqs[p + off]), 1) for p in pks[:4]]


def synthesize_posture(
    tongue_pos: float = 22.0,
    tongue_diam: float = 1.45,
    jaw: float = 0.50,
    lip_diam: float = 1.50,
    lip_round: float = 0.0,
    tip_pos: float = 36.0,
    tip_diam: float = 2.50,
    velum: float = 0.04,
    f0_hz: float = 224.0,
    dur_s: float = 0.45,
    g: dict | None = None,
    sr: int = SR,
    seed: int = 2026,
) -> tuple[np.ndarray, dict]:
    """Synthesize a direct interactive vocal-tract posture (Pink-Trombone style).
    Automatic Pink-Trombone Reynolds constriction turbulence activates whenever
    tip_diam or lip_diam is pinched narrow (< 0.44 cm)."""
    g = complete(g)
    sr_i = _require_sr(sr, "sr")
    dur = float(np.clip(_require_finite_num("dur_s", dur_s, strictly_positive=True), 0.08, 4.0))
    f0 = float(np.clip(_require_finite_num("f0_hz", f0_hz, strictly_positive=True), 60.0, 660.0))
    tp = float(np.clip(_require_finite_num("tongue_pos", tongue_pos), 9.0, 35.0))
    td = float(np.clip(_require_finite_num("tongue_diam", tongue_diam), 0.10, 2.60))
    jw = float(np.clip(_require_finite_num("jaw", jaw), 0.05, 1.20))
    ld = float(np.clip(_require_finite_num("lip_diam", lip_diam), 0.0, 2.80))
    lr = float(np.clip(_require_finite_num("lip_round", lip_round), 0.0, 1.0))
    cp = float(np.clip(_require_finite_num("tip_pos", tip_pos), 20.0, 42.5))
    cd = float(np.clip(_require_finite_num("tip_diam", tip_diam), 0.0, 2.60))
    vel = float(np.clip(_require_finite_num("velum", velum), 0.0, 1.20))

    post = (tp, td, jw, ld, lr, cp, cd)
    frames = [
        dict(label="LIVE", dur=dur, kind="vowel", p0=post, p1=post, velum=vel,
             f0_0=f0, f0_1=f0 * 0.99, drive=g["lung_pressure"], x0=g["fold_adduction"],
             tpos=-1.0, tgain=0.0, tfreq=3800.0, tbw=2400.0, burst=0.0),
        dict(label="TAIL", dur=0.05, kind="sil", p0=post, p1=post, velum=vel,
             f0_0=f0 * 0.98, f0_1=f0 * 0.96, drive=0.0, x0=0.85,
             tpos=-1.0, tgain=0.0, tfreq=3800.0, tbw=2400.0, burst=0.0),
    ]
    audio, tel = _compile_and_run(frames, g, sr_i, int(seed), 0.85 * g["lung_capacity_l"], 0)
    d44 = tract_shape(tp, td, jw, ld, lr, cp, cd, g["pharynx_width"], g["mouth_width"])
    fm = measure_formants(d44, vel, g)
    meta = {
        "diam_oral": [_finite_float(v, 4) for v in d44],
        "velum": _finite_float(vel, 4),
        "formants_hz": fm,
        "f0_hz": _finite_float(f0, 2),
        "trachea_length_cm": _finite_float(g["trachea_length_cm"], 2),
        "piriform_vol_cm3": _finite_float(g["piriform_vol_cm3"], 2),
        "lung_vol_end_l": _finite_float(tel.end_lung_l, 4),
        "duration_s": _finite_float(len(audio) / sr_i, 3),
    }
    return audio, meta


def render_xray(tel: BodyTelemetry, g: dict | None = None, max_snaps: int = 5) -> str:
    """Render an ASCII cross-section & physiological readout of Zoe's body."""
    max_snaps = _require_int_param("max_snaps", max_snaps, positive=True)
    g = complete(g)
    cap = tel.lung_cap_l
    def bar(frac, w=16):
        k = int(round(np.clip(frac, 0.0, 1.0) * w))
        return "#" * k + "." * (w - k)

    lines = [
        "+" + "=" * 90 + "+",
        f"| ZOE PHYSICAL ANATOMY   throat={g['tract_length_cm']:.1f}cm  nose={g['nose_length_cm']:.1f}cm  "
        f"folds={g['fold_pitch_hz']:.0f}Hz  lungs={cap:.1f}L".ljust(91) + "|",
        "+" + "-" * 90 + "+",
        f"| LUNGS  start={tel.start_lung_l:.2f}L [{bar(tel.start_lung_l/cap)}] -> "
        f"end={tel.end_lung_l:.2f}L (min {tel.min_lung_l:.2f}L)  inhales={tel.breaths_taken}".ljust(91) + "|",
        f"| LARYNX peak_p_sub={tel.p_sub.max():.2f}  peak_p_oral={tel.p_oral.max():.2f}  "
        f"peak_fold_rms={tel.glottal_amp.max():.2f}".ljust(91) + "|",
        "+" + "-" * 90 + "+",
        "| VOCAL TRACT CROSS-SECTION (glottis 0 -> velum 17 -> palate 28 -> lips 43)".ljust(91) + "|",
    ]
    # Pick evenly spaced snapshots across the utterance (always include any INHALE or nasal!)
    snaps = tel.snapshots
    if len(snaps) > max_snaps:
        special = [s for s in snaps if s[1] in ("INHALE", "M", "N", "NG") or s[1].endswith("_hold")]
        step = max(1, len(snaps) // max_snaps)
        picked = snaps[::step][:max_snaps]
        for s in special:
            if s not in picked and len(picked) < max_snaps + 2:
                picked.append(s)
        snaps = sorted(picked, key=lambda x: x[0])[:max_snaps + 1]

    glyphs = " ._:-=+*#@"
    for t_s, lbl, d44, vel, lv, ps, f0 in snaps:
        profile = "".join(glyphs[min(len(glyphs) - 1, int(d / 2.8 * (len(glyphs) - 1)))] for d in d44)
        nas = "N+" if vel > 0.25 else "  "
        fm = measure_formants(d44, vel, g)
        f_txt = f"F1={fm[0]:4.0f} F2={fm[1]:4.0f}" if len(fm) >= 2 else ""
        row = f"| {t_s:5.2f}s {lbl:8s} {nas} |{profile}| {f_txt}"
        lines.append(row[:91].ljust(91) + "|")
    lines.append("+" + "=" * 90 + "+")
    return "\n".join(lines)


def _finite_float(v: float, ndigits: int = 5) -> float:
    x = float(v)
    if not np.isfinite(x):
        return 0.0
    return round(x, ndigits)


def telemetry_to_dict(tel: BodyTelemetry | None, max_frames: int = 120) -> dict:
    """Convert BodyTelemetry into a strictly JSON-serializable dict (allow_nan=False safe)."""
    if tel is None:
        return {}
    n_ctrl = int(len(tel.lung_vol))
    if n_ctrl == 0:
        return {}
    cap = max(1, int(max_frames))
    if n_ctrl > cap:
        idx = np.linspace(0, n_ctrl - 1, cap, dtype=int)
    else:
        idx = np.arange(n_ctrl, dtype=int)

    g = complete(getattr(tel, "genome", None))
    diam_ds = [[_finite_float(v, 4) for v in row] for row in tel.diam_oral[idx]]
    snaps_out = []
    vowel_formants: list[float] | None = None
    fallback_formants: list[float] | None = None
    for t_s, lbl, d44, vel, lv, ps, f0 in tel.snapshots:
        fm = [float(x) for x in measure_formants(d44, float(vel), g) if np.isfinite(x)]
        lbl_s = str(lbl)
        if fm:
            if vowel_formants is None and lbl_s in VOWEL_POSTURES:
                vowel_formants = fm
            elif fallback_formants is None and lbl_s not in ("INHALE", "SIL", "END", "GAP") and not lbl_s.endswith("_hold"):
                fallback_formants = fm
        snaps_out.append({
            "time_s": _finite_float(t_s, 3),
            "label": lbl_s,
            "diam_oral": [_finite_float(v, 4) for v in d44],
            "velum": _finite_float(vel, 4),
            "lung_vol": _finite_float(lv, 4),
            "p_sub": _finite_float(ps, 4),
            "f0_hz": _finite_float(f0, 2),
            "formants_hz": fm,
        })
    if vowel_formants is None:
        vowel_formants = fallback_formants
    if vowel_formants is None:
        mid = n_ctrl // 2
        vowel_formants = [float(x) for x in measure_formants(tel.diam_oral[mid], float(tel.velum[mid]), g) if np.isfinite(x)]

    return {
        "n_tract": N_TRACT,
        "ctrl_dt": CTRL_DT,
        "times_s": [_finite_float(int(i) * CTRL_DT, 4) for i in idx],
        "diam_oral": diam_ds,
        "velum": [_finite_float(v, 4) for v in tel.velum[idx]],
        "lung_vol": [_finite_float(v, 4) for v in tel.lung_vol[idx]],
        "p_sub": [_finite_float(v, 4) for v in tel.p_sub[idx]],
        "p_oral": [_finite_float(v, 4) for v in tel.p_oral[idx]],
        "glottal_amp": [_finite_float(v, 4) for v in tel.glottal_amp[idx]],
        "f0_hz": [_finite_float(v, 2) for v in tel.f0_hz[idx]],
        "lung_drive": [_finite_float(v, 4) for v in tel.lung_drive[idx]],
        "breaths_taken": int(tel.breaths_taken),
        "start_lung_l": _finite_float(tel.start_lung_l, 4),
        "end_lung_l": _finite_float(tel.end_lung_l, 4),
        "min_lung_l": _finite_float(tel.min_lung_l, 4),
        "lung_cap_l": _finite_float(tel.lung_cap_l, 4),
        "snapshots": snaps_out,
        "formants_hz": vowel_formants,
    }
