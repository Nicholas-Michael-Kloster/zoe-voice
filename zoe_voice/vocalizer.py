"""Non-verbal vocal sounds: procedural formant synthesis (the "FM chip"),
or a consented sample bank (the "SoundFont") when one is present.

Drop consented recordings into samples/<voice>/ as laugh_01.wav, sigh_02.wav ...
plus a consent.json (see `zoe-voice consent`) and they replace the synth sounds.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .dsp import SR, bandpass_noise, concat, f32, normalize, resample, silence
from .score import VOCALS

FORMANTS = {  # (freq Hz, bandwidth Hz, relative amp)
    "a": [(800, 90, 1.0), (1200, 110, 0.6), (2700, 160, 0.25)],
    "u": [(350, 70, 1.0), (800, 100, 0.4), (2500, 160, 0.15)],
    "m": [(270, 60, 1.0), (1100, 250, 0.12), (2400, 300, 0.06)],
    "e": [(500, 80, 1.0), (1700, 110, 0.5), (2600, 160, 0.25)],
}
LEVELS = {"breath": 0.12, "gasp": 0.22, "sigh": 0.32, "hmm": 0.33, "chuckle": 0.36, "laugh": 0.5}


_FSCALE = [1.0]   # vocal-tract scale of the current voice (set by synth())


def _resonate(x, vowel):
    out = np.zeros_like(x)
    for f, bw, amp in FORMANTS[vowel]:
        f = f * _FSCALE[0]
        r = np.exp(-np.pi * bw / SR); th = 2 * np.pi * f / SR
        out += amp * lfilter([1 - r], [1.0, -2 * r * np.cos(th), r * r], x)
    return out


def _smooth_noise(n, rng, k=400):
    w = rng.standard_normal(n // k + 2)
    return np.interp(np.arange(n), np.arange(len(w)) * k, w)


def _env(n, attack, release):
    e = np.ones(n)
    a, r = min(n, int(attack * SR)), min(n, int(release * SR))
    if a:
        e[:a] = np.linspace(0, 1, a)
    if r:
        e[-r:] *= np.linspace(1, 0, r)
    return e


def _glottal(f0, rng, jitter=0.012):
    f = f0 * (1 + jitter * _smooth_noise(len(f0), rng))
    ph = np.cumsum(f / SR) % 1.0
    tp, tn = 0.42, 0.18  # Rosenberg pulse: opening / closing fractions
    g = np.where(ph < tp, 0.5 * (1 - np.cos(np.pi * ph / tp)),
                 np.where(ph < tp + tn, np.cos(0.5 * np.pi * (ph - tp) / tn), 0.0))
    d = np.diff(g, prepend=g[0])  # lip radiation
    return d / (np.max(np.abs(d)) + 1e-9)


def voiced(dur, contour, vowel, breath, rng, attack=0.015, release=0.04):
    n = max(16, int(dur * SR))
    f0 = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(contour)), contour)
    src = _glottal(f0, rng)
    noise = rng.standard_normal(n) * 0.35 * (0.6 + 0.4 * np.abs(src))
    y = _resonate((1 - breath) * src + breath * noise, vowel)
    return f32(normalize(y, 1.0) * _env(n, attack, release))


def aspirate(dur, vowel, rng):
    n = max(16, int(dur * SR))
    return f32(normalize(_resonate(rng.standard_normal(n), vowel), 1.0) * _env(n, 0.01, 0.02))


def breath_in(dur, rng, lo=500, hi=4000):
    n = int(dur * SR)
    e = np.linspace(0.15, 1, n) ** 1.5 * _env(n, 0.02, 0.04)
    return f32(normalize(bandpass_noise(n, lo, hi, rng), 1.0) * e)


def _require_finite_num(name: str, val, *, strictly_positive: bool = False, non_negative: bool = False) -> float:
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


def synth(name: str, intensity: int, f0: float, rng, fscale: float = 1.0) -> np.ndarray:
    if isinstance(SR, (bool, np.bool_)) or not isinstance(SR, (int, np.integer)) or int(SR) <= 0:
        raise ValueError(f"sr must be > 0, got {SR!r}")
    inten = _require_finite_num("intensity", intensity, non_negative=True)
    f0 = _require_finite_num("f0", f0, strictly_positive=True)
    fscale = _require_finite_num("fscale", fscale, strictly_positive=True)
    _FSCALE[0] = fscale
    k = float(np.clip(inten / 127.0, 0.0, 1.0))
    if name == "laugh":
        parts = []
        for i in range(2 + int(round(k * 4))):
            amp, fs = 0.86 ** i, f0 * (1.35 + 0.25 * k) * (0.94 ** i)
            parts += [0.55 * amp * aspirate(0.04 + 0.02 * rng.random(), "a", rng),
                      amp * voiced(0.07 + 0.04 * rng.random() + 0.03 * k, [fs * 1.05, fs, fs * 0.9], "a", 0.3, rng),
                      silence(45 + 55 * rng.random())]
        if k > 0.6:
            parts.append(0.3 * breath_in(0.3, rng))
        y = concat(parts)
    elif name == "chuckle":
        parts = []
        for i in range(2 + int(round(k * 1.5))):
            fs = f0 * 1.15 * 0.95 ** i
            parts += [0.4 * aspirate(0.03, "m", rng), voiced(0.06 + 0.02 * k, [fs, fs * 0.92], "m", 0.35, rng),
                      silence(50 + 30 * rng.random())]
        y = concat(parts)
    elif name == "sigh":
        dur = 0.6 + 0.4 * k
        ex = voiced(dur, [f0 * 1.05, f0 * 0.95, f0 * 0.78], "a", 0.65, rng, attack=0.12, release=0.35)
        ex = ex + 0.5 * aspirate(dur, "a", rng) * _env(len(ex), 0.1, 0.4)
        y = concat([0.45 * breath_in(0.35, rng), silence(40), f32(ex)])
    elif name == "hmm":
        y = voiced(0.45 + 0.25 * k, [f0 * 0.95, f0 * 1.08, f0 * 1.02, f0 * 0.9], "m", 0.08, rng,
                   attack=0.04, release=0.12)
    elif name == "gasp":
        n = int(0.22 * SR)
        y = f32(normalize(bandpass_noise(n, 700, 5500, rng), 1.0) * _env(n, 0.008, 0.12))
    elif name == "breath":
        y = breath_in(0.35 + 0.2 * k, rng)
    else:
        raise ValueError(f"unknown vocal '{name}' (known: {', '.join(VOCALS)})")
    return f32(normalize(y, LEVELS[name] * (0.6 + 0.4 * k)))


class VocalBank:
    """Sample bank ("SoundFont") with procedural fallback. Samples are only
    used when the folder carries a valid consent record."""

    def __init__(self, sample_dir: Path | None):
        self.samples: dict[str, list[Path]] = {}
        if not sample_dir or not sample_dir.is_dir():
            return
        wavs = sorted(sample_dir.glob("*.wav"))
        if not wavs:
            return
        from . import consent
        try:
            rec = consent.verify(sample_dir / "consent.json", "vocal_samples")
        except consent.ConsentError as e:
            warnings.warn(f"ignoring vocal samples in {sample_dir}: {e}")
            return
        scope = rec.get("scope")
        allow_public = isinstance(scope, list) and "use_existing_public_recordings" in scope
        for w in wavs:
            try:
                is_prot = consent._is_protected(w)
            except OSError:
                warnings.warn(f"ignoring unreadable vocal sample {w}")
                continue
            if is_prot and not allow_public:
                warnings.warn(f"ignoring protected vocal sample {w}: matches PROTECTED_DIRS")
                continue
            if not w.is_file():
                continue
            name = w.stem.split("_")[0].lower()
            if name in VOCALS:
                self.samples.setdefault(name, []).append(w)

    def get(self, name: str, intensity: int, f0: float, rng, fscale: float = 1.0) -> np.ndarray:
        inten = _require_finite_num("intensity", intensity, non_negative=True)
        f0_v = _require_finite_num("f0", f0, strictly_positive=True)
        fscale_v = _require_finite_num("fscale", fscale, strictly_positive=True)
        if self.samples.get(name):
            import soundfile as sf
            x, sr = sf.read(str(rng.choice(self.samples[name])), dtype="float32", always_2d=True)
            k = float(np.clip(inten / 127.0, 0.0, 1.0))
            return normalize(resample(x.mean(axis=1), sr, SR), LEVELS[name] * 1.6 * (0.6 + 0.4 * k))
        return synth(name, inten, f0_v, rng, fscale_v)
