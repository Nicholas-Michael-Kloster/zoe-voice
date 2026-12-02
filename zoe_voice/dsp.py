"""Small DSP toolbox (numpy/scipy only)."""
from __future__ import annotations

from fractions import Fraction
import math

import numpy as np
from scipy.signal import butter, lfilter, resample_poly

SR = 24000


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


def _require_int_param(name: str, val, *, positive: bool = False, non_negative: bool = False) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    iv = int(val)
    if positive and iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    if non_negative and iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def _require_finite_array(x, name: str = "x") -> np.ndarray:
    if isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a numeric array, got {type(x).__name__}")
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite numeric array") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def f32(x) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("audio values overflowed finite float32 range")
    return out


MAX_SILENCE_MS = 600_000.0
MAX_DSP_SAMPLES = 120_000_000
MAX_DSP_SR = 384_000
MAX_VOCODE_BANDS = 4096
MAX_VOCODE_NFFT = 65536


def silence(ms: float, sr: int = SR) -> np.ndarray:
    sr_i = _require_int_param("sr", sr, positive=True)
    ms_v = _require_finite_num("ms", ms, non_negative=True)
    if ms_v > MAX_SILENCE_MS:
        raise ValueError(f"silence ms must be <= {MAX_SILENCE_MS:g}, got {ms!r}")
    n_samples = max(0, int(sr_i * ms_v / 1000))
    if n_samples > 120_000_000:
        raise ValueError(f"silence sample count {n_samples} exceeds max allowed")
    return np.zeros(n_samples, np.float32)


def resample(x, sr_in: int, sr_out: int) -> np.ndarray:
    sr_in_i = _require_int_param("sr_in", sr_in, positive=True)
    sr_out_i = _require_int_param("sr_out", sr_out, positive=True)
    if sr_in_i > MAX_DSP_SR:
        raise ValueError(f"sr_in must be <= {MAX_DSP_SR}, got {sr_in_i}")
    if sr_out_i > MAX_DSP_SR:
        raise ValueError(f"sr_out must be <= {MAX_DSP_SR}, got {sr_out_i}")
    arr = _require_finite_array(x, "x")
    if len(arr) > MAX_DSP_SAMPLES:
        raise ValueError(f"input sample count ({len(arr)}) exceeds maximum {MAX_DSP_SAMPLES}")
    if sr_in_i == sr_out_i or len(arr) == 0:
        return f32(arr)
    fr = Fraction(sr_out_i, sr_in_i).limit_denominator(1000)
    if fr.numerator <= 0:
        fr = Fraction(sr_out_i, sr_in_i)
    est_out = (len(arr) * fr.numerator + fr.denominator - 1) // fr.denominator
    if est_out > MAX_DSP_SAMPLES:
        raise ValueError(f"resampled output sample count ({est_out}) exceeds maximum {MAX_DSP_SAMPLES}")
    with np.errstate(over="ignore", invalid="ignore"):
        resampled = resample_poly(arr, fr.numerator, fr.denominator)
    return f32(resampled)


def squeeze(x, ratio: float) -> np.ndarray:
    """Shorten by `ratio` (len/ratio); at the same playback rate this raises pitch by `ratio`."""
    ratio_v = _require_finite_num("ratio", ratio, strictly_positive=True)
    arr = _require_finite_array(x, "x")
    if len(arr) > MAX_DSP_SAMPLES:
        raise ValueError(f"input sample count ({len(arr)}) exceeds maximum {MAX_DSP_SAMPLES}")
    if abs(ratio_v - 1.0) < 1e-3 or len(arr) == 0:
        return f32(arr)
    inv = 1.0 / ratio_v
    if not math.isfinite(inv) or inv <= 0.0:
        raise ValueError(f"ratio out of finite resampling range: {ratio!r}")
    fr = Fraction(inv).limit_denominator(200)
    if fr.numerator <= 0:
        fr = Fraction(1, 200)
    est_out = (len(arr) * fr.numerator + fr.denominator - 1) // fr.denominator
    if est_out > MAX_DSP_SAMPLES:
        raise ValueError(f"squeezed output sample count ({est_out}) exceeds maximum {MAX_DSP_SAMPLES}")
    with np.errstate(over="ignore", invalid="ignore"):
        squeezed = resample_poly(arr, fr.numerator, fr.denominator)
    return f32(squeezed)


def _shelf(gain_db, f0, sr, high):
    try:
        A = 10.0 ** (float(gain_db) / 40.0)
    except OverflowError as exc:
        raise ValueError(f"EQ gain_db out of finite range: {gain_db!r}") from exc
    if not math.isfinite(A) or A <= 0.0:
        raise ValueError(f"EQ gain_db out of finite range: {gain_db!r}")
    w0 = 2 * np.pi * f0 / sr; cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / 2 * np.sqrt(2.0); sa = 2 * np.sqrt(A) * alpha
    if not high:
        b = [A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)]
        a = [(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa]
    else:
        b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)]
        a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    return np.array(b) / a[0], np.array(a) / a[0]


def _peak(gain_db, f0, q, sr):
    try:
        A = 10.0 ** (float(gain_db) / 40.0)
    except OverflowError as exc:
        raise ValueError(f"EQ gain_db out of finite range: {gain_db!r}") from exc
    if not math.isfinite(A) or A <= 0.0:
        raise ValueError(f"EQ gain_db out of finite range: {gain_db!r}")
    w0 = 2 * np.pi * f0 / sr; alpha = np.sin(w0) / (2 * q); cw = np.cos(w0)
    b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
    a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    return np.array(b) / a[0], np.array(a) / a[0]


def eq(x, sr: int = SR, low_db=0.0, presence_db=0.0, high_db=0.0) -> np.ndarray:
    sr_i = _require_int_param("sr", sr, positive=True)
    low_v = _require_finite_num("low_db", low_db)
    pres_v = _require_finite_num("presence_db", presence_db)
    high_v = _require_finite_num("high_db", high_db)
    y = _require_finite_array(x, "x")
    if len(y) == 0:
        return np.zeros(0, dtype=np.float32)
    max_f = 0.44 * float(sr_i)
    if abs(low_v) > 0.05:
        y = lfilter(*_shelf(low_v, min(220.0, max_f), sr_i, False), y)
    if abs(pres_v) > 0.05:
        y = lfilter(*_peak(pres_v, min(2800.0, max_f), 0.9, sr_i), y)
    if abs(high_v) > 0.05:
        y = lfilter(*_shelf(high_v, min(7000.0, 0.4 * float(sr_i)), sr_i, True), y)
    out = f32(y)
    if not np.all(np.isfinite(out)):
        raise ValueError("eq produced non-finite output")
    return out


def gain(x, db: float) -> np.ndarray:
    arr = _require_finite_array(x, "x")
    db_v = _require_finite_num("db", db)
    try:
        scale = 10.0 ** (db_v / 20.0)
    except OverflowError as exc:
        raise ValueError(f"db out of finite range: {db!r}") from exc
    if not math.isfinite(scale):
        raise ValueError(f"db out of finite range: {db!r}")
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = arr * scale
    if not np.all(np.isfinite(scaled)):
        raise ValueError(f"gain overflowed finite float32 range for db={db!r}")
    out = f32(scaled)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"gain overflowed finite float32 range for db={db!r}")
    return out


def fade(x, ms_in=5, ms_out=15, sr: int = SR) -> np.ndarray:
    sr_i = _require_int_param("sr", sr, positive=True)
    if sr_i > MAX_DSP_SR:
        raise ValueError(f"sr must be <= {MAX_DSP_SR}, got {sr_i}")
    ms_in_v = _require_finite_num("ms_in", ms_in, non_negative=True)
    ms_out_v = _require_finite_num("ms_out", ms_out, non_negative=True)
    arr = _require_finite_array(x, "x")
    if len(arr) > MAX_DSP_SAMPLES:
        raise ValueError(f"input sample count ({len(arr)}) exceeds maximum {MAX_DSP_SAMPLES}")
    y = f32(arr).copy()
    if len(y) == 0:
        return y
    raw_in = sr_i * (ms_in_v / 1000.0)
    raw_out = sr_i * (ms_out_v / 1000.0)
    n_in = len(y) if (not math.isfinite(raw_in) or raw_in >= len(y)) else max(0, int(raw_in))
    n_out = len(y) if (not math.isfinite(raw_out) or raw_out >= len(y)) else max(0, int(raw_out))
    if n_in:
        y[:n_in] *= np.linspace(0, 1, n_in, dtype=np.float32)
    if n_out:
        y[-n_out:] *= np.linspace(1, 0, n_out, dtype=np.float32)
    if not np.all(np.isfinite(y)):
        raise ValueError("fade produced non-finite output")
    return y


def concat(chunks) -> np.ndarray:
    chunks = [c for c in chunks if len(c)]
    return f32(np.concatenate(chunks)) if chunks else np.zeros(0, np.float32)


def peak(x) -> float:
    return float(np.max(np.abs(x))) if len(x) else 0.0


def normalize(x, target=0.9) -> np.ndarray:
    arr = _require_finite_array(x, "x")
    target_v = _require_finite_num("target", target, strictly_positive=True)
    m = peak(arr)
    if m <= 0.0:
        return f32(arr)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = (arr / m) * target_v
    if not np.all(np.isfinite(scaled)):
        raise ValueError(f"normalize overflowed finite float32 range for target={target!r}")
    return f32(scaled)


def limit(x, ceiling=0.95) -> np.ndarray:
    arr = _require_finite_array(x, "x")
    ceiling_v = _require_finite_num("ceiling", ceiling, strictly_positive=True)
    m = peak(arr)
    if m <= ceiling_v:
        return f32(arr)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = (arr / m) * ceiling_v
    if not np.all(np.isfinite(scaled)):
        raise ValueError(f"limit overflowed finite float32 range for ceiling={ceiling!r}")
    return f32(scaled)


def sample_hold(x, sr: int, rate: int) -> np.ndarray:
    """Cheap 'old sound card' decimation: hold every sample for sr/rate frames."""
    arr = _require_finite_array(x, "x")
    sr_i = _require_int_param("sr", sr, positive=True)
    rate_i = _require_int_param("rate", rate, positive=True)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float32)
    step = sr_i / rate_i
    if step <= 1.0:
        return f32(arr)
    idx = (np.floor(np.arange(len(arr)) / step) * step).astype(int)
    return f32(arr[np.minimum(idx, len(arr) - 1)])


def bitcrush(x, bits: int) -> np.ndarray:
    arr = _require_finite_array(x, "x")
    bits_i = _require_int_param("bits", bits, positive=True)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float32)
    eff_bits = min(bits_i, 31)
    q = 2 ** (eff_bits - 1)
    return f32(np.round(np.clip(arr, -1.0, 1.0) * q) / q)


def bandpass_noise(n: int, lo: float, hi: float, rng, sr: int = SR) -> np.ndarray:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or int(sr) <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    for fname, fval in (("lo", lo), ("hi", hi)):
        if isinstance(fval, (bool, np.bool_)) or not isinstance(fval, (int, float, np.integer, np.floating)):
            raise ValueError(f"{fname} must be a finite number, got {fval!r}")
        if not math.isfinite(float(fval)):
            raise ValueError(f"{fname} must be finite, got {fval!r}")
    n_i = int(n)
    sr_i = int(sr)
    if n_i > MAX_DSP_SAMPLES:
        raise ValueError(f"n ({n_i}) exceeds maximum {MAX_DSP_SAMPLES}")
    if sr_i > MAX_DSP_SR:
        raise ValueError(f"sr must be <= {MAX_DSP_SR}, got {sr_i}")
    lo_f = float(lo)
    hi_f = float(hi)
    if lo_f <= 0.0 or hi_f <= lo_f:
        raise ValueError(f"must satisfy 0 < lo < hi, got lo={lo!r}, hi={hi!r}")
    if n_i == 0:
        return np.zeros(0, dtype=np.float32)

    nyq = 0.5 * float(sr_i)
    max_hi = 0.48 * float(sr_i)
    eff_hi = min(hi_f, max_hi)
    eff_lo = min(lo_f, eff_hi * 0.85)
    wn_lo = max(1e-4, eff_lo / nyq)
    wn_hi = min(0.96, eff_hi / nyq)
    raw = rng.standard_normal(n_i)
    if wn_hi <= wn_lo:
        return f32(raw)
    b, a = butter(2, [wn_lo, wn_hi], "band")
    return f32(lfilter(b, a, raw))


def vocode(mod, carrier, sr: int = SR, n_bands: int = 28, nfft: int = 1024, dry: float = 0.12) -> np.ndarray:
    """Channel vocoder / talk box: the carrier (e.g. an animal recording) is shaped by
    the modulator's (Zoe's speech) band envelopes. `dry` mixes a little speech back
    in for consonant clarity."""
    from scipy.signal import istft, stft
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or int(sr) <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if isinstance(n_bands, (bool, np.bool_)) or not isinstance(n_bands, (int, np.integer)) or int(n_bands) <= 0:
        raise ValueError(f"n_bands must be a positive integer, got {n_bands!r}")
    if isinstance(nfft, (bool, np.bool_)) or not isinstance(nfft, (int, np.integer)) or int(nfft) <= 0:
        raise ValueError(f"nfft must be a positive integer, got {nfft!r}")
    if isinstance(dry, (bool, np.bool_)) or not isinstance(dry, (int, float, np.integer, np.floating)):
        raise ValueError(f"dry must be a finite non-negative number, got {dry!r}")
    dry_f = float(dry)
    if not math.isfinite(dry_f) or dry_f < 0.0:
        raise ValueError(f"dry must be a finite non-negative number, got {dry!r}")
    sr = int(sr)
    n_bands = int(n_bands)
    nfft = int(nfft)
    if sr > MAX_DSP_SR:
        raise ValueError(f"sr must be <= {MAX_DSP_SR}, got {sr}")
    if n_bands > MAX_VOCODE_BANDS:
        raise ValueError(f"n_bands must be <= {MAX_VOCODE_BANDS}, got {n_bands}")
    if nfft < 2 or nfft > MAX_VOCODE_NFFT:
        raise ValueError(f"nfft must be in 2..{MAX_VOCODE_NFFT}, got {nfft}")
    mod = _require_finite_array(mod, "mod").ravel()
    car = _require_finite_array(carrier, "carrier").ravel()
    if len(car) == 0:
        raise ValueError("vocode carrier audio must not be empty")
    if len(mod) > MAX_DSP_SAMPLES:
        raise ValueError(f"vocode modulator sample count ({len(mod)}) exceeds maximum {MAX_DSP_SAMPLES}")
    if len(car) > MAX_DSP_SAMPLES:
        raise ValueError(f"vocode carrier sample count ({len(car)}) exceeds maximum {MAX_DSP_SAMPLES}")
    orig_len = len(mod)
    if orig_len == 0:
        return np.zeros(0, dtype=np.float32)
    mod_orig = mod
    if orig_len < 4:
        mod = np.pad(mod, (0, 4 - orig_len))
    if len(car) < len(mod):
        car = np.tile(car, int(np.ceil(len(mod) / len(car))))
    car = car[: len(mod)]
    eff_nfft = min(nfft, len(mod))
    f, _, M = stft(mod, sr, nperseg=eff_nfft)
    _, _, C = stft(car, sr, nperseg=eff_nfft)
    Ma, Ca = np.abs(M), np.abs(C)
    gain_mat = np.zeros_like(Ma)
    hi_edge = min(9000.0, float(sr) / 2.0 * 0.95)
    lo_edge = min(80.0, hi_edge * 0.25)
    edges = np.geomspace(lo_edge, hi_edge, n_bands + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = (f >= lo) & (f < hi)
        if idx.any():
            gain_mat[idx] = np.sqrt((Ma[idx] ** 2).mean(0)) / (np.sqrt((Ca[idx] ** 2).mean(0)) + 1e-6)
    _, y = istft(C * gain_mat, sr, nperseg=eff_nfft)
    y = y[: orig_len]
    if len(y) < orig_len:
        y = np.pad(y, (0, orig_len - len(y)))
    y = normalize(y, 0.8) + dry_f * normalize(mod_orig, 0.8)
    return normalize(y, 0.85)
