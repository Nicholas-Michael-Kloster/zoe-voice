"""Zoe Voice Cymatics: Chladni Sand Plate Figures, Kloster Geometry & GEM 3-Bitplane Raster.

Pure NumPy + Python stdlib (no sympy dependency):
  - Maps Zoe's 44-phoneme vocal-tract formants (F1, F2, F3, F0) to dual Chladni
    plate eigenmodes (n1, m1, n2, m2), revealing standing-wave nodal sand patterns.
  - Computes Kloster Accessible Volume A_tau(p), fill fraction, and exact Lebesgue
    Renyi entropy H_alpha(p) (pure NumPy) over normalized Chladni intensity.
  - Encodes sand plates + Digital Research GEM woven diamond resonance into a
    3-bitplane MSB-first 16-bit word raster with bit-exact round-trip decoding and SHA-256.
  - Computes STFT formant waterfalls for 2D/3D singing topography visualization.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from ._phonetics import PHONEME_INVENTORY, PhonemeSpec

CYMATICS_CONTRACT = "zoe-voice-cymatics/v1"
MAX_CYMATICS_GRID_SIZE = 1024
MAX_WATERFALL_SR = 384_000
MAX_WATERFALL_N_FFT = 65536
MAX_WATERFALL_HOP = 1_000_000
MAX_WATERFALL_FRAMES = 65536


def _require_finite_num(name: str, val: Any, *, positive: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fv = float(val)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {val!r}")
    if positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv}")
    return fv


def _require_positive_int(name: str, val: Any) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    iv = int(val)
    if iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _require_grid_size(val: Any, name: str = "grid_size") -> int:
    gs = _require_positive_int(name, val)
    if gs > MAX_CYMATICS_GRID_SIZE:
        raise ValueError(f"{name} must be <= {MAX_CYMATICS_GRID_SIZE}, got {gs}")
    return gs


def phoneme_to_chladni_modes(
    phoneme: PhonemeSpec | str,
    f0_hz: float = 232.0,
) -> tuple[int, int, int, int]:
    """Deterministically map vocal-tract formants + fundamental F0 to Chladni eigenmodes."""
    f0_v = _require_finite_num("f0_hz", f0_hz, positive=True)
    spec = PHONEME_INVENTORY[phoneme] if isinstance(phoneme, str) else phoneme
    f1, f2, f3 = spec.formants[0], spec.formants[1], spec.formants[2]
    n1 = int(np.clip(round(1.0 + f1 / 180.0), 1, 6))
    m1 = int(np.clip(round(2.0 + (f2 - f1) / 360.0), n1 + 1, 8))
    n2 = int(np.clip(round(1.0 + (f0_v - 140.0) / 70.0), 1, 7))
    m2 = int(np.clip(round(3.0 + f3 / 620.0), n2 + 1, 9))
    if spec.kind == "consonant" and spec.noise_gain > 0.10:
        hi = int(np.clip(round(spec.noise_center_hz / 950.0), 3, 8))
        n2 = max(2, min(hi - 1, 6))
        m2 = max(n2 + 2, min(hi + 2, 9))
    if (n1, m1) == (n2, m2):
        m2 = min(9, m2 + 1)
    return (n1, m1, n2, m2)


def chladni_sand_plate(
    n1: int,
    m1: int,
    n2: int,
    m2: int,
    grid_size: int = 64,
    sigma: float = 0.22,
) -> np.ndarray:
    """Evaluate standing-wave Chladni plate nodal sand intensity S in (0, 1]."""
    n1_v = _require_finite_num("n1", n1)
    m1_v = _require_finite_num("m1", m1)
    n2_v = _require_finite_num("n2", n2)
    m2_v = _require_finite_num("m2", m2)
    gs = _require_grid_size(grid_size)
    sig = _require_finite_num("sigma", sigma, positive=True)
    coords = np.linspace(-1.0, 1.0, gs, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    z1 = np.cos(n1_v * math.pi * xx) * np.cos(m1_v * math.pi * yy) - np.cos(m1_v * math.pi * xx) * np.cos(n1_v * math.pi * yy)
    z2 = np.cos(n2_v * math.pi * xx) * np.cos(m2_v * math.pi * yy) + np.cos(m2_v * math.pi * xx) * np.cos(n2_v * math.pi * yy)
    z = 0.65 * z1 + 0.35 * z2
    return np.exp(-(z * z) / (sig * sig))


def kloster_renyi_entropy(p: np.ndarray, alpha: float = 2.0) -> float:
    """Pure-NumPy Kloster Renyi entropy H_alpha(p) via exact Lebesgue power integral of A_tau(p).

    Uses natural log (nats): for alpha=2.0, H_2(p) = -ln(sum(p_i^2)).
    """
    alpha_v = _require_finite_num("alpha", alpha, positive=True)
    arr = np.asarray(p, dtype=np.float64).ravel()
    vals = arr[np.isfinite(arr) & (arr > 0.0)]
    if vals.size == 0:
        return 0.0
    total = float(vals.sum())
    if total <= 0.0:
        return 0.0
    vals = vals / total
    if abs(alpha_v - 1.0) < 1e-12:
        return float(-np.sum(vals * np.log(vals)))
    s = np.sort(vals)
    prev = np.empty_like(s)
    prev[0] = 0.0
    prev[1:] = s[:-1]
    heights = np.arange(s.size, 0, -1, dtype=np.float64)
    m_alpha = float(np.sum(heights * (np.power(s, alpha_v) - np.power(prev, alpha_v))))
    return float(math.log(max(m_alpha, 1e-300)) / (1.0 - alpha_v))


def render_phoneme_cymatics(
    phoneme: PhonemeSpec | str,
    f0_hz: float = 232.0,
    grid_size: int = 64,
) -> dict[str, Any]:
    """Generate a Chladni plate + Kloster A_tau dispersion & H_2 measurement for one phoneme."""
    f0_v = _require_finite_num("f0_hz", f0_hz, positive=True)
    gs = _require_grid_size(grid_size)
    spec = PHONEME_INVENTORY[phoneme] if isinstance(phoneme, str) else phoneme
    n1, m1, n2, m2 = phoneme_to_chladni_modes(spec, f0_hz=f0_v)
    plate = chladni_sand_plate(n1, m1, n2, m2, grid_size=gs)
    probs = plate / (float(plate.sum()) + 1e-12)
    tau = 1.0 / float(gs * gs)
    a_tau = int(np.sum(probs > tau))
    h2 = kloster_renyi_entropy(probs, alpha=2.0)
    return {
        "phoneme": spec.symbol,
        "ipa": spec.ipa,
        "f0_hz": f0_v,
        "modes": (n1, m1, n2, m2),
        "grid_size": gs,
        "plate": plate,
        "kloster_a_tau": a_tau,
        "kloster_fill_fraction": round(a_tau / float(gs * gs), 4),
        "kloster_h2": round(h2, 6),
    }


def gem_woven_diamond_mask(grid_size: int = 64) -> np.ndarray:
    """Parametric concentric GEM woven diamond lattice matching Digital Research VDI raster style."""
    gs = _require_grid_size(grid_size)
    if gs % 16 != 0:
        raise ValueError("grid_size must be a positive multiple of 16 for 16-bit VDI planes")
    coords = np.arange(gs, dtype=np.int32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    cx = (gs - 1) / 2.0
    cy = (gs - 1) / 2.0
    dist = np.abs(xx - cx) + np.abs(yy - cy)
    inside = (dist <= 0.42 * gs) & (xx >= 4) & (xx < gs - 4) & (yy >= 4) & (yy < gs - 4)
    weave = ((xx + yy) % 4 == 0) ^ ((xx - yy) % 6 == 0)
    rings = np.isin(np.round(dist).astype(np.int32), [6, 12, 18, 24])
    return (inside & (weave | rings)).astype(np.uint8)


def encode_gem_3bitplane_raster(
    chladni_grid: np.ndarray,
    formant_strength: float = 0.65,
) -> dict[str, Any]:
    """Encode a square Chladni plate (side % 16 == 0) into 3 MSB-first 16-bit GEM VDI bitplanes."""
    fs_v = _require_finite_num("formant_strength", formant_strength)
    try:
        arr = np.asarray(chladni_grid, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"chladni_grid must be numeric: {exc}") from exc
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] <= 0 or arr.shape[0] % 16 != 0:
        raise ValueError("chladni_grid must be square with side divisible by 16")
    if not np.all(np.isfinite(arr)):
        raise ValueError("chladni_grid must contain only finite values")
    size = int(arr.shape[0])
    words_per_row = size // 16
    diamond = gem_woven_diamond_mask(size)

    p1 = (arr > 0.52).astype(np.uint8)
    p2 = ((arr > 0.26) & (arr <= 0.72)).astype(np.uint8)
    thresh3 = max(0.12, 0.36 - 0.20 * fs_v)
    p3 = (((arr > thresh3) & (diamond > 0)) | ((arr > 0.78) & (diamond > 0))).astype(np.uint8)

    planes_out: list[list[int]] = []
    for plane in (p1, p2, p3):
        words: list[int] = []
        for row in range(size):
            for w_idx in range(words_per_row):
                bits = plane[row, w_idx * 16:(w_idx + 1) * 16]
                val = 0
                for b in bits:
                    val = (val << 1) | int(b)
                words.append(val)
        planes_out.append(words)

    payload: dict[str, Any] = {
        "contract": CYMATICS_CONTRACT,
        "width": size,
        "height": size,
        "bitplanes": 3,
        "words_per_row": words_per_row,
        "planes": planes_out,
    }
    payload["raster_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def decode_gem_3bitplane_raster(raster_dict: dict[str, Any]) -> np.ndarray:
    """Decode 3 MSB-first 16-bit VDI word bitplanes back into a uint8 array of shape (3, H, W)."""
    if not isinstance(raster_dict, dict):
        raise ValueError("raster_dict must be a dictionary")
    if "raster_sha256" in raster_dict and raster_dict["raster_sha256"] is not None:
        check_payload = {k: v for k, v in raster_dict.items() if k != "raster_sha256"}
        expected_sha = hashlib.sha256(
            json.dumps(check_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if str(raster_dict["raster_sha256"]) != expected_sha:
            raise ValueError(
                f"GEM raster SHA-256 mismatch: expected {expected_sha}, got {raster_dict['raster_sha256']}"
            )
    w = _require_grid_size(raster_dict.get("width"), "width")
    h = _require_grid_size(raster_dict.get("height"), "height")
    wpr = _require_positive_int("words_per_row", raster_dict.get("words_per_row"))
    if w % 16 != 0 or wpr != w // 16:
        raise ValueError(f"invalid width/words_per_row geometry: width={w}, words_per_row={wpr}")
    planes_raw = raster_dict.get("planes")
    if not isinstance(planes_raw, (list, tuple)) or len(planes_raw) != 3:
        raise ValueError("planes must contain exactly 3 bitplanes")
    decoded: list[np.ndarray] = []
    for p_words in planes_raw:
        if not isinstance(p_words, (list, tuple)) or len(p_words) != h * wpr:
            raise ValueError(f"bitplane must contain {h * wpr} words")
        grid = np.zeros((h, w), dtype=np.uint8)
        idx = 0
        for row in range(h):
            for w_idx in range(wpr):
                raw_word = p_words[idx]
                if isinstance(raw_word, (bool, np.bool_)) or not isinstance(raw_word, (int, np.integer)):
                    raise ValueError(f"bitplane word must be an integer, got {raw_word!r}")
                word = int(raw_word)
                idx += 1
                for bit_pos in range(16):
                    grid[row, w_idx * 16 + bit_pos] = (word >> (15 - bit_pos)) & 1
        decoded.append(grid)
    return np.stack(decoded, axis=0)


def compute_formant_waterfall(
    mono_audio: np.ndarray,
    sr: int = 24000,
    sample_rate: int | None = None,
    max_hz: float = 4200.0,
    n_fft: int = 2048,
    hop: int = 512,
    max_frames: int = 120,
) -> dict[str, Any]:
    """Compute a smooth STFT magnitude (dB) waterfall across time and frequency."""
    sr_raw = sample_rate if sample_rate is not None else sr
    for pname, pval in (("sr", sr_raw), ("n_fft", n_fft), ("hop", hop), ("max_frames", max_frames)):
        if isinstance(pval, (bool, np.bool_)) or not isinstance(pval, (int, np.integer)) or int(pval) <= 0:
            raise ValueError(f"{pname} must be a positive integer, got {pval!r}")
    eff_sr = int(sr_raw)
    n_fft = int(n_fft)
    hop = int(hop)
    max_frames = int(max_frames)
    if eff_sr > MAX_WATERFALL_SR:
        raise ValueError(f"sr must be <= {MAX_WATERFALL_SR}, got {eff_sr}")
    if n_fft > MAX_WATERFALL_N_FFT:
        raise ValueError(f"n_fft must be <= {MAX_WATERFALL_N_FFT}, got {n_fft}")
    if hop > MAX_WATERFALL_HOP:
        raise ValueError(f"hop must be <= {MAX_WATERFALL_HOP}, got {hop}")
    if max_frames > MAX_WATERFALL_FRAMES:
        raise ValueError(f"max_frames must be <= {MAX_WATERFALL_FRAMES}, got {max_frames}")
    if (
        isinstance(max_hz, bool)
        or not isinstance(max_hz, (int, float, np.integer, np.floating))
        or not math.isfinite(float(max_hz))
        or float(max_hz) <= 0.0
    ):
        raise ValueError(f"max_hz must be a positive finite number, got {max_hz!r}")
    x = np.asarray(mono_audio, dtype=np.float64).ravel()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    window = np.hanning(n_fft)
    frames = list(range(0, max(1, len(x) - n_fft + 1), hop))
    if len(frames) > max_frames:
        sel = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[i] for i in sel]

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(eff_sr))
    f_mask = freqs <= float(max_hz)
    freqs_sel = freqs[f_mask]
    specs = []
    for start in frames:
        seg = x[start:start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * window))[f_mask]
        db = 20.0 * np.log10(np.maximum(mag, 1e-6))
        specs.append(db)

    mat = np.asarray(specs, dtype=np.float64)
    times = np.asarray(frames, dtype=np.float64) / float(eff_sr)
    return {
        "times": times,
        "freqs": freqs_sel,
        "db_matrix": mat,
    }
