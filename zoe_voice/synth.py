"""Creative Synthesizers: Atari/DOS YM2149 PSG, Glass Harmonica, Vocoder Choir & Hybrid Creatures.

Pure NumPy + SciPy + Python stdlib (zero PyTorch, zero external network calls).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ._phonetics import text_to_phonemes
from .cymatics import phoneme_to_chladni_modes
from .dsp import MAX_VOCODE_BANDS, SR, limit, normalize, vocode
from .singing import midi_to_hz, synthesize_choral, synthesize_expressive_voice_note

SYNTH_PRESETS: tuple[str, ...] = (
    "atari-psg",
    "glass-harmonica",
    "vocoder-choir",
    "hybrid-creature",
)

MAX_SYNTH_DURATION_S = 600.0
MAX_SYNTH_SR = 384_000
MAX_SYNTH_SAMPLES = 30_000_000


def _require_finite_num(
    name: str,
    val: Any,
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


def _require_int_param(name: str, val: Any, *, positive: bool = False) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    iv = int(val)
    if positive and iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _require_sr(val: Any, name: str = "sr") -> int:
    sr_i = _require_int_param(name, val, positive=True)
    if sr_i > MAX_SYNTH_SR:
        raise ValueError(f"{name} must be <= {MAX_SYNTH_SR}, got {sr_i}")
    return sr_i


def _normalize_note_events(note_events: Sequence[Any], bpm: float) -> list[dict[str, float]]:
    bpm_v = _require_finite_num("bpm", bpm, strictly_positive=True)
    beat_sec = 60.0 / max(20.0, bpm_v)
    out: list[dict[str, float]] = []
    cursor = 0.0
    for ev in note_events:
        if isinstance(ev, dict):
            if "start_sec" in ev and "duration_sec" in ev:
                st = _require_finite_num("start_sec", ev["start_sec"], non_negative=True)
                dur = _require_finite_num("duration_sec", ev["duration_sec"], strictly_positive=True)
            else:
                beats = _require_finite_num("beats", ev.get("beats", 0.5), strictly_positive=True)
                dur = beats * beat_sec
                st = _require_finite_num("start_sec", ev.get("start_sec", cursor), non_negative=True)
                cursor = st + dur
            note = int(round(_require_finite_num("midi_note", ev.get("midi_note", ev.get("note", 69)))))
            vel = int(round(_require_finite_num("velocity", ev.get("velocity", 96))))
        elif isinstance(ev, (tuple, list)):
            if len(ev) >= 3:
                note = int(round(_require_finite_num("midi_note", ev[0])))
                st = _require_finite_num("start_sec", ev[1], non_negative=True)
                dur = _require_finite_num("duration_sec", ev[2], strictly_positive=True)
                vel = int(round(_require_finite_num("velocity", ev[3]))) if len(ev) >= 4 else 96
            elif len(ev) == 2:
                note = int(round(_require_finite_num("midi_note", ev[0])))
                dur = _require_finite_num("beats", ev[1], strictly_positive=True) * beat_sec
                st = cursor
                cursor += dur
                vel = 96
            else:
                raise ValueError(f"invalid note event tuple: {ev!r}")
        else:
            raise TypeError(f"unsupported note event type: {type(ev).__name__}")
        eff_dur = max(0.03, dur)
        if not math.isfinite(eff_dur) or eff_dur > MAX_SYNTH_DURATION_S:
            raise ValueError(f"event duration_sec ({eff_dur:.2f}s) exceeds maximum {MAX_SYNTH_DURATION_S}s")
        if not math.isfinite(st + eff_dur) or (st + eff_dur) > MAX_SYNTH_DURATION_S:
            raise ValueError(f"event end time ({st + eff_dur:.2f}s) exceeds maximum {MAX_SYNTH_DURATION_S}s")
        out.append({
            "start_sec": st,
            "duration_sec": eff_dur,
            "midi_note": float(np.clip(note, 0, 127)),
            "velocity": float(np.clip(vel, 1, 127)),
        })
    return out


def synthesize_atari_psg(
    note_events: Sequence[Any],
    sr: int = SR,
    bpm: float = 120.0,
) -> np.ndarray:
    """Atari ST YM2149 / MS-DOS PSG odd-harmonic square+triangle synthesizer."""
    sr = _require_sr(sr, "sr")
    bpm = _require_finite_num("bpm", bpm, strictly_positive=True)
    if not note_events:
        n_empty = max(1, int(0.25 * sr))
        if n_empty > MAX_SYNTH_SAMPLES:
            raise ValueError(f"sample count ({n_empty}) exceeds maximum {MAX_SYNTH_SAMPLES}")
        return np.zeros(n_empty, dtype=np.float32)

    events = _normalize_note_events(note_events, bpm=bpm)
    total_sec = max(e["start_sec"] + e["duration_sec"] for e in events) + 0.20
    if not math.isfinite(total_sec) or total_sec > MAX_SYNTH_DURATION_S:
        raise ValueError(f"total duration ({total_sec:.2f}s) exceeds maximum {MAX_SYNTH_DURATION_S}s")
    n_samples = max(16, int(math.ceil(total_sec * sr)))
    if n_samples > MAX_SYNTH_SAMPLES:
        raise ValueError(f"sample count ({n_samples}) exceeds maximum {MAX_SYNTH_SAMPLES}")
    buf = np.zeros(n_samples, dtype=np.float64)

    for ev in events:
        st = max(0, int(round(ev["start_sec"] * sr)))
        dur = ev["duration_sec"]
        length = min(n_samples - st, int(round(dur * sr)))
        if length <= 8 or st >= n_samples:
            continue
        freq = midi_to_hz(ev["midi_note"])
        vel = ev["velocity"] / 127.0
        t = np.arange(length, dtype=np.float64) / float(sr)
        phase = 2.0 * math.pi * freq * t
        psg = (
            0.66 * np.sin(phase)
            + 0.22 * np.sin(3.0 * phase)
            + 0.12 * np.sin(5.0 * phase)
        )
        atk = np.minimum(t / 0.008, 1.0)
        rel = np.minimum(np.maximum(dur - t, 0.0) / 0.028, 1.0)
        env = atk * rel * (0.45 + 0.55 * np.exp(-2.8 * t))
        buf[st:st + length] += psg * env * (0.36 * vel)

    buf = np.nan_to_num(buf, nan=0.0, posinf=0.0, neginf=0.0)
    peak = max(float(np.max(np.abs(buf))), 1e-6)
    if peak > 0.85:
        buf *= 0.85 / peak
    return buf.astype(np.float32)


def _parse_glass_modes(modes: Any) -> list[dict[str, Any]]:
    defaults = [
        {"n": 2, "m": 5, "vowel": "AA"},
        {"n": 3, "m": 4, "vowel": "IY"},
        {"n": 1, "m": 3, "vowel": "OW"},
    ]
    if not modes or not isinstance(modes, Sequence) or isinstance(modes, (str, bytes)):
        return defaults
    out: list[dict[str, Any]] = []
    for idx in range(3):
        d = defaults[idx]
        if idx < len(modes):
            src = modes[idx]
            if isinstance(src, dict):
                n = int(src.get("n", d["n"]))
                m = int(src.get("m", d["m"]))
                vow = str(src.get("vowel", d["vowel"])).upper()[:2]
            elif isinstance(src, (tuple, list)) and len(src) >= 2:
                n, m = int(src[0]), int(src[1])
                vow = str(src[2]).upper()[:2] if len(src) >= 3 else d["vowel"]
            else:
                n, m, vow = d["n"], d["m"], d["vowel"]
        else:
            n, m, vow = d["n"], d["m"], d["vowel"]
        out.append({
            "n": max(1, min(8, n)),
            "m": max(1, min(9, m)),
            "vowel": vow if vow in ("AA", "IY", "UW", "EH", "OW") else d["vowel"],
        })
    return out


def synthesize_glass_harmonica(
    modes: Sequence[Any] | None = None,
    duration_s: float = 2.0,
    sr: int = SR,
    pulses: int = 3,
    sigma: float = 0.0,
) -> np.ndarray:
    """3-voice Chladni-mode Glass Harmonica harmonic synth + polyrhythmic chimes."""
    sr = _require_sr(sr, "sr")
    dur_in = _require_finite_num("duration_s", duration_s, strictly_positive=True)
    if dur_in > MAX_SYNTH_DURATION_S:
        raise ValueError(f"duration_s ({dur_in:.2f}s) exceeds maximum {MAX_SYNTH_DURATION_S}s")
    pulses_i = _require_int_param("pulses", pulses)
    sigma_v = _require_finite_num("sigma", sigma)
    dur = max(0.20, dur_in)
    voices = _parse_glass_modes(modes)
    n_total = max(64, int(round((dur + 0.25) * sr)))
    if n_total > MAX_SYNTH_SAMPLES:
        raise ValueError(f"sample count ({n_total}) exceeds maximum {MAX_SYNTH_SAMPLES}")
    mono = np.zeros(n_total, dtype=np.float64)
    rng = np.random.default_rng(20260316)

    base_midi = (74, 69, 62)
    tract_scales = (0.96, 1.12, 1.28)
    vib_depth = max(6.0, 18.0 - 2.5 * max(0.0, min(4.0, sigma_v)))

    for idx, spec in enumerate(voices):
        shift = int(round((spec["n"] + spec["m"]) * 0.4 - 3.0))
        midi = base_midi[idx] + shift
        note = synthesize_expressive_voice_note(
            midi,
            dur,
            spec["vowel"],
            sr=sr,
            tract_scale=tract_scales[idx],
            vibrato_depth_cents=vib_depth,
            breath_amount=0.04,
            rng=rng,
        )
        # Add delicate spun-glass rim harmonic partials
        t_note = np.arange(len(note), dtype=np.float64) / float(sr)
        f_rim = midi_to_hz(midi)
        atk = np.minimum(t_note / 0.08, 1.0)
        rel = np.minimum(np.maximum(dur - t_note, 0.0) / 0.14, 1.0)
        rim = (0.55 * np.sin(2.0 * math.pi * f_rim * t_note) + 0.22 * np.sin(4.0 * math.pi * f_rim * t_note)) * atk * rel * 0.16
        seg = min(n_total, len(note))
        mono[:seg] += 0.32 * note[:seg] + rim[:seg]

    # Polyrhythmic crystalline chimes
    count = max(2, min(8, pulses_i))
    for i in range(count):
        start = int((i * dur / count) * sr)
        seg_n = min(n_total - start, int(0.55 * sr))
        if seg_n <= 32:
            continue
        t = np.arange(seg_n, dtype=np.float64) / float(sr)
        freq = 1174.66 if i % 2 == 0 else 880.0
        tone = 0.08 * np.sin(2.0 * math.pi * freq * t) * np.exp(-6.2 * t)
        mono[start:start + seg_n] += tone

    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    peak = max(float(np.max(np.abs(mono))), 1e-6)
    if peak > 0.88:
        mono *= 0.88 / peak
    return mono.astype(np.float32)


def crossbreed_animals(
    species_a: str,
    species_b: str,
    ratio: float = 0.5,
    backend: str = "native",
    seed: int = 0,
) -> dict[str, Any]:
    """Crossbreed two animal voice genomes cleanly using `native.crossover` or `anatomy.crossover`."""
    seed = _require_int_param("seed", seed)
    r_f = _require_finite_num("ratio", ratio)
    w = float(np.clip(r_f, 0.0, 1.0))
    be = str(backend).strip().lower()
    if be in ("anatomy", "body", "zoe-body"):
        from . import anatomy
        ga = anatomy.animal(species_a)
        gb = anatomy.animal(species_b)
        crossed = anatomy.crossover(ga, gb, seed=seed)
        blended = {}
        for k in anatomy.ALL_BODY_GENES:
            # Blend crossover jitter gently around ratio-weighted interpolation
            det = float(ga[k]) * (1.0 - w) + float(gb[k]) * w
            blended[k] = 0.75 * det + 0.25 * float(crossed[k])
        for k in anatomy.BODY_FLAGS:
            blended[k] = bool(crossed[k])
        blended["lineage"] = f"hybrid:{species_a}x{species_b}(ratio={w:.2f},seed={seed})"
        return {
            "name": f"hybrid:{species_a}x{species_b}",
            "backend": "anatomy",
            "species_a": species_a,
            "species_b": species_b,
            "ratio": w,
            "seed": int(seed),
            "genome": blended,
            "lineage": blended["lineage"],
            "base_f0": round(blended["fold_pitch_hz"], 1),
            "about": f"Crossbred body anatomy ({species_a} x {species_b}, ratio={w:.2f})",
        }

    from . import native
    ga = native.animal(species_a)
    gb = native.animal(species_b)
    crossed = native.crossover(ga, gb, seed=seed)
    blended = {}
    for k in native.ALL_GENES:
        det = float(ga[k]) * (1.0 - w) + float(gb[k]) * w
        blended[k] = 0.75 * det + 0.25 * float(crossed[k])
    for k in native.FLAGS:
        blended[k] = bool(crossed[k])
    blended["lineage"] = f"hybrid:{species_a}x{species_b}(ratio={w:.2f},seed={seed})"
    return {
        "name": f"hybrid:{species_a}x{species_b}",
        "backend": "native",
        "species_a": species_a,
        "species_b": species_b,
        "ratio": w,
        "seed": int(seed),
        "genome": blended,
        "lineage": blended["lineage"],
        "base_f0": round(blended["pitch_hz"], 1),
        "about": f"Crossbred native genome ({species_a} x {species_b}, ratio={w:.2f})",
    }


def _text_to_psg_notes(text: str, bpm: float = 120.0) -> list[dict[str, float]]:
    parsed = text_to_phonemes(text or "hello zoe")
    syls = parsed["syllables"] or [["HH", "EH"], ["L", "OW"]]
    scale = (60, 64, 67, 69, 72, 69, 67, 64)
    beat_sec = 60.0 / max(20.0, float(bpm))
    notes = []
    t = 0.0
    for i, _ in enumerate(syls):
        dur = (0.65 if i + 1 == len(syls) else 0.42) * beat_sec
        notes.append({
            "start_sec": t,
            "duration_sec": dur * 0.90,
            "midi_note": scale[i % len(scale)],
            "velocity": 100,
        })
        t += dur
    return notes


def render_creative_preset(
    preset: str,
    text_or_notes: Any = "Hello, I am Zoe.",
    sr: int = SR,
    seed: int = 0,
    **kwargs,
) -> dict[str, Any]:
    """Render any of the 4 creative `SYNTH_PRESETS` and return a structured result dict."""
    sr = _require_sr(sr, "sr")
    seed = _require_int_param("seed", seed)
    key = str(preset).strip().lower()
    if key not in SYNTH_PRESETS:
        raise ValueError(f"unknown synth preset '{preset}'; choose from {SYNTH_PRESETS}")

    if key == "atari-psg":
        bpm = _require_finite_num("bpm", kwargs.get("bpm", 120.0), strictly_positive=True)
        if isinstance(text_or_notes, str):
            events = _text_to_psg_notes(text_or_notes, bpm=bpm)
        else:
            events = list(text_or_notes or [])
        audio = synthesize_atari_psg(events, sr=sr, bpm=bpm)
        return {"preset": key, "audio": limit(audio, 0.92), "sr": sr, "note_count": len(events)}

    if key == "glass-harmonica":
        dur = _require_finite_num("duration_s", kwargs.get("duration_s", 2.0), strictly_positive=True)
        if dur > MAX_SYNTH_DURATION_S:
            raise ValueError(f"duration_s ({dur:.2f}s) exceeds maximum {MAX_SYNTH_DURATION_S}s")
        if isinstance(text_or_notes, str):
            parsed = text_to_phonemes(text_or_notes or "zoe")
            phs = parsed["phonemes_only"] or ["IY", "AA", "OW"]
            vow_cycle = ("AA", "IY", "OW")
            modes = []
            for idx in range(3):
                sym = phs[idx % len(phs)]
                n1, m1, _, _ = phoneme_to_chladni_modes(sym)
                modes.append({"n": n1, "m": m1, "vowel": vow_cycle[idx]})
        else:
            modes = text_or_notes
        audio = synthesize_glass_harmonica(modes=modes, duration_s=dur, sr=sr)
        return {"preset": key, "audio": limit(audio, 0.92), "sr": int(sr), "modes": _parse_glass_modes(modes)}

    if key == "vocoder-choir":
        from . import native
        n_bands = _require_int_param("n_bands", kwargs.get("n_bands", 28), positive=True)
        if n_bands > MAX_VOCODE_BANDS:
            raise ValueError(f"n_bands must be <= {MAX_VOCODE_BANDS}, got {n_bands}")
        dry = _require_finite_num("dry", kwargs.get("dry", 0.12), non_negative=True)
        raw_text = str(text_or_notes).strip() if text_or_notes is not None else ""
        if not raw_text or not text_to_phonemes(raw_text)["phonemes_only"]:
            text = "Hello, I am Zoe."
        else:
            text = raw_text
        mod = native.synthesize(text, native.native(), sr=sr, seed=seed)
        chord = str(kwargs.get("chord", "Cmaj7"))
        choral = synthesize_choral(phrase=text, chord=chord, sr=sr, seed=seed)
        car = choral["audio"].mean(axis=1)
        y = vocode(mod, car, sr=sr, n_bands=n_bands, nfft=1024, dry=dry)
        y = limit(np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0), 0.92).astype(np.float32)
        return {"preset": key, "audio": y, "sr": int(sr), "chord": chord, "kloster_h2": choral["kloster_h2"]}

    # "hybrid-creature"
    species_a = str(kwargs.get("species_a", "cat"))
    species_b = str(kwargs.get("species_b", "songbird"))
    ratio = kwargs.get("ratio", 0.5)
    be = str(kwargs.get("backend", "native"))
    hybrid = crossbreed_animals(species_a, species_b, ratio=ratio, backend=be, seed=seed)
    raw_text = text_or_notes.strip() if isinstance(text_or_notes, str) else ""
    if not raw_text or not text_to_phonemes(raw_text)["phonemes_only"]:
        text = "Hello, curious creature."
    else:
        text = raw_text
    if hybrid["backend"] == "anatomy":
        from . import anatomy
        audio = anatomy.synthesize(text, hybrid["genome"], sr=sr, seed=seed)
    else:
        from . import native
        audio = native.synthesize(text, hybrid["genome"], sr=sr, seed=seed)
    audio = limit(np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0), 0.92).astype(np.float32)
    return {
        "preset": key,
        "audio": audio,
        "sr": int(sr),
        "lineage": hybrid["lineage"],
        "genome": hybrid["genome"],
    }
