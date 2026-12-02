"""Zoe's Singing, 4-Part SATB Choral Harmony & Woodworth 3D Binaural Spatial Engine.

Pure NumPy + SciPy + Python stdlib (zero PyTorch, zero external network calls).
Features:
  - Lyrical singing synthesis (`sing_song`) with built-in repertoire ("zoe", "daisy", "vowels")
    and custom lyrics, supporting both `native` (Rosenberg-Klatt + 5-formant cascade) and
    `anatomy` (`zoe-body` Kelly-Lochbaum physical vocal tract with pitch contours).
  - Consonant cap <= 38% of note duration, sustained vowel nuclei >= 0.08 s, 5.3 Hz +-18c
    vibrato, 38 ms portamento, 22 ms coarticulation, optional Rhodes-chime harmony bed.
  - Woodworth 3D binaural spatializer (ITD, pinna elevation notch, head-shadow ILD,
    5 early reflections, 4-comb/2-allpass Schroeder reverb) scaled for sr=24000 & 44100.
  - 4-part SATB choral synthesizer (`synthesize_choral`) with tract scaling (0.96..1.44),
    Kloster Renyi H_2 tension, +18 ms pocket swing, 3:2 chimes, and cathedral reverb.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import signal

from ._phonetics import PHONEME_INVENTORY, text_to_phonemes
from .cymatics import kloster_renyi_entropy, render_phoneme_cymatics
from .dsp import SR, fade, normalize, squeeze

MIN_SONG_BPM = 20.0
MAX_SONG_BPM = 1000.0
MAX_SONG_DURATION_S = 600.0
MAX_SONG_SR = 384_000
MAX_SONG_SAMPLES = 30_000_000


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid {name}: {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _require_int_param(val: Any, name: str, *, positive: bool = False) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    iv = int(val)
    if positive and iv <= 0:
        raise ValueError(f"{name} must be > 0, got {iv}")
    return iv


def _require_sr(val: Any, name: str = "sr") -> int:
    sr_i = _require_int_param(val, name, positive=True)
    if sr_i > MAX_SONG_SR:
        raise ValueError(f"{name} must be <= {MAX_SONG_SR}, got {sr_i}")
    return sr_i


def midi_to_hz(midi_note: int | float) -> float:
    mv = _require_finite_float(midi_note, "midi_note")
    if mv < 0.0 or mv > 127.0:
        raise ValueError(f"midi_note must be in [0, 127], got {midi_note!r}")
    return 440.0 * (2.0 ** ((mv - 69.0) / 12.0))


def _smooth_step(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _one_pole_resonator_coeffs(freq_hz: float, bw_hz: float, sr: int) -> tuple[float, float, float]:
    f = float(np.clip(freq_hz, 80.0, 0.44 * sr))
    bw = float(np.clip(bw_hz, 36.0, 3200.0))
    r = min(0.997, max(0.05, math.exp(-math.pi * bw / float(sr))))
    theta = 2.0 * math.pi * f / float(sr)
    a1 = -2.0 * r * math.cos(theta)
    a2 = r * r
    b0 = max(1e-5, 1.0 + a1 + a2)
    return b0, a1, a2


def _bandpass_noise_coeffs(center_hz: float, bw_hz: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    f = float(np.clip(center_hz, 180.0, 0.44 * sr))
    bw = float(np.clip(bw_hz, 140.0, 5000.0))
    r = min(0.995, max(0.15, math.exp(-math.pi * bw / float(sr))))
    theta = 2.0 * math.pi * f / float(sr)
    a1 = -2.0 * r * math.cos(theta)
    a2 = r * r
    gain = max(1e-4, (1.0 - r * r) * abs(math.sin(theta)) * 0.55)
    return np.array([gain, 0.0, -gain], dtype=np.float64), np.array([1.0, a1, a2], dtype=np.float64)


def _rosenberg_glottal_wave(phase: np.ndarray, open_quotient: float = 0.62, speed_ratio: float = 0.72) -> np.ndarray:
    ph = np.mod(phase, 1.0)
    tp = open_quotient * speed_ratio
    g = np.zeros_like(ph, dtype=np.float64)
    open_mask = ph < tp
    close_mask = (ph >= tp) & (ph < open_quotient)
    g[open_mask] = 0.5 * (1.0 - np.cos(math.pi * ph[open_mask] / max(tp, 1e-6)))
    g[close_mask] = np.cos(0.5 * math.pi * (ph[close_mask] - tp) / max(open_quotient - tp, 1e-6))
    return g


# ---------------------------------------------------------------------------
# Built-In Songs ("zoe", "daisy", "vowels")
# ---------------------------------------------------------------------------
BUILT_IN_SONGS: dict[str, dict[str, Any]] = {
    "zoe": {
        "title": "Imagination, Meet Geometry (Zoe Original Soprano Song)",
        "bpm": 104.0,
        "chords": [
            (48, 52, 55),  # C3 E3 G3
            (45, 52, 57),  # A2 E3 A3
            (41, 48, 53),  # F2 C3 F3
            (43, 47, 50),  # G2 B2 D3
        ],
        "score": [
            ("hello", 64, 0.75),
            ("am", 64, 0.25),
            ("zoe", 67, 1.50),
            ("_REST_", 67, 0.50),
            ("i", 67, 0.50),
            ("ma", 69, 0.50),
            ("gi", 71, 0.50),
            ("na", 72, 1.00),
            ("tion", 71, 0.50),
            ("meet", 69, 0.75),
            ("ge", 67, 0.50),
            ("o", 69, 0.50),
            ("me", 67, 0.50),
            ("try", 64, 1.50),
            ("_REST_", 64, 0.50),
            ("sound", 65, 0.75),
            ("turns", 67, 0.75),
            ("sand", 69, 1.00),
            ("to", 67, 0.50),
            ("star", 72, 1.00),
            ("light", 71, 1.00),
            ("sing", 69, 0.75),
            ("ing", 67, 0.50),
            ("free", 69, 1.00),
            ("in", 64, 0.50),
            ("har", 65, 0.50),
            ("mo", 67, 0.50),
            ("ny", 72, 2.00),
        ],
        "syllable_phonemes": {
            "hello": ("HH", "EH", "L", "OW"),
            "am": ("AE", "M"),
            "zoe": ("Z", "OW", "IY"),
            "i": ("IH",),
            "ma": ("M", "AE"),
            "gi": ("JH", "IH"),
            "na": ("N", "EY"),
            "tion": ("SH", "AX", "N"),
            "meet": ("M", "IY", "T"),
            "ge": ("JH", "IY"),
            "o": ("AA",),
            "me": ("M", "AX"),
            "try": ("T", "R", "IY"),
            "sound": ("S", "AW", "N", "D"),
            "turns": ("T", "ER", "N", "Z"),
            "sand": ("S", "AE", "N", "D"),
            "to": ("T", "UW"),
            "star": ("S", "T", "AA", "R"),
            "light": ("L", "AY", "T"),
            "sing": ("S", "IH", "NG"),
            "ing": ("IH", "NG"),
            "free": ("F", "R", "IY"),
            "in": ("IH", "N"),
            "har": ("HH", "AA", "R"),
            "mo": ("M", "AX"),
            "ny": ("N", "IY"),
        },
    },
    "daisy": {
        "title": "Daisy Bell (1892 Public Domain — IBM 7094 & Songs of the IBM Homage)",
        "bpm": 128.0,
        "chords": [
            (43, 47, 50),
            (48, 52, 55),
            (45, 52, 57),
            (43, 47, 50),
        ],
        "score": [
            ("dai", 74, 1.5),
            ("sy", 71, 1.5),
            ("dai", 67, 1.5),
            ("sy", 62, 1.5),
            ("give", 64, 0.5),
            ("me", 66, 0.5),
            ("your", 67, 0.5),
            ("an", 64, 1.0),
            ("swer", 67, 0.5),
            ("do", 62, 2.5),
            ("_REST_", 62, 0.5),
            ("im", 69, 1.5),
            ("half", 74, 1.5),
            ("cra", 71, 1.5),
            ("zy", 67, 1.5),
            ("all", 64, 0.5),
            ("for", 66, 0.5),
            ("the", 67, 0.5),
            ("love", 69, 1.0),
            ("of", 71, 0.5),
            ("you", 69, 2.5),
        ],
        "syllable_phonemes": {
            "dai": ("D", "EY"),
            "sy": ("Z", "IY"),
            "give": ("G", "IH", "V"),
            "me": ("M", "IY"),
            "your": ("Y", "AO", "R"),
            "an": ("AE", "N"),
            "swer": ("S", "AXR"),
            "do": ("D", "UW"),
            "im": ("AY", "M"),
            "half": ("HH", "AE", "F"),
            "cra": ("K", "R", "EY"),
            "zy": ("Z", "IY"),
            "all": ("AO", "L"),
            "for": ("F", "AO", "R"),
            "the": ("DH", "AX"),
            "love": ("L", "AH", "V"),
            "of": ("AH", "V"),
            "you": ("Y", "UW"),
        },
    },
    "vowels": {
        "title": "Zoe Cardinal Vowels & Cymatics Aria (C4 -> G4 -> C5)",
        "bpm": 96.0,
        "chords": [
            (48, 52, 55),
            (48, 55, 60),
        ],
        "score": [
            ("see", 60, 1.5),
            ("far", 64, 1.5),
            ("zoe", 67, 1.5),
            ("moon", 72, 2.0),
        ],
        "syllable_phonemes": {
            "see": ("S", "IY"),
            "far": ("F", "AA", "R"),
            "zoe": ("Z", "OW", "IY"),
            "moon": ("M", "UW", "N"),
        },
    },
}


def partition_note_phonemes(phs: Sequence[str], total_dur: float) -> list[tuple[str, float, bool]]:
    """Partition note duration across phonemes: consonants capped <= 38%, vowels sustained >= 0.08 s."""
    eff_total = max(0.01, float(total_dur))
    ph_list = [p for p in phs if p in PHONEME_INVENTORY] or ["AA"]
    vowel_indices = [i for i, p in enumerate(ph_list) if PHONEME_INVENTORY[p].kind == "vowel"]
    c_durs: dict[int, float] = {}
    c_total = 0.0
    for i, p in enumerate(ph_list):
        if i not in vowel_indices:
            d = min(0.058, max(0.036, PHONEME_INVENTORY[p].duration_ms / 1200.0))
            c_durs[i] = d
            c_total += d
    if not vowel_indices:
        # Consonant-only input: preserve total note duration proportionally
        scale = eff_total / max(1e-9, c_total)
        return [(p, c_durs[i] * scale, False) for i, p in enumerate(ph_list)]
    if c_total > 0.38 * eff_total and c_total > 0.0:
        scale = (0.38 * eff_total) / c_total
        c_durs = {k: v * scale for k, v in c_durs.items()}
        c_total = sum(c_durs.values())
    v_rem = max(1e-6, eff_total - c_total)
    v_each = v_rem / float(len(vowel_indices))
    out: list[tuple[str, float, bool]] = []
    for i, p in enumerate(ph_list):
        is_v = i in vowel_indices
        out.append((p, v_each if is_v else c_durs[i], is_v))
    return out


def _plan_song_frames(
    song_or_lyrics: str,
    *,
    bpm: float | None = None,
    rhotic: bool = True,
    cot_caught_merger: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    key = song_or_lyrics.strip().lower()
    if bpm is not None:
        eff_bpm_chk = _require_finite_float(bpm, "bpm")
        if eff_bpm_chk < MIN_SONG_BPM or eff_bpm_chk > MAX_SONG_BPM:
            raise ValueError(
                f"bpm must be between {MIN_SONG_BPM} and {MAX_SONG_BPM}, got {bpm!r}"
            )
    score_items: list[tuple[str, int, float, str, int, int]] = []
    if key in BUILT_IN_SONGS:
        song = BUILT_IN_SONGS[key]
        eff_bpm = float(bpm if bpm is not None else song["bpm"])
        beat_sec = 60.0 / eff_bpm
        syl_map = song["syllable_phonemes"]
        for idx, (tok, midi_note, beats) in enumerate(song["score"]):
            score_items.append((tok, int(midi_note), float(beats), tok, idx, idx))
        meta = {"title": song["title"], "song_id": key, "bpm": eff_bpm, "chords": song["chords"]}
    else:
        eff_bpm = float(bpm if bpm is not None else 104.0)
        beat_sec = 60.0 / eff_bpm
        parsed = text_to_phonemes(song_or_lyrics, rhotic=rhotic, cot_caught_merger=cot_caught_merger)
        words_list = parsed["words"] or [{"word": "hello", "syllables": [["HH", "EH"], ["L", "OW"]]}]
        flat_syls: list[tuple[str, list[str], int]] = []
        for w_idx, winfo in enumerate(words_list):
            w_text = str(winfo["word"])
            for syl in winfo["syllables"]:
                flat_syls.append((w_text, list(syl), w_idx))
        if not flat_syls:
            flat_syls = [("hello", ["HH", "EH"], 0), ("hello", ["L", "OW"], 0)]
        pent_notes = (64, 67, 69, 72, 69, 67, 64, 62)
        syl_map = {}
        for idx, (w_text, syl, w_idx) in enumerate(flat_syls):
            k = f"_syl_{idx}"
            syl_map[k] = tuple(syl)
            note = pent_notes[idx % len(pent_notes)]
            beats = 1.0 if idx + 1 == len(flat_syls) else 0.75
            score_items.append((k, note, beats, w_text, w_idx, idx))
        meta = {
            "title": f"Custom Song: {song_or_lyrics[:42]}",
            "song_id": "custom",
            "bpm": eff_bpm,
            "chords": [(48, 52, 55), (43, 47, 50)],
        }

    total_planned_dur = 0.05 + 0.14 + sum(float(beats) * beat_sec for _, _, beats, _, _, _ in score_items)
    if not math.isfinite(total_planned_dur) or total_planned_dur > MAX_SONG_DURATION_S:
        raise ValueError(
            f"planned song duration ({total_planned_dur:.2f}s) exceeds maximum {MAX_SONG_DURATION_S}s"
        )

    midi_events: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = [{"symbol": "SIL", "duration_sec": 0.05, "f0_hz": midi_to_hz(64), "amp": 0.0, "is_singing": True}]
    cursor = 0.05

    for token, midi_note, beats, display_lyric, w_idx, n_idx in score_items:
        total_dur = float(beats) * beat_sec
        if token == "_REST_":
            frames.append({
                "symbol": "SIL",
                "duration_sec": total_dur,
                "f0_hz": midi_to_hz(midi_note),
                "amp": 0.0,
                "is_singing": True,
                "lyric": "_REST_",
                "midi_note": int(midi_note),
            })
            cursor += total_dur
            continue

        phs = list(syl_map.get(token, ("AA",)))
        f0 = midi_to_hz(midi_note)
        midi_events.append({
            "lyric": display_lyric,
            "start_sec": round(cursor, 6),
            "duration_sec": round(total_dur * 0.94, 6),
            "midi_note": int(midi_note),
            "velocity": 100,
            "hz": round(f0, 4),
        })
        cursor += total_dur

        for sym, dur, is_v in partition_note_phonemes(phs, total_dur):
            frames.append({
                "symbol": sym,
                "duration_sec": dur,
                "f0_hz": f0,
                "amp": 1.0 if is_v else 0.78,
                "is_singing": True,
                "lyric": display_lyric,
                "word_idx": w_idx,
                "note_idx": n_idx,
                "midi_note": int(midi_note),
            })

    frames.append({"symbol": "SIL", "duration_sec": 0.14, "f0_hz": midi_to_hz(64), "amp": 0.0, "is_singing": True})
    return frames, midi_events, meta


def _synthesize_native_singing(
    frames: Sequence[dict[str, Any]],
    genome: dict | None = None,
    sr: int = SR,
    seed: int = 2026,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Rosenberg-Klatt + 5-formant cascade singing synthesizer scaled for any sr (24k/44.1k)."""
    from . import native
    sr = _require_sr(sr, "sr")
    seed = _require_int_param(seed, "seed")
    g = native.complete(genome or native.native())
    fscale = np.array([
        g["tract"] * g["f1"],
        g["tract"] * g["f2"],
        g["tract"] * g["f3"],
        g["tract"] * g["f45"],
        g["tract"] * g["f45"],
    ])
    bws = g["bandwidth"]
    rng = np.random.default_rng(seed)

    timeline: list[dict[str, Any]] = []
    cur = 0
    for fr in frames:
        n = max(16, int(round(float(fr["duration_sec"]) * sr)))
        timeline.append({**fr, "start": cur, "end": cur + n, "length": n})
        cur += n

    max_samples = min(MAX_SONG_SAMPLES, int(MAX_SONG_DURATION_S * sr) + max(64, sr))
    if cur > max_samples:
        raise ValueError(
            f"singing sample count ({cur}, {cur / float(sr):.2f}s) exceeds maximum ({max_samples} samples / {MAX_SONG_DURATION_S}s)"
        )

    total_samples = max(64, cur)
    f0_arr = np.zeros(total_samples, dtype=np.float64)
    voicing_env = np.zeros(total_samples, dtype=np.float64)
    amp_env = np.zeros(total_samples, dtype=np.float64)
    formant_traj = np.zeros((5, total_samples), dtype=np.float64)
    bw_traj = np.zeros((5, total_samples), dtype=np.float64)
    noise_env = np.zeros(total_samples, dtype=np.float64)
    nasal_env = np.zeros(total_samples, dtype=np.float64)
    burst_signal = np.zeros(total_samples, dtype=np.float64)

    for idx, seg in enumerate(timeline):
        st, en, length = int(seg["start"]), int(seg["end"]), int(seg["length"])
        sym = str(seg["symbol"])
        f0_target = float(seg["f0_hz"])
        f0_arr[st:en] = f0_target
        amp_env[st:en] = float(seg["amp"])

        if sym == "SIL":
            ref = (760.0, 1400.0, 2780.0, 3850.0, 4700.0)
            rbw = (75.0, 110.0, 160.0, 220.0, 280.0)
            for k in range(5):
                formant_traj[k, st:en] = ref[k] * fscale[k]
                bw_traj[k, st:en] = rbw[k] * bws
            continue

        spec = PHONEME_INVENTORY[sym]
        t_local = np.linspace(0.0, 1.0, length, dtype=np.float64)
        if spec.offglide_formants is not None:
            w = _smooth_step((t_local - 0.28) / 0.56)
            for k in range(3):
                formant_traj[k, st:en] = (spec.formants[k] * (1.0 - w) + spec.offglide_formants[k] * w) * fscale[k]
            for k in range(3, 5):
                formant_traj[k, st:en] = spec.formants[k] * fscale[k]
        elif sym == "HH" and idx + 1 < len(timeline) and timeline[idx + 1]["symbol"] in PHONEME_INVENTORY:
            nxt = PHONEME_INVENTORY[str(timeline[idx + 1]["symbol"])]
            for k in range(5):
                formant_traj[k, st:en] = nxt.formants[k] * fscale[k]
        else:
            for k in range(5):
                formant_traj[k, st:en] = spec.formants[k] * fscale[k]
        for k in range(5):
            bw_traj[k, st:en] = spec.bandwidths[k] * bws
        if spec.nasal_gain > 0.0:
            nasal_env[st:en] = spec.nasal_gain * g["nasal"]

        if spec.category.startswith("plosive") or spec.category.startswith("affricate"):
            cl = int(0.36 * length)
            bn = max(24, min(int(0.011 * sr), max(24, length - cl - 12)))
            bst = st + cl
            ben = min(en, bst + bn)
            if spec.voiced:
                voicing_env[st:bst] = 0.25
                voicing_env[ben:en] = np.linspace(0.45, 1.0, max(1, en - ben))
            else:
                vot = int((spec.vot_ms / 1000.0) * sr)
                voicing_env[ben:en] = np.clip(
                    (np.arange(en - ben) - max(4, vot * 0.5)) / max(12.0, vot * 0.5),
                    0.0,
                    0.75,
                )
            b_n = max(8, ben - bst)
            raw_b = rng.standard_normal(b_n) * np.hanning(b_n)
            fb, fa = _bandpass_noise_coeffs(spec.noise_center_hz, spec.noise_bw_hz, sr)
            burst_signal[bst:ben] = signal.lfilter(fb, fa, raw_b)[: max(0, ben - bst)] * spec.burst_gain
            if spec.category.startswith("affricate"):
                noise_env[bst:en] = spec.noise_gain
            else:
                asp = min(en, ben + int(0.024 * sr))
                noise_env[bst:asp] = spec.noise_gain * np.linspace(1.0, 0.0, max(1, asp - bst))
        else:
            voicing_env[st:en] = 1.0 if spec.voiced else 0.0
            noise_env[st:en] = spec.noise_gain

        # Singing vibrato (5.3 Hz, +-18 cents ramping gently after 130 ms onset)
        if seg.get("is_singing") and spec.kind == "vowel" and (length / float(sr)) > 0.14:
            ts = np.arange(length, dtype=np.float64) / float(sr)
            vib_ramp = _smooth_step((ts - 0.13) / 0.16)
            vib_cents = 18.0 * vib_ramp * np.sin(2.0 * math.pi * 5.3 * ts)
            f0_arr[st:en] = f0_target * np.power(2.0, vib_cents / 1200.0)

    def _box_smooth(arr: np.ndarray, ms: float) -> np.ndarray:
        w_n = max(3, int((ms / 1000.0) * sr) | 1)
        kernel = np.hanning(w_n)
        kernel /= kernel.sum()
        return signal.fftconvolve(arr, kernel, mode="same")

    f0_smooth = np.maximum(_box_smooth(f0_arr, 38.0), 60.0)
    voicing_smooth = np.clip(_box_smooth(voicing_env, 12.0), 0.0, 1.0)
    amp_smooth = np.clip(_box_smooth(amp_env, 14.0), 0.0, 1.2)
    for k in range(5):
        formant_traj[k] = _box_smooth(formant_traj[k], 22.0)
        bw_traj[k] = _box_smooth(bw_traj[k], 22.0)

    bj, aj = signal.butter(1, min(24.0, 0.4 * sr) / (0.5 * sr))
    jit = signal.lfilter(bj, aj, rng.standard_normal(total_samples)) * g["jitter"]
    tt = np.arange(total_samples, dtype=np.float64) / float(sr)
    if g["vibrato"] > 0:
        f0_smooth = f0_smooth * 2.0 ** ((g["vibrato"] / 1200.0) * np.sin(2.0 * math.pi * g["vibrato_hz"] * tt))

    phase = np.cumsum(f0_smooth * (1.0 + jit) / float(sr))
    flow = _rosenberg_glottal_wave(phase, g["open_quotient"], g["speed_ratio"])
    if g["whistle"] > 0:
        flow = (1.0 - g["whistle"]) * flow + g["whistle"] * (0.5 - 0.5 * np.cos(2.0 * math.pi * phase))
    if g["subharmonic"] > 0:
        flow = flow + g["subharmonic"] * _rosenberg_glottal_wave(phase / 2.0, g["open_quotient"], g["speed_ratio"])
    if g["syrinx"] > 0:
        ph2 = np.cumsum(f0_smooth * g["syrinx_ratio"] * (1.0 + jit[::-1]) / float(sr))
        flow = flow + g["syrinx"] * _rosenberg_glottal_wave(ph2, g["open_quotient"], g["speed_ratio"])
    if g["purr"] > 0:
        flow = flow * (1.0 - g["purr"] * 0.5 * (1.0 + np.sin(2.0 * math.pi * g["purr_hz"] * tt)))

    bb, ab = _bandpass_noise_coeffs(2100.0, 1900.0, sr)
    breath = signal.lfilter(bb, ab, rng.standard_normal(total_samples)) * (g["breath"] * (0.3 + flow))
    graw = flow + breath
    src = np.empty_like(graw)
    src[0] = 0.0
    src[1:] = graw[1:] - 0.94 * graw[:-1]
    src *= voicing_smooth * amp_smooth

    fric = burst_signal.copy()
    raw_noise = rng.standard_normal(total_samples)
    for seg in timeline:
        sym = str(seg["symbol"])
        if sym == "SIL":
            continue
        spec = PHONEME_INVENTORY[sym]
        if spec.noise_gain > 0.0:
            st, en = int(seg["start"]), int(seg["end"])
            nf, na = _bandpass_noise_coeffs(spec.noise_center_hz, spec.noise_bw_hz, sr)
            fric[st:en] += signal.lfilter(nf, na, raw_noise[st:en]) * noise_env[st:en]

    block = max(1, int(round(0.004 * sr)))
    zis = [np.zeros(2, dtype=np.float64) for _ in range(5)]
    zin = np.zeros(2, dtype=np.float64)
    oral = np.zeros(total_samples, dtype=np.float64)
    nas = np.zeros(total_samples, dtype=np.float64)
    nb0, na1, na2 = _one_pole_resonator_coeffs(g["nasal_hz"], 95.0, sr)
    for st in range(0, total_samples, block):
        en = min(total_samples, st + block)
        mid = (st + en) // 2
        s = src[st:en]
        for k in range(5):
            b0, a1, a2 = _one_pole_resonator_coeffs(formant_traj[k, mid], bw_traj[k, mid], sr)
            s, zis[k] = signal.lfilter([b0], [1.0, a1, a2], s, zi=zis[k])
        oral[st:en] = s
        if float(np.max(nasal_env[st:en])) > 0.01:
            ns, zin = signal.lfilter([nb0], [1.0, na1, na2], src[st:en], zi=zin)
            nas[st:en] = ns * nasal_env[st:en]

    bz = [np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)]
    bright = np.zeros(total_samples, dtype=np.float64)
    for st in range(0, total_samples, block):
        en = min(total_samples, st + block)
        mid = (st + en) // 2
        s2, bz[0] = signal.lfilter(*_bandpass_noise_coeffs(formant_traj[1, mid], bw_traj[1, mid], sr), src[st:en], zi=bz[0])
        s3, bz[1] = signal.lfilter(*_bandpass_noise_coeffs(formant_traj[2, mid], bw_traj[2, mid], sr), src[st:en], zi=bz[1])
        bright[st:en] = (0.08 * s2 + 0.04 * s3) * g["brightness"]

    mono = oral * (1.0 - 0.55 * nasal_env) + 0.85 * nas + bright + 0.34 * g["fricative"] * fric
    hp_wn = 55.0 / (0.5 * float(sr))
    if hp_wn < 0.99:
        bd, ad = signal.butter(1, hp_wn, btype="highpass")
        mono = signal.lfilter(bd, ad, mono)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    pk = max(float(np.max(np.abs(mono))), 1e-6)
    mono = np.tanh((mono / pk) * 1.15) * 0.78
    return mono.astype(np.float32), timeline


# ---------------------------------------------------------------------------
# Woodworth 3D Binaural Spatializer
# ---------------------------------------------------------------------------
def _fractional_delay(sig: np.ndarray, delay_samples: float) -> np.ndarray:
    if delay_samples <= 1e-6 or len(sig) == 0:
        return sig.copy()
    n = len(sig)
    idx = np.arange(n, dtype=np.float64) - float(delay_samples)
    i0 = np.floor(idx).astype(np.int64)
    frac = idx - i0
    valid0 = (i0 >= 0) & (i0 < n)
    valid1 = (i0 + 1 >= 0) & (i0 + 1 < n)
    out = np.zeros(n, dtype=np.float64)
    out[valid0] += (1.0 - frac[valid0]) * sig[i0[valid0]]
    out[valid1] += frac[valid1] * sig[i0[valid1] + 1]
    return out


def _apply_schroeder_reverb(left_in: np.ndarray, right_in: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    scale = float(sr) / 44100.0
    comb_delays_l = [max(32, int(round(d * scale))) for d in (1313, 1487, 1699, 1879)]
    r_off = max(1, int(round(29 * scale)))
    comb_delays_r = [d + r_off for d in comb_delays_l]
    comb_gains = (0.77, 0.74, 0.72, 0.69)

    def _verb_channel(x: np.ndarray, delays: Sequence[int]) -> np.ndarray:
        acc = np.zeros_like(x, dtype=np.float64)
        for d, g in zip(delays, comb_gains):
            a = np.zeros(d + 1, dtype=np.float64)
            a[0] = 1.0
            a[d] = -g
            acc += signal.lfilter([1.0], a, x)
        acc *= 0.25
        for ap_d, ap_g in ((225, 0.62), (341, 0.58)):
            d_n = max(12, int(round(ap_d * scale)))
            b = np.zeros(d_n + 1, dtype=np.float64)
            a = np.zeros(d_n + 1, dtype=np.float64)
            b[0] = -ap_g
            b[d_n] = 1.0
            a[0] = 1.0
            a[d_n] = -ap_g
            acc = signal.lfilter(b, a, acc)
        return acc

    return _verb_channel(left_in, comb_delays_l), _verb_channel(right_in, comb_delays_r)


def spatialize_binaural_3d(
    mono: np.ndarray,
    sr: int = SR,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    wet: float = 0.22,
    spatial_3d: bool = True,
    return_meta: bool = False,
    sample_rate: int | None = None,
):
    """Apply Woodworth ITD, head-shadow ILD, pinna elevation notch, early reflections, and Schroeder reverb.

    Azimuth convention: > 0 = listener's RIGHT (right ear leads & is brighter/louder);
                        < 0 = listener's LEFT.
    Returns float32 stereo `(N, 2)` array by default, or `(stereo, meta)` if `return_meta=True`.
    """
    eff_sr = _require_sr(sample_rate if sample_rate is not None else sr, "sample rate")
    az_in = _require_finite_float(azimuth_deg, "azimuth_deg")
    el_in = _require_finite_float(elevation_deg, "elevation_deg")
    wet_in = _require_finite_float(wet, "wet")
    if wet_in < 0.0:
        raise ValueError(f"wet must be >= 0, got {wet!r}")
    sig = np.nan_to_num(np.asarray(mono, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(sig)
    if n > MAX_SONG_SAMPLES:
        raise ValueError(f"spatialize_binaural_3d input length ({n}) exceeds maximum {MAX_SONG_SAMPLES}")
    if n == 0:
        empty = np.zeros((0, 2), dtype=np.float32)
        meta = {"azimuth_deg": 0.0, "elevation_deg": 0.0, "itd_ms": 0.0, "ild_db": 0.0, "pinna_notch_hz": 0.0, "wet": 0.0}
        return (empty, meta) if return_meta else empty

    if not spatial_3d:
        stereo = np.stack([sig, sig], axis=-1).astype(np.float32)
        meta = {"azimuth_deg": 0.0, "elevation_deg": 0.0, "itd_ms": 0.0, "ild_db": 0.0, "pinna_notch_hz": 0.0, "wet": 0.0}
        return (stereo, meta) if return_meta else stereo

    az = float(np.clip(az_in, -85.0, 85.0))
    el = float(np.clip(el_in, -35.0, 65.0))
    theta = math.radians(az)
    itd_sec = (0.0875 / 343.0) * (abs(theta) + math.sin(abs(theta)))
    itd_samples = itd_sec * float(eff_sr)

    nyq_hi = 0.48 * float(eff_sr)
    nyq_lo = 0.05 * float(eff_sr)
    max_pinna = min(11000.0, 0.44 * float(eff_sr), nyq_hi)
    min_pinna = min(5500.0, 0.25 * float(eff_sr), max_pinna)
    notch_hz = float(np.clip(7600.0 + 2200.0 * math.sin(math.radians(el)), max(nyq_lo, min_pinna), max_pinna))
    b_pin, a_pin = signal.iirnotch(notch_hz, 4.5, fs=float(eff_sr))
    pinna_filtered = signal.lfilter(b_pin, a_pin, sig)

    shadow_mix = abs(math.sin(theta))
    shadow_hi = min(6000.0, 0.44 * float(eff_sr), nyq_hi)
    shadow_lo = min(1800.0, shadow_hi)
    shadow_fc = float(np.clip(4800.0 - 2400.0 * shadow_mix, max(nyq_lo, shadow_lo), shadow_hi))
    b_sh, a_sh = signal.butter(1, shadow_fc / (0.5 * float(eff_sr)), btype="lowpass")
    far_lpf = signal.lfilter(b_sh, a_sh, pinna_filtered)
    far_filtered = ((1.0 - shadow_mix) * pinna_filtered + shadow_mix * far_lpf) * (10.0 ** (-2.6 * shadow_mix / 20.0))
    near_filtered = pinna_filtered * (10.0 ** (0.8 * shadow_mix / 20.0))

    if az >= 0.0:
        dry_r = near_filtered
        dry_l = _fractional_delay(far_filtered, itd_samples)
        signed_itd_ms = round(itd_sec * 1000.0, 4)
    else:
        dry_l = near_filtered
        dry_r = _fractional_delay(far_filtered, itd_samples)
        signed_itd_ms = round(-itd_sec * 1000.0, 4)

    signed_ild_db = round(
        20.0 * math.log10((float(np.sqrt(np.mean(dry_r ** 2))) + 1e-12) / (float(np.sqrt(np.mean(dry_l ** 2))) + 1e-12)),
        4,
    )

    eff_wet = float(np.clip(wet_in, 0.0, 1.0))
    if eff_wet > 0.001:
        refl_l = np.zeros(n, dtype=np.float64)
        refl_r = np.zeros(n, dtype=np.float64)
        taps = ((0.011, 0.24, 0.14), (0.017, 0.12, 0.22), (0.024, 0.17, 0.10), (0.033, 0.08, 0.15), (0.043, 0.11, 0.07))
        for d_s, gl, gr in taps:
            dn = int(d_s * eff_sr)
            if 0 < dn < n:
                refl_l[dn:] += gl * pinna_filtered[:-dn]
                refl_r[dn:] += gr * pinna_filtered[:-dn]
        tail_l, tail_r = _apply_schroeder_reverb(dry_l * 0.65 + refl_l, dry_r * 0.65 + refl_r, eff_sr)
        left = dry_l * (1.0 - 0.18 * eff_wet) + (refl_l * 0.55 + tail_l * 0.45) * eff_wet
        right = dry_r * (1.0 - 0.18 * eff_wet) + (refl_r * 0.55 + tail_r * 0.45) * eff_wet
    else:
        left, right = dry_l, dry_r

    stereo = np.stack([left, right], axis=-1)
    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
    peak = max(float(np.max(np.abs(stereo))), 1e-6)
    if peak > 0.90:
        stereo *= 0.90 / peak
    stereo_f32 = stereo.astype(np.float32)
    meta = {
        "azimuth_deg": az,
        "elevation_deg": el,
        "itd_ms": signed_itd_ms,
        "ild_db": signed_ild_db,
        "pinna_notch_hz": round(notch_hz, 1),
        "wet": eff_wet,
    }
    return (stereo_f32, meta) if return_meta else stereo_f32


def _synthesize_harmony_bed(
    n_samples: int,
    chords: Sequence[tuple[int, int, int]],
    *,
    bpm: float,
    sr: int = SR,
) -> np.ndarray:
    sr = _require_sr(sr, "sr")
    n_samples = _require_int_param(n_samples, "n_samples", positive=False)
    if n_samples < 0 or n_samples > MAX_SONG_SAMPLES:
        raise ValueError(f"harmony bed sample count ({n_samples}) out of bounds [0, {MAX_SONG_SAMPLES}]")
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    bar_sec = 4.0 * 60.0 / float(bpm)
    n_bars = max(1, int(math.ceil((n_samples / float(sr)) / bar_sec)))

    for b_idx in range(n_bars):
        chord = chords[b_idx % len(chords)]
        st = int(b_idx * bar_sec * sr)
        length = min(n_samples - st, int(bar_sec * 1.04 * sr))
        if length <= 32 or st >= n_samples:
            continue
        t = np.arange(length, dtype=np.float64) / float(sr)
        env = np.minimum(t / 0.045, 1.0) * np.exp(-0.75 * t) * np.minimum((length / float(sr) - t) / 0.08, 1.0)
        for v_i, midi_note in enumerate(chord):
            hz = midi_to_hz(midi_note)
            tone = (0.78 * np.sin(2.0 * math.pi * hz * t) + 0.22 * np.sin(4.0 * math.pi * hz * t)) * env * 0.065
            pan = 0.28 + 0.22 * v_i
            left[st:st + length] += tone * math.cos(pan * math.pi / 2.0)
            right[st:st + length] += tone * math.sin(pan * math.pi / 2.0)
    return np.stack([left, right], axis=-1)


def _synthesize_anatomy_song(
    frames: Sequence[dict[str, Any]],
    genome: dict | None,
    sr: int,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Synthesize singing via physical `anatomy` backend with continuous pitch contour."""
    from . import anatomy
    sr = _require_sr(sr, "sr")
    planned_samples = sum(max(16, int(round(float(fr["duration_sec"]) * sr))) for fr in frames)
    if planned_samples > MAX_SONG_SAMPLES:
        raise ValueError(f"singing sample count ({planned_samples}) exceeds maximum {MAX_SONG_SAMPLES}")
    g = anatomy.complete(genome)
    state = anatomy.BodyState(g)
    chunks: list[np.ndarray] = []
    events_out: list[dict[str, Any]] = []
    cur_t = 0.0

    # Group contiguous non-SIL frames by lyric/note or phrase chunks between rests
    phrase_buf: list[dict[str, Any]] = []

    def _flush_phrase():
        nonlocal cur_t
        if not phrase_buf:
            return
        total_dur = sum(float(fr["duration_sec"]) for fr in phrase_buf)
        # Build phrase text from real lyric words/syllables (deduplicating phoneme frames per word/note)
        tokens: list[str] = []
        seen_keys: set[tuple[Any, ...]] = set()
        for fr in phrase_buf:
            tok = str(fr.get("lyric", ""))
            if not tok or tok == "_REST_":
                continue
            if "word_idx" in fr:
                key: tuple[Any, ...] = ("w", fr["word_idx"])
            else:
                key = ("n", fr.get("note_idx", (tok, fr.get("midi_note"))))
            if key not in seen_keys:
                seen_keys.add(key)
                tokens.append(tok)
        text = " ".join(tokens) if tokens else "ah"
        # Sample-accurate 500 Hz pitch contour with vibrato from the planned frames
        ctrl_dt = anatomy.CTRL_DT
        n_pts = max(8, int(round(total_dur / ctrl_dt)))
        contour = np.zeros(n_pts, dtype=np.float64)
        idx = 0
        for fr in phrase_buf:
            dur = float(fr["duration_sec"])
            n_f = max(1, int(round(dur / ctrl_dt)))
            en = min(n_pts, idx + n_f)
            f0 = float(fr["f0_hz"])
            if en > idx:
                if fr.get("symbol") in PHONEME_INVENTORY and PHONEME_INVENTORY[fr["symbol"]].kind == "vowel" and dur > 0.14:
                    ts = np.arange(en - idx, dtype=np.float64) * ctrl_dt
                    vib_ramp = _smooth_step((ts - 0.13) / 0.16)
                    vib_c = 18.0 * vib_ramp * np.sin(2.0 * math.pi * 5.3 * ts)
                    contour[idx:en] = f0 * np.power(2.0, vib_c / 1200.0)
                else:
                    contour[idx:en] = f0
            idx = en
        if idx < n_pts:
            contour[idx:] = contour[max(0, idx - 1)]

        audio = anatomy.synthesize(
            text,
            g=g,
            sr=sr,
            seed=seed + len(chunks),
            state=state,
            pitch_contour_hz=contour,
            target_duration_s=total_dur,
        )
        chunks.append(fade(audio, ms_in=4, ms_out=8, sr=sr))
        events_out.append({"t0": round(cur_t, 4), "t1": round(cur_t + len(audio) / float(sr), 4), "text": text})
        cur_t += len(audio) / float(sr)
        phrase_buf.clear()

    for fr in frames:
        if fr["symbol"] == "SIL":
            _flush_phrase()
            n_sil = max(16, int(round(float(fr["duration_sec"]) * sr)))
            chunks.append(np.zeros(n_sil, dtype=np.float32))
            cur_t += n_sil / float(sr)
        else:
            phrase_buf.append(fr)
    _flush_phrase()

    mono = np.concatenate(chunks) if chunks else np.zeros(int(0.25 * sr), dtype=np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    pk = max(float(np.max(np.abs(mono))), 1e-6)
    if pk > 0.90:
        mono = mono * (0.90 / pk)
    return mono.astype(np.float32), events_out


def sing_song(
    song_or_lyrics: str = "zoe",
    backend: str = "native",
    genome: dict | None = None,
    bpm: float | None = None,
    spatial_3d: bool = True,
    harmony: bool = False,
    seed: int = 0,
    sr: int = SR,
    azimuth_deg: float = 0.0,
    elevation_deg: float = 0.0,
    wet: float = 0.22,
) -> dict[str, Any]:
    """Synthesize Zoe singing a built-in song ("zoe", "daisy", "vowels") or custom lyrics."""
    if not isinstance(song_or_lyrics, str):
        raise ValueError(f"song_or_lyrics must be a string, got {type(song_or_lyrics).__name__}")
    sr = _require_sr(sr, "sr")
    seed = _require_int_param(seed, "seed")
    wet_v = _require_finite_float(wet, "wet")
    if wet_v < 0.0:
        raise ValueError(f"wet must be >= 0, got {wet!r}")
    _require_finite_float(azimuth_deg, "azimuth_deg")
    _require_finite_float(elevation_deg, "elevation_deg")
    frames, midi_events, meta = _plan_song_frames(song_or_lyrics, bpm=bpm)
    eff_backend = str(backend).strip().lower()
    if eff_backend in ("anatomy", "zoe-body", "body"):
        mono, events = _synthesize_anatomy_song(frames, genome=genome, sr=sr, seed=seed)
    elif eff_backend in ("native", "zoe-native"):
        mono, events = _synthesize_native_singing(frames, genome=genome, sr=sr, seed=seed)
    else:
        raise ValueError(f"unsupported singing backend '{backend}' (use 'native' or 'anatomy')")

    stereo = spatialize_binaural_3d(
        mono,
        sr=sr,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        wet=wet_v if spatial_3d else 0.0,
        spatial_3d=spatial_3d,
    )
    mono_out = mono
    if harmony:
        bed = _synthesize_harmony_bed(len(stereo), meta["chords"], bpm=float(meta["bpm"]), sr=sr)
        st64 = stereo.astype(np.float64) + bed
        pk = max(float(np.max(np.abs(st64))), 1e-6)
        if pk > 0.90:
            st64 *= 0.90 / pk
        stereo = st64.astype(np.float32)

        m64 = mono.astype(np.float64) + bed.mean(axis=1)
        pk_m = max(float(np.max(np.abs(m64))), 1e-6)
        if pk_m > 0.90:
            m64 *= 0.90 / pk_m
        mono_out = m64.astype(np.float32)

    cymatics_preview: list[dict[str, Any]] = []
    seen_sym: list[str] = []
    for fr in frames:
        sym = str(fr["symbol"])
        if sym != "SIL" and sym in PHONEME_INVENTORY and sym not in seen_sym:
            seen_sym.append(sym)
            cy = render_phoneme_cymatics(sym, f0_hz=float(fr["f0_hz"]), grid_size=32)
            cymatics_preview.append({
                "phoneme": sym,
                "modes": cy["modes"],
                "kloster_a_tau": cy["kloster_a_tau"],
                "kloster_h2": cy["kloster_h2"],
            })
        if len(cymatics_preview) >= 6:
            break

    return {
        "audio": mono_out.astype(np.float32),
        "sr": int(sr),
        "stereo": stereo.astype(np.float32),
        "events": events,
        "midi_notes": midi_events,
        "cymatics_preview": cymatics_preview,
        "title": meta["title"],
        "song_id": meta["song_id"],
        "bpm": float(meta["bpm"]),
        "backend": eff_backend,
    }


# ---------------------------------------------------------------------------
# 4-Part SATB Choral Synthesis + Kloster Tension + 3:2 Chimes
# ---------------------------------------------------------------------------
VOWEL_FORMANTS: dict[str, tuple[tuple[float, float], ...]] = {
    "AA": ((730.0, 90.0), (1090.0, 110.0), (2440.0, 170.0), (3400.0, 220.0)),
    "IY": ((280.0, 65.0), (2290.0, 100.0), (3010.0, 160.0), (3700.0, 220.0)),
    "UW": ((310.0, 70.0), (870.0, 95.0), (2250.0, 150.0), (3350.0, 210.0)),
    "EH": ((530.0, 80.0), (1840.0, 110.0), (2480.0, 165.0), (3500.0, 220.0)),
    "OW": ((460.0, 75.0), (910.0, 100.0), (2410.0, 160.0), (3420.0, 210.0)),
}

_PHONEME_TO_CHORAL_VOWEL = {
    "IY": "IY", "IH": "IY", "EY": "EH", "EH": "EH", "AE": "AA",
    "AA": "AA", "AO": "OW", "UH": "UW", "UW": "UW", "AH": "AA",
    "AX": "AA", "ER": "EH", "AXR": "EH", "AY": "AA", "OY": "OW",
    "AW": "AA", "OW": "OW", "IHR": "IY", "EHR": "EH", "UHR": "UW",
}

_NAMED_CHORDS: dict[str, tuple[tuple[int, int, int], list[float]]] = {
    # (sop, alt, ten) -> bass is ten - 12; plus tension distribution for Kloster H_2
    "cmaj7": ((76, 71, 67), [0.40, 0.28, 0.18, 0.10, 0.04]),
    "c":     ((76, 72, 67), [0.54, 0.26, 0.14, 0.04, 0.02]),
    "dm7":   ((77, 72, 69), [0.34, 0.28, 0.20, 0.12, 0.06]),
    "dm":    ((77, 74, 69), [0.46, 0.28, 0.16, 0.06, 0.04]),
    "em":    ((79, 76, 71), [0.46, 0.28, 0.16, 0.06, 0.04]),
    "fmaj7": ((76, 72, 69), [0.38, 0.28, 0.20, 0.10, 0.04]),
    "f":     ((77, 72, 69), [0.52, 0.26, 0.14, 0.05, 0.03]),
    "g7":    ((77, 71, 67), [0.26, 0.24, 0.22, 0.16, 0.12]),
    "g":     ((79, 74, 71), [0.52, 0.26, 0.14, 0.05, 0.03]),
    "am":    ((76, 72, 69), [0.46, 0.28, 0.16, 0.06, 0.04]),
    "am7":   ((76, 72, 67), [0.36, 0.28, 0.20, 0.10, 0.06]),
    "d":     ((78, 74, 69), [0.50, 0.28, 0.14, 0.05, 0.03]),
    "dlydian": ((78, 73, 66), [0.30, 0.26, 0.22, 0.14, 0.08]),
}


def _apply_formant_cascade(
    x: np.ndarray,
    formants: Sequence[tuple[float, float]],
    tract_scale: float,
    sr: int = SR,
) -> np.ndarray:
    sr = _require_sr(sr, "sr")
    tract_scale_v = _require_finite_float(tract_scale, "tract_scale")
    if tract_scale_v <= 0.0:
        raise ValueError(f"tract_scale must be > 0, got {tract_scale!r}")
    x_arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("input signal x must contain only finite values")
    out = np.zeros_like(x_arr, dtype=np.float64)
    gains = (1.0, 0.72, 0.42, 0.22)
    lo_clip = min(90.0, float(sr) * 0.20)
    for (fc, bw), g in zip(formants, gains):
        f_scaled = float(np.clip(fc / tract_scale_v, lo_clip, sr * 0.42))
        q = max(1.5, f_scaled / max(30.0, bw))
        b, a = signal.iirpeak(f_scaled / (sr * 0.5), Q=q)
        out += g * signal.lfilter(b, a, x_arr)
    out = np.diff(out, prepend=0.0) * 0.55 + out * 0.45
    return out


def synthesize_expressive_voice_note(
    midi_note: int,
    duration_sec: float,
    vowel: str = "AA",
    *,
    sr: int = SR,
    tract_scale: float = 1.0,
    vibrato_hz: float = 5.3,
    vibrato_depth_cents: float = 18.0,
    breath_amount: float = 0.085,
    consonant_onset: str | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize one natural, breathy, consonant-articulated vocal note at `sr` (24k or 44.1k)."""
    sr = _require_sr(sr, "sr")
    duration_v = _require_finite_float(duration_sec, "duration_sec")
    if duration_v <= 0.0 or duration_v > MAX_SONG_DURATION_S:
        raise ValueError(f"duration_sec must be in (0, {MAX_SONG_DURATION_S}], got {duration_sec!r}")
    midi_v = _require_finite_float(midi_note, "midi_note")
    tract_scale_v = _require_finite_float(tract_scale, "tract_scale")
    if tract_scale_v <= 0.0:
        raise ValueError(f"tract_scale must be > 0, got {tract_scale!r}")
    vib_hz_v = _require_finite_float(vibrato_hz, "vibrato_hz")
    if vib_hz_v < 0.0:
        raise ValueError(f"vibrato_hz must be >= 0, got {vibrato_hz!r}")
    vib_cents_v = _require_finite_float(vibrato_depth_cents, "vibrato_depth_cents")
    if vib_cents_v < 0.0:
        raise ValueError(f"vibrato_depth_cents must be >= 0, got {vibrato_depth_cents!r}")
    breath_v = _require_finite_float(breath_amount, "breath_amount")
    if breath_v < 0.0:
        raise ValueError(f"breath_amount must be >= 0, got {breath_amount!r}")
    try:
        f0 = midi_to_hz(midi_v)
    except OverflowError as exc:
        raise ValueError(f"midi_note out of finite frequency range: {midi_note!r}") from exc
    if not math.isfinite(f0) or f0 <= 0.0:
        raise ValueError(f"midi_note yields invalid frequency: {midi_note!r}")
    rng = rng or np.random.default_rng(20260808)
    n = max(1, int(round(duration_v * sr)))
    if n > MAX_SONG_SAMPLES:
        raise ValueError(f"note sample count ({n}) exceeds maximum {MAX_SONG_SAMPLES}")
    t = np.arange(n, dtype=np.float64) / float(sr)

    vib_env = np.clip((t - 0.10) / 0.28, 0.0, 1.0)
    jitter = signal.lfilter([0.05], [1.0, -0.95], rng.normal(0.0, 0.0025, size=n))
    freq_inst = (
        f0
        * (2.0 ** ((vib_env * vib_cents_v * np.sin(2.0 * math.pi * vib_hz_v * t)) / 1200.0))
        * (1.0 + jitter)
    )
    phase = 2.0 * math.pi * np.cumsum(freq_inst) / float(sr)

    glottal = np.zeros(n, dtype=np.float64)
    max_harm = min(18, int((sr * 0.40) / max(40.0, f0)))
    for h in range(1, max_harm + 1):
        glottal += (1.0 / (h ** 1.35)) * np.sin(h * phase)

    raw_breath = rng.normal(0.0, 1.0, size=n)
    br_lo = min(900.0, 0.30 * sr) / (sr * 0.5)
    br_hi = min(4800.0, 0.48 * sr) / (sr * 0.5)
    b_bp, a_bp = signal.butter(2, [br_lo, max(br_lo + 0.02, br_hi)], btype="band")
    breath = signal.lfilter(b_bp, a_bp, raw_breath)
    breath = breath / max(1e-6, float(np.std(breath)))

    atk = max(1, int(0.055 * sr))
    rel = max(1, int(0.11 * sr))
    env = np.ones(n, dtype=np.float64)
    if atk < n:
        env[:atk] = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, atk)))
    if rel < n:
        env[-rel:] *= 0.5 * (1.0 + np.cos(math.pi * np.linspace(0.0, 1.0, rel)))

    shimmer = 1.0 + 0.04 * np.sin(2.0 * math.pi * 3.1 * t)
    source = (glottal + breath_v * breath) * env * shimmer

    formants = VOWEL_FORMANTS.get(vowel, VOWEL_FORMANTS["AA"])
    voiced = _apply_formant_cascade(source, formants, tract_scale=tract_scale_v, sr=sr)

    if consonant_onset in {"S", "SH", "T", "K", "P", "F"}:
        c_ms = 0.042 if consonant_onset in {"S", "SH", "F"} else 0.022
        c_n = min(n, max(8, int(c_ms * sr)))
        burst_noise = rng.normal(0.0, 1.0, size=c_n)
        band = {
            "S": (4500.0, 9500.0),
            "SH": (2200.0, 5800.0),
            "F": (1800.0, 7500.0),
            "T": (3200.0, 8200.0),
            "K": (1400.0, 4200.0),
            "P": (500.0, 2200.0),
        }[consonant_onset]
        nyq = 0.5 * float(sr)
        lo_hz = min(float(band[0]), 0.42 * float(sr))
        hi_hz = min(float(band[1]), 0.48 * float(sr))
        if lo_hz > 0.0 and hi_hz > lo_hz and (hi_hz / nyq) < 0.99:
            bc, ac = signal.butter(2, [lo_hz / nyq, hi_hz / nyq], btype="band")
            burst = signal.lfilter(bc, ac, burst_noise)
        else:
            burst = burst_noise
        burst_env = np.hanning(c_n)
        burst = 0.28 * (burst / max(1e-6, float(np.max(np.abs(burst))))) * burst_env
        voiced[:c_n] = voiced[:c_n] * 0.45 + burst

    voiced = np.nan_to_num(voiced, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(voiced)))
    if peak > 1e-6:
        voiced = 0.78 * voiced / peak
    return voiced


def _resolve_chord(chord: str) -> tuple[tuple[int, int, int], list[float]]:
    key = chord.strip().lower().replace(" ", "")
    if key in _NAMED_CHORDS:
        return _NAMED_CHORDS[key]
    # Generic root parser fallback
    roots = {"c": 60, "d": 62, "e": 64, "f": 65, "g": 67, "a": 69, "b": 71}
    base = roots.get(key[:1], 60)
    if len(key) > 1 and key[1] == "#":
        base += 1
    elif len(key) > 1 and key[1] == "b":
        base -= 1
    minor = "m" in key and "maj" not in key
    third = 3 if minor else 4
    sop = base + 12 + third
    alt = base + 12
    ten = base + 7
    dist = [0.36, 0.28, 0.20, 0.10, 0.06] if "7" in key else [0.50, 0.26, 0.14, 0.06, 0.04]
    return (sop, alt, ten), dist


def synthesize_choral(
    phrase: str = "zoe",
    chord: str = "Cmaj7",
    parts: Sequence[str] = ("soprano", "alto", "tenor", "bass"),
    sr: int = SR,
    seed: int = 0,
) -> dict[str, Any]:
    """Synthesize 4-part SATB choral harmony with Kloster H_2 tension, +18ms swing, 3:2 chimes & cathedral reverb."""
    if not isinstance(phrase, str):
        raise ValueError(f"phrase must be a string, got {type(phrase).__name__}")
    if not isinstance(chord, str):
        raise ValueError(f"chord must be a string, got {type(chord).__name__}")
    if isinstance(parts, (str, bytes)):
        raise ValueError("parts must be a sequence of SATB part names (e.g. ('soprano', 'alto')), not a string")
    try:
        parts_list = list(parts)
    except TypeError as exc:
        raise ValueError(f"parts must be an iterable of SATB part names, got {parts!r}") from exc
    valid_parts = {"soprano", "alto", "tenor", "bass"}
    active_parts = tuple(str(p).strip().lower() for p in parts_list)
    if not active_parts:
        raise ValueError("parts must not be empty")
    unknown_parts = [p for p in active_parts if p not in valid_parts]
    if unknown_parts:
        raise ValueError(f"unknown choral part(s) {unknown_parts!r}; choose from ('soprano', 'alto', 'tenor', 'bass')")
    sr = _require_sr(sr, "sr")
    seed = _require_int_param(seed, "seed")
    rng = np.random.default_rng(seed)
    parsed = text_to_phonemes(phrase or "zoe")
    syls = parsed["syllables"] or [["Z", "OW", "IY"]]

    (sop0, alt0, ten0), base_dist = _resolve_chord(chord)
    steps: list[tuple[int, int, int, str, str | None, list[float]]] = []
    # Build at least 2 chord steps so +18ms pocket swing & Kloster tension evolution engage
    n_steps = max(2, len(syls))
    for i in range(n_steps):
        syl = syls[i % len(syls)]
        vow = next((_PHONEME_TO_CHORAL_VOWEL[p] for p in syl if p in _PHONEME_TO_CHORAL_VOWEL), "AA")
        cons = next((p for p in syl if p in {"S", "SH", "F", "T", "K", "P"}), None)
        if i % 2 == 1 and n_steps > 1:
            # Gentle passing tension / upper neighbor
            dist = [max(0.05, w + (-0.06 if j == 0 else 0.015)) for j, w in enumerate(base_dist)]
            steps.append((sop0 + 2, alt0, ten0, vow, cons, dist))
        else:
            steps.append((sop0, alt0, ten0, vow, cons, list(base_dist)))

    chord_dur = 1.05
    total_dur = len(steps) * chord_dur + 0.65
    if not math.isfinite(total_dur) or total_dur > MAX_SONG_DURATION_S:
        raise ValueError(f"choral duration ({total_dur:.2f}s) exceeds maximum {MAX_SONG_DURATION_S}s")
    n_total = max(64, int(round(total_dur * sr)))
    if n_total > MAX_SONG_SAMPLES:
        raise ValueError(f"choral sample count ({n_total}) exceeds maximum {MAX_SONG_SAMPLES}")
    stereo = np.zeros((n_total, 2), dtype=np.float64)
    h2_values: list[float] = []

    for idx, (sop, alt, ten, vow, cons, dist) in enumerate(steps):
        p = np.asarray(dist, dtype=np.float64)
        p = p / float(np.sum(p))
        h2 = kloster_renyi_entropy(p, 2.0)
        h2_values.append(h2)

        swing_offset_sec = 0.018 if (idx % 2 == 1) else 0.0
        start_samp = int((idx * chord_dur + swing_offset_sec) * sr)

        vib_depth = 14.0 + 10.0 * min(1.6, h2)
        breath_amt = 0.065 + 0.03 * min(1.5, h2)

        note_dur = chord_dur + 0.14
        v_len = int(round(note_dur * sr))
        end_samp = min(n_total, start_samp + v_len)
        seg = max(0, end_samp - start_samp)
        if seg <= 0:
            continue

        if "soprano" in active_parts:
            v_sop = synthesize_expressive_voice_note(
                sop, note_dur, vow, sr=sr, tract_scale=0.96, vibrato_hz=5.4,
                vibrato_depth_cents=vib_depth, breath_amount=breath_amt, consonant_onset=cons, rng=rng,
            )
            stereo[start_samp:end_samp, 0] += 0.38 * v_sop[:seg]
            stereo[start_samp:end_samp, 1] += 0.24 * v_sop[:seg]
        if "alto" in active_parts:
            v_alt = synthesize_expressive_voice_note(
                alt, note_dur, vow, sr=sr, tract_scale=1.12, vibrato_hz=5.0,
                vibrato_depth_cents=vib_depth * 0.85, breath_amount=breath_amt * 0.9, consonant_onset=None, rng=rng,
            )
            stereo[start_samp:end_samp, 0] += 0.20 * v_alt[:seg]
            stereo[start_samp:end_samp, 1] += 0.36 * v_alt[:seg]
        if "tenor" in active_parts:
            v_ten = synthesize_expressive_voice_note(
                ten, note_dur, vow, sr=sr, tract_scale=1.28, vibrato_hz=4.7,
                vibrato_depth_cents=vib_depth * 0.75, breath_amount=breath_amt * 0.8, consonant_onset=None, rng=rng,
            )
            stereo[start_samp:end_samp, 0] += 0.24 * v_ten[:seg]
            stereo[start_samp:end_samp, 1] += 0.24 * v_ten[:seg]
        if "bass" in active_parts:
            v_bas = synthesize_expressive_voice_note(
                ten - 12, note_dur, vow, sr=sr, tract_scale=1.44, vibrato_hz=4.3,
                vibrato_depth_cents=vib_depth * 0.60, breath_amount=breath_amt * 0.65, consonant_onset=None, rng=rng,
            )
            stereo[start_samp:end_samp, 0] += 0.22 * v_bas[:seg]
            stereo[start_samp:end_samp, 1] += 0.22 * v_bas[:seg]

        # 3:2 Polyrhythmic chimes
        for pulse in range(3):
            p_start = int((idx * chord_dur + pulse * (chord_dur / 3.0)) * sr)
            c_n = min(n_total - p_start, int(0.55 * sr))
            if c_n > 32:
                ct = np.arange(c_n, dtype=np.float64) / float(sr)
                cf = midi_to_hz(sop + 12) * (1.0 if pulse % 2 == 0 else 1.5)
                chime = 0.09 * np.sin(2.0 * math.pi * cf * ct) * np.exp(-6.5 * ct)
                pan_l = 0.72 if pulse % 2 == 0 else 0.28
                stereo[p_start:p_start + c_n, 0] += pan_l * chime
                stereo[p_start:p_start + c_n, 1] += (1.0 - pan_l) * chime

    # Cathedral multi-tap stereo reverb
    for delay_ms, gain in ((37, 0.24), (61, 0.18), (97, 0.13), (149, 0.09)):
        d = int(delay_ms * sr / 1000.0)
        if 0 < d < n_total:
            stereo[d:, 0] += gain * stereo[:-d, 1]
            stereo[d:, 1] += gain * stereo[:-d, 0]

    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)
    peak = max(float(np.max(np.abs(stereo))), 1e-6)
    if peak > 0.90:
        stereo *= 0.90 / peak

    return {
        "audio": stereo.astype(np.float32),
        "sr": int(sr),
        "parts": active_parts,
        "kloster_h2": round(float(np.mean(h2_values)) if h2_values else 0.0, 6),
        "chord": chord,
        "phrase": phrase,
    }


def synthesize_sing_event(
    ev,
    backend,
    spec: dict | None = None,
    expr: dict | None = None,
    seed: int = 0,
    sr: int = SR,
) -> np.ndarray:
    """Render a `score.Sing(text, note, beats, bpm)` event through any ZoeVoice backend."""
    from .backends import AnatomyBackend, NativeBackend

    sr = _require_sr(sr, "sr")
    seed = _require_int_param(seed, "seed")
    beats_v = _require_finite_float(ev.beats, "Sing.beats")
    if beats_v <= 0.0 or beats_v > 1000.0:
        raise ValueError(f"Sing.beats must be in (0, 1000.0], got {ev.beats!r}")
    bpm_v = _require_finite_float(ev.bpm, "Sing.bpm")
    if bpm_v <= 0.0:
        raise ValueError(f"Sing.bpm must be > 0, got {ev.bpm!r}")
    raw_dur_s = beats_v * 60.0 / bpm_v
    if not math.isfinite(raw_dur_s) or raw_dur_s > 600.0:
        raise ValueError(f"Sing duration ({raw_dur_s:.2f}s) exceeds max 600s")
    dur_s = max(0.12, beats_v * 60.0 / max(20.0, bpm_v))
    if dur_s > 600.0:
        raise ValueError(f"Sing duration ({dur_s:.2f}s) exceeds max 600s")
    if int(round(dur_s * sr)) > MAX_SONG_SAMPLES:
        raise ValueError(f"Sing sample count exceeds maximum {MAX_SONG_SAMPLES}")
    f0_hz = midi_to_hz(ev.note)
    text = str(ev.text).strip() or "la"

    if isinstance(backend, AnatomyBackend):
        if expr:
            g, smile = backend.anatomy.express(backend.genome, expr)
        else:
            g, smile = backend.genome, 0.0
        n_pts = max(8, int(round(dur_s / backend.anatomy.CTRL_DT)))
        ts = np.arange(n_pts, dtype=np.float64) * backend.anatomy.CTRL_DT
        if dur_s > 0.14:
            vib_ramp = _smooth_step((ts - 0.13) / 0.16)
            vib_c = 18.0 * vib_ramp * np.sin(2.0 * math.pi * 5.3 * ts)
            contour = f0_hz * np.power(2.0, vib_c / 1200.0)
        else:
            contour = np.full(n_pts, f0_hz, dtype=np.float64)
        audio, tel = backend.anatomy.synthesize(
            text,
            g,
            sr=sr,
            seed=seed,
            smile=smile,
            state=backend.state,
            return_telemetry=True,
            pitch_contour_hz=contour,
            target_duration_s=dur_s,
        )
        backend.last_telemetry = tel
        return audio

    if isinstance(backend, NativeBackend):
        g = backend.native.express(backend.genome, expr) if expr else backend.genome
        parsed = text_to_phonemes(text, rhotic=bool(g["rhotic"]), cot_caught_merger=bool(g["cot_caught_merger"]))
        phs = parsed["phonemes_only"] or ["L", "AA"]
        frames = [{"symbol": "SIL", "duration_sec": 0.015, "f0_hz": f0_hz, "amp": 0.0, "is_singing": True}]
        for sym, pdur, is_v in partition_note_phonemes(phs, dur_s):
            frames.append({
                "symbol": sym,
                "duration_sec": pdur,
                "f0_hz": f0_hz,
                "amp": 1.0 if is_v else 0.78,
                "is_singing": True,
            })
        frames.append({"symbol": "SIL", "duration_sec": 0.025, "f0_hz": f0_hz, "amp": 0.0, "is_singing": True})
        mono, _ = _synthesize_native_singing(frames, genome=g, sr=sr, seed=seed)
        return mono

    # Fallback for Kokoro / Espeak / Synth / Reference backends
    base_f0 = float((spec or {}).get("base_f0", 220.0))
    pitch_st = 12.0 * math.log2(max(40.0, f0_hz) / max(40.0, base_f0))
    if getattr(backend, "expressive", False):
        x = backend.synth(text, 0.9, pitch_st, expr=expr)
    else:
        x = backend.synth(text, 0.9, pitch_st)
    target_n = max(16, int(round(dur_s * sr)))
    if len(x) > 0 and abs(len(x) - target_n) > int(0.05 * sr):
        ratio = len(x) / float(target_n)
        if 0.4 <= ratio <= 2.5:
            x = squeeze(x, ratio)
    if len(x) < target_n:
        x = np.pad(x, (0, target_n - len(x)))
    else:
        x = x[:target_n]
    return fade(normalize(x, 0.75), ms_in=6, ms_out=15, sr=sr)
