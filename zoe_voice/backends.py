"""Voice backends. Every backend turns (text, speed, pitch) into float32 audio at 24 kHz."""
from __future__ import annotations

import math
import numbers
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .dsp import SR, bitcrush, f32, resample, sample_hold, squeeze
from .paths import KOKORO_MODEL, KOKORO_VOICES

_KOKORO = None


def kokoro():
    global _KOKORO
    if _KOKORO is None:
        from kokoro_onnx import Kokoro
        if not KOKORO_MODEL.exists():
            raise FileNotFoundError(f"Kokoro model missing: {KOKORO_MODEL} (see README: setup)")
        _KOKORO = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
    return _KOKORO


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


class Backend:
    supports_pitch = True
    expressive = False   # True = synth() accepts expr= (mood params) for deeper control

    def synth(self, text: str, speed: float = 1.0, pitch_st: float = 0.0) -> np.ndarray:
        raise NotImplementedError


class KokoroBackend(Backend):
    """Stock Kokoro voices, blends of them, and mutated blends (options 1, 2, 4, 8)."""

    def __init__(self, blend: dict[str, float], lang: str = "en-us", mutate: dict | None = None):
        if not blend:
            raise ValueError("KokoroBackend blend must not be empty")
        clean_blend: dict[str, float] = {}
        for n, w in blend.items():
            if isinstance(w, bool) or not isinstance(w, (int, float)):
                raise ValueError(f"blend weight for {n!r} must be numeric, got {w!r}")
            fw = float(w)
            if not math.isfinite(fw) or fw < 0.0:
                raise ValueError(f"blend weight for {n!r} must be finite and >= 0, got {w!r}")
            clean_blend[n] = fw
        total = float(sum(clean_blend.values()))
        if not math.isfinite(total):
            raise ValueError("blend weights sum overflows finite range")
        if total <= 0.0:
            raise ValueError("blend weights must sum to > 0")
        mutate_seed = 0
        mutate_amount = 0.0
        if mutate is not None:
            if not isinstance(mutate, dict):
                raise ValueError(f"mutate must be a dict, got {mutate!r}")
            raw_seed = mutate.get("seed", 0)
            if isinstance(raw_seed, (bool, np.bool_)) or not isinstance(raw_seed, numbers.Integral):
                raise ValueError(f"mutate seed must be a non-negative integer, got {raw_seed!r}")
            mutate_seed = int(raw_seed)
            if mutate_seed < 0:
                raise ValueError(f"mutate seed must be a non-negative integer, got {raw_seed!r}")
            raw_amount = mutate.get("amount", 0)
            if isinstance(raw_amount, (bool, np.bool_)) or not isinstance(raw_amount, numbers.Real):
                raise ValueError(f"mutate amount must be a finite non-negative number, got {raw_amount!r}")
            mutate_amount = float(raw_amount)
            if not math.isfinite(mutate_amount) or mutate_amount < 0.0:
                raise ValueError(f"mutate amount must be a finite non-negative number, got {raw_amount!r}")
        k = kokoro()
        style = sum(k.get_voice_style(n) * (w / total) for n, w in clean_blend.items())
        if mutate_amount > 0.0:
            rng = np.random.default_rng(mutate_seed)
            noise = rng.standard_normal(style.shape[-1]).astype(np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                style = style + mutate_amount * style.std(axis=-1, keepdims=True) * noise
            if not np.all(np.isfinite(style)):
                raise ValueError("mutate amount overflowed finite float32 style range")
        self.style = f32(style)
        if not np.all(np.isfinite(self.style)):
            raise ValueError("KokoroBackend style contains non-finite values")
        self.lang = lang

    def synth(self, text, speed=1.0, pitch_st=0.0):
        r = 2 ** (pitch_st / 12)
        s = float(np.clip(speed / r, 0.5, 2.0))   # synthesize slower, then squeeze: pitch up, length restored
        audio, sr = kokoro().create(text, voice=self.style, speed=s, lang=self.lang)
        return resample(squeeze(audio, r), sr, SR)


class EspeakBackend(Backend):
    """espeak-ng formant voices. With `chip` set, adds sample-and-hold + bit
    reduction for that 1980s sound card crunch (option 7)."""

    def __init__(self, voice="en-gb+f4", pitch=50, wpm=165, chip: dict | None = None, pitch_range=50):
        self.voice, self.pitch, self.wpm, self.chip, self.range = voice, pitch, wpm, chip, pitch_range

    def synth(self, text, speed=1.0, pitch_st=0.0):
        p = int(np.clip(self.pitch + pitch_st * 6, 0, 99))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = tmp.name
        try:
            subprocess.run(["espeak-ng", "-v", self.voice, "-p", str(p), "-P", str(self.range),
                            "-s", str(int(self.wpm * speed)), "-w", path, "--stdin"],
                           input=text.encode(), check=True, capture_output=True)
            x, sr = _read_wav(path)
        finally:
            os.unlink(path)
        x = resample(x, sr, SR)
        if self.chip:
            x = bitcrush(sample_hold(x, SR, self.chip.get("rate", 8000)), self.chip.get("bits", 6))
        return x


class NativeBackend(Backend):
    """Zoe's own formant voice (from the zoe-monorepo), driven by a genome."""
    expressive = True

    def __init__(self, genome: dict | None = None):
        from . import native
        self.native = native
        self.genome = native.complete(genome or native.native())

    def synth(self, text, speed=1.0, pitch_st=0.0, expr=None):
        g = self.native.express(self.genome, expr) if expr else self.genome
        return self.native.synthesize(text, g, sr=SR, pitch_hz=g["pitch_hz"] * 2 ** (pitch_st / 12),
                                      rate=g["rate"] * speed)


class AnatomyBackend(Backend):
    """Zoe's physical vocal anatomy (lungs, two-mass vocal folds, 44-segment
    Kelly-Lochbaum vocal tract, 3-way velopharyngeal nasal tract)."""
    expressive = True

    def __init__(self, genome: dict | None = None):
        from . import anatomy
        self.anatomy = anatomy
        self.genome = anatomy.complete(genome)
        self.state = anatomy.BodyState(self.genome)
        self.last_telemetry = None

    def reset_body(self):
        self.state.reset()
        self.last_telemetry = None

    def synth(self, text, speed=1.0, pitch_st=0.0, expr=None, pitch_contour_hz=None, target_duration_s=None):
        if expr:
            g, smile = self.anatomy.express(self.genome, expr)
        else:
            g, smile = self.genome, 0.0
        audio, tel = self.anatomy.synthesize(
            text, g, sr=SR,
            pitch_hz=g["fold_pitch_hz"] * 2 ** (pitch_st / 12),
            rate=g["speech_rate"] * speed,
            smile=smile,
            state=self.state,
            return_telemetry=True,
            pitch_contour_hz=pitch_contour_hz,
            target_duration_s=target_duration_s,
        )
        self.last_telemetry = tel
        return audio

    def synth_vocal(self, name: str, intensity: int, f0: float, seed: int = 0) -> np.ndarray:
        return self.anatomy.synth_vocal(name, intensity, f0, self.genome, sr=SR, seed=seed, state=self.state)


class SynthBackend(Backend):
    """Creative synthesizers: Atari PSG, Glass Harmonica, Vocoder Choir, Hybrid Creature."""

    def __init__(self, preset: str, options: dict | None = None):
        from . import synth
        if preset not in synth.SYNTH_PRESETS:
            raise ValueError(f"unknown synth preset '{preset}'; choose from {synth.SYNTH_PRESETS}")
        self.synth_mod = synth
        self.preset = preset
        self.options = dict(options or {})

    def synth(self, text, speed=1.0, pitch_st=0.0):
        res = self.synth_mod.render_creative_preset(self.preset, text, sr=SR, **self.options)
        x = res["audio"]
        if abs(pitch_st) > 0.05:
            x = squeeze(x, 2 ** (pitch_st / 12))
        if abs(speed - 1.0) > 0.05 and 0.5 <= speed <= 2.0:
            x = squeeze(x, speed)
        return f32(x)


class SamBackend(Backend):
    """Clean-room 1982 SAM-style 8-bit formant speech chip (reverse-engineered from
    s-macke/SAM): 3-formant sine/rect harmonic synthesis quantized to a 4-bit DAC
    with 1-bit consonant bursts and classic throat/mouth scaling knobs."""
    expressive = True

    def __init__(self, pitch_hz: float = 195.0, throat: float = 1.0, mouth: float = 1.0,
                 dac_bits: int = 4, chip_rate: int = 11025):
        self.pitch_hz = float(pitch_hz)
        self.throat = float(throat)
        self.mouth = float(mouth)
        self.dac_bits = int(np.clip(dac_bits, 3, 8))
        self.chip_rate = int(np.clip(chip_rate, 6000, 22050))

    def synth(self, text, speed=1.0, pitch_st=0.0, expr=None):
        from ._phonetics import PHONEME_INVENTORY, text_to_phonemes
        parsed = text_to_phonemes(text)
        sr_c = self.chip_rate
        f0_base = float(np.clip(self.pitch_hz * (2.0 ** (pitch_st / 12.0)), 65.0, 520.0))
        throat = self.throat * (1.0 + (0.06 * expr["w"] - 0.05 * expr["i"] if expr else 0.0))
        mouth = self.mouth * (1.0 + (0.07 * expr["e"] - 0.06 * expr["b"] if expr else 0.0))
        rs = 1.0 / float(np.clip(speed, 0.55, 1.85))
        inton = str(parsed["intonation"])
        rng = np.random.default_rng(1982)

        # Build phoneme timeline with SAM-style frame interpolation
        ph_list = []
        for w in parsed["words"]:
            for si, syl in enumerate(w["syllables"]):
                for sym in syl:
                    if sym in PHONEME_INVENTORY:
                        ph_list.append((sym, si == 0))
            ph_list.append(("SIL", False))
        total = max(1, sum(1 for s, _ in ph_list if s != "SIL"))

        chunks = []
        seen = 0
        ph_f1 = ph_f2 = ph_f3 = ph_gl = 0.0
        for sym, stressed in ph_list:
            if sym == "SIL":
                chunks.append(np.zeros(max(16, int(0.032 * rs * sr_c)), dtype=np.float32))
                continue
            spec = PHONEME_INVENTORY[sym]
            prog = seen / float(max(1, total - 1))
            seen += 1
            decl = 1.06 - 0.14 * prog
            if inton == "question" and prog > 0.72:
                decl *= 1.0 + 0.22 * ((prog - 0.72) / 0.28)
            f0 = f0_base * decl * (1.05 if (stressed and spec.kind == "vowel") else 1.0)
            dur = max(0.030, (spec.duration_ms / 1000.0) * rs * (1.08 if stressed else 0.94))
            n = max(16, int(round(dur * sr_c)))
            f1 = float(np.clip(spec.formants[0] * throat, 180.0, 1400.0))
            f2 = float(np.clip(spec.formants[1] * mouth, 600.0, 3400.0))
            f3 = float(np.clip(spec.formants[2] * (0.5 * (throat + mouth)), 1400.0, 4400.0))
            buf = np.zeros(n, dtype=np.float64)

            if spec.voiced:
                # Classic SAM 1982 glottal-reset 3-formant oscillators (F1/F2 sine + F3 rect)
                step_gl = f0 / sr_c
                step1, step2, step3 = f1 / sr_c, f2 / sr_c, f3 / sr_c
                a1 = 0.55 if spec.kind == "vowel" else 0.38
                a2 = 0.34 if spec.kind == "vowel" else 0.22
                a3 = 0.14
                for j in range(n):
                    ph_gl += step_gl
                    if ph_gl >= 1.0:
                        ph_gl -= 1.0
                        ph_f1 = ph_f2 = ph_f3 = 0.0  # SAM phase-locks formants on each glottal pulse!
                    ph_f1 += step1; ph_f2 += step2; ph_f3 += step3
                    env = max(0.0, 1.0 - ph_gl * 0.85)
                    s1 = np.sin(2.0 * np.pi * ph_f1)
                    s2 = np.sin(2.0 * np.pi * ph_f2)
                    s3 = 1.0 if (ph_f3 % 1.0) < 0.5 else -1.0
                    buf[j] = env * (a1 * s1 + a2 * s2 + a3 * s3)
            if spec.noise_gain > 0.0 or spec.burst_gain > 0.0:
                # 1-bit sampled consonant noise burst (SAM RenderSample style)
                g_n = min(0.9, 1.2 * spec.noise_gain + 0.8 * spec.burst_gain)
                # Rate-controlled 1-bit flip noise approximating SAM's bit-table playback
                rate_div = max(1, int(round(sr_c / max(1200.0, spec.noise_center_hz))))
                bits = np.where(rng.random((n + rate_div - 1) // rate_div) < 0.5, 1.0, -1.0)
                noise_1b = np.repeat(bits, rate_div)[:n]
                if spec.category.startswith("plosive"):
                    # Hold silent closure then pop crisp burst at 45%
                    cut = int(0.45 * n)
                    buf[:cut] *= 0.15 if spec.voiced else 0.0
                    burst_env = np.exp(-np.arange(n - cut) / max(8.0, 0.012 * sr_c))
                    buf[cut:] += g_n * 0.65 * noise_1b[cut:] * burst_env
                else:
                    buf += g_n * 0.45 * noise_1b
            chunks.append(buf.astype(np.float32))

        if not chunks:
            return np.zeros(int(0.1 * SR), dtype=np.float32)
        raw = np.concatenate(chunks)
        # Authentic 4-bit DAC quantization (16 discrete levels) + resample to 24 kHz
        y = bitcrush(raw, self.dac_bits)
        return resample(y, sr_c, SR)


class ReferenceBackend(Backend):
    """Voice cloned from consented reference audio (options 5 and 6).

    Runs an external zero-shot TTS engine (F5-TTS, Chatterbox, XTTS, OmniVoice, ...)
    through a command template with {ref_audio} {ref_text} {text} {out} {speed}.
    Refuses to run without a valid consent record.
    """

    def __init__(self, spec: dict, voice_dir: Path):
        from . import consent
        self.record = consent.verify(voice_dir / "consent.json", "tts_clone")
        refs = self.record.get("reference_audio") or []
        if not refs:
            raise consent.ConsentError("consent record lists no reference_audio")
        self.ref = (voice_dir / refs[0]["path"]).resolve()
        self.ref_text = refs[0].get("transcript", "")
        self.cmd = spec.get("engine_cmd")
        if not self.cmd:
            raise RuntimeError("reference voice needs an 'engine_cmd' in its voice JSON (see README)")

    def synth(self, text, speed=1.0, pitch_st=0.0):
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "out.wav")
            cmd = self.cmd.format(ref_audio=shlex.quote(str(self.ref)), ref_text=shlex.quote(self.ref_text),
                                  text=shlex.quote(text), out=shlex.quote(out), speed=speed)
            subprocess.run(cmd, shell=True, check=True, capture_output=True)
            x, sr = _read_wav(out)
        return resample(squeeze(x, 2 ** (pitch_st / 12)), sr, SR)
