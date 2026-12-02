"""Voice registry: built-in presets, stock voices, blends, breeding, and
text-described voice design. Specs are plain JSON so you can hand-edit them.

Spec keys
  backend      kokoro | espeak | reference
  blend        {kokoro_voice: weight}            (kokoro)
  mutate       {"seed": int, "amount": float}    (kokoro, optional)
  lang         en-us | en-gb
  voice/pitch/wpm/chip                            (espeak)
  engine_cmd                                      (reference)
  base_f0      Hz, pitch used for synthesized laughs/sighs
  speed        baseline speaking rate
  post         {pitch_st, warmth_db, presence_db, high_db}
  personality  mood baseline overrides, e.g. {"amusement": 55}
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from .paths import SAMPLES_DIR, VOICES_DIR, resolve_contained_subdir


def _validate_voice_name(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"Invalid voice name: {name!r}")
    v = name.strip()
    if not v or "/" in v or "\\" in v or ".." in v or "\x00" in v or Path(v).name != v:
        raise ValueError(f"Invalid voice name: {name!r}")
    return v

BUILTIN: dict[str, dict] = {
    "zoe-body": {
        "about": "Zoe's physical vocal anatomy (lungs, two-mass vocal folds, 44-segment throat-to-lips "
                 "waveguide, nasal tract). Breathes, hums, sighs and laughs from the same body.",
        "backend": "anatomy", "genome": {}, "base_f0": 224, "speed": 0.98, "vocal_fscale": 1.0,
    },
    "zoe-native": {
        "about": "Zoe's own native formant voice (zoe-monorepo), now mood-driven. Built from physics, "
                 "nobody's recording. Randomize it with `zoe-voice audition`.",
        "backend": "native", "genome": {}, "base_f0": 232, "speed": 0.97, "vocal_fscale": 1.0,
    },
    "zoe": {
        "about": "Option 1 - designed voice: warm, measured, dry humor. Blend of synthetic Kokoro "
                 "voices, tuned by ear; not a clone of anyone.",
        "backend": "kokoro", "blend": {"bf_emma": 0.45, "af_heart": 0.35, "bf_isabella": 0.20},
        "lang": "en-gb", "base_f0": 200, "speed": 0.94,
        "post": {"pitch_st": -0.5, "warmth_db": 1.0},
        "personality": {"amusement": 48, "warmth": 84, "excitement": 42},
    },
    "zoe-chip": {
        "about": "Option 7 - retro chip voice: SAM / Sound Blaster crunch (8 kHz, 6-bit) "
                 "with full emotional prosody on top.",
        "backend": "espeak", "voice": "en-gb+f4", "pitch": 58, "wpm": 160,
        "chip": {"rate": 8000, "bits": 6}, "base_f0": 210,
    },
    "zoe-dectalk": {
        "about": "Option 7b - DECtalk-style Klatt formant voice, clean and very 1986.",
        "backend": "espeak", "voice": "en-us+klatt4", "pitch": 78, "wpm": 165, "base_f0": 190,
    },
    "zoe-sam": {
        "about": "Option 7c - clean-room 1982 SAM 4-bit DAC 3-formant chip voice (throat/mouth knobs + mood CC).",
        "backend": "sam", "pitch_hz": 198.0, "throat": 1.0, "mouth": 1.0, "dac_bits": 4, "base_f0": 198, "speed": 1.0,
    },
    "actor": {
        "about": "Option 5 - slot for a hired voice actor. Needs voices/actor/consent.json + engine_cmd.",
        "backend": "reference", "dir": "actor", "engine_cmd": "", "base_f0": 200,
    },
    "self": {
        "about": "Option 6 - your own (or a willing friend's) voice, reshaped into Zoe. "
                 "Needs voices/self/consent.json + engine_cmd.",
        "backend": "reference", "dir": "self", "engine_cmd": "", "base_f0": 200,
        "post": {"pitch_st": 0.0, "warmth_db": 1.5},
    },
    "atari-psg": {
        "about": "Creative synth - Atari ST / DOS YM2149 PSG odd-harmonic chiptune voice.",
        "backend": "synth", "preset": "atari-psg", "base_f0": 220, "speed": 1.0,
    },
    "glass-harmonica": {
        "about": "Creative synth - Chladni-mode 3-voice glass harmonica + polyrhythmic chimes.",
        "backend": "synth", "preset": "glass-harmonica", "base_f0": 262, "speed": 1.0,
    },
    "vocoder-choir": {
        "about": "Creative synth - 28-band channel vocoder: Zoe's speech through an SATB choir carrier.",
        "backend": "synth", "preset": "vocoder-choir", "base_f0": 232, "speed": 1.0,
    },
    "hybrid-creature": {
        "about": "Creative synth - crossbred animal/Zoe vocal-tract hybrid (cat x songbird).",
        "backend": "synth", "preset": "hybrid-creature", "base_f0": 240, "speed": 1.0,
    },
}

# Rough timbre impressions of the Kokoro voice pack, used by `design` and `breed`.
TAGS = {
    "af_heart": "f us warm expressive", "af_bella": "f us bright energetic expressive",
    "af_nicole": "f us soft breathy intimate", "af_sarah": "f us calm clear measured",
    "af_sky": "f us young bright", "af_nova": "f us neutral clear", "af_alloy": "f us neutral",
    "af_aoede": "f us smooth calm", "af_kore": "f us confident", "af_river": "f us calm soft",
    "af_jessica": "f us casual bright",
    "bf_emma": "f uk warm mature measured", "bf_isabella": "f uk clear confident",
    "bf_alice": "f uk crisp clear", "bf_lily": "f uk soft young",
    "am_michael": "m us warm mature", "am_adam": "m us deep", "am_onyx": "m us deep calm",
    "am_puck": "m us playful bright", "am_echo": "m us neutral", "am_eric": "m us confident",
    "am_liam": "m us young", "am_fenrir": "m us energetic deep",
    "bm_george": "m uk deep mature", "bm_lewis": "m uk calm deep", "bm_daniel": "m uk clear measured",
    "bm_fable": "m uk expressive playful",
}
WORDS = {
    "f": "woman female she her girl feminine lady", "m": "man male he him masculine guy",
    "uk": "british english uk london scottish posh rp", "us": "american us usa californian",
    "warm": "warm kind gentle friendly cozy caring", "calm": "calm serene relaxed thoughtful patient",
    "measured": "measured deliberate thoughtful precise slow", "bright": "bright cheerful upbeat sparkly",
    "energetic": "energetic excited lively fast peppy", "soft": "soft quiet whisper breathy intimate gentle",
    "breathy": "breathy airy", "deep": "deep low rich", "crisp": "crisp sharp precise articulate",
    "clear": "clear articulate", "young": "young youthful", "mature": "mature older wise seasoned",
    "playful": "playful wry witty dry cheeky funny sardonic", "expressive": "expressive dramatic animated",
    "confident": "confident assertive strong", "smooth": "smooth silky",
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "voice"


def _split_hybrid_animals(sp: str, known: dict | set) -> tuple[str, str] | None:
    if "+" in sp:
        a, b = [s.strip() for s in sp.split("+", 1)]
        return a, b
    for idx, ch in enumerate(sp):
        if ch == "x":
            a = sp[:idx].strip()
            b = sp[idx + 1:].strip()
            if a in known and b in known:
                return a, b
    return None


def load(name: str) -> dict:
    name = _validate_voice_name(name)
    if name.startswith("stock:"):
        n = name[6:]
        if n == "espeak":
            return {"name": name, "backend": "espeak", "voice": "en-us", "about": "stock espeak-ng"}
        if n not in TAGS and not re.fullmatch(r"[a-z]{2}_\w+", n):
            raise KeyError(f"unknown stock voice {n}")
        return {"name": name, "backend": "kokoro", "blend": {n: 1.0}, "lang": "en-gb" if n[0] == "b" else "en-us",
                "base_f0": 120 if n[1] == "m" else 200, "about": f"Option 2 - stock Kokoro voice {n}"}
    if name.startswith("animal:"):
        from . import native
        sp = name[7:].strip().lower()
        pair = _split_hybrid_animals(sp, native.ANIMALS)
        if pair is not None:
            spec = crossbreed_animals(pair[0], pair[1], backend="native")
            spec["name"] = name
            return spec
        g = native.animal(sp)
        return {"name": name, "backend": "native", "genome": g, "base_f0": round(g["pitch_hz"], 1),
                "speed": round(g["rate"], 2), "about": f"Native animal preset: {sp}"}
    if name.startswith("body-animal:"):
        from . import anatomy
        sp = name[12:].strip().lower()
        pair = _split_hybrid_animals(sp, anatomy.BODY_ANIMALS)
        if pair is not None:
            spec = crossbreed_animals(pair[0], pair[1], backend="anatomy")
            spec["name"] = name
            return spec
        g = anatomy.animal(sp)
        return {"name": name, "backend": "anatomy", "genome": g, "base_f0": round(g["fold_pitch_hz"], 1),
                "speed": round(g["speech_rate"], 2), "about": f"Physical body animal preset: {sp}"}
    if name.startswith("synth:"):
        from . import synth
        preset = name[6:].strip().lower()
        if preset not in synth.SYNTH_PRESETS:
            raise KeyError(f"unknown synth preset '{preset}'; choose from {synth.SYNTH_PRESETS}")
        return {"name": name, "backend": "synth", "preset": preset, "base_f0": 220, "speed": 1.0,
                "about": f"Creative synth preset: {preset}"}
    voices_root = VOICES_DIR.resolve()
    p = VOICES_DIR / f"{name}.json"
    if p.resolve().parent != voices_root:
        raise ValueError(f"Invalid voice name: {name!r}")
    if p.exists():
        spec = json.loads(p.read_text())
        if not isinstance(spec, dict):
            raise ValueError(f"voice spec {p.name} must be a JSON object")
    elif name in BUILTIN:
        spec = dict(BUILTIN[name])
        raw_dir = spec.get("dir", name)
        override_dir = resolve_contained_subdir(VOICES_DIR, raw_dir, "voice directory")
        user_override = (override_dir / "voice.json").resolve()
        if voices_root not in user_override.parents:
            raise ValueError(f"Invalid voice directory: {raw_dir!r}")
        if user_override.exists():
            override_spec = json.loads(user_override.read_text())
            if not isinstance(override_spec, dict):
                raise ValueError(f"voice override {user_override.name} must be a JSON object")
            spec.update(override_spec)
    else:
        raise KeyError(f"unknown voice '{name}'. Try `zoe-voice voices`.")
    if spec.get("backend") == "reference" or "dir" in spec:
        raw_dir = spec.get("dir", name)
        resolve_contained_subdir(VOICES_DIR, raw_dir, "reference voice directory")
    if "samples" in spec:
        resolve_contained_subdir(SAMPLES_DIR, spec["samples"], "samples directory")
    spec["name"] = name
    return spec


def save(spec: dict) -> str:
    name = _validate_voice_name(spec["name"])
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    p = VOICES_DIR / f"{name}.json"
    if p.resolve().parent != VOICES_DIR.resolve():
        raise ValueError(f"Invalid voice name: {name!r}")
    p.write_text(json.dumps(spec, indent=2))
    return str(p)


def list_voices() -> list[tuple[str, str]]:
    out = [(n, s["about"]) for n, s in BUILTIN.items()]
    for p in sorted(VOICES_DIR.glob("*.json")):
        try:
            spec_obj = json.loads(p.read_text())
            if isinstance(spec_obj, dict):
                out.append((p.stem, spec_obj.get("about", "")))
        except Exception:
            pass
    out += [(f"stock:{n}", f"Option 2 - stock Kokoro: {t}") for n, t in TAGS.items()]
    out.append(("stock:espeak", "Option 2 - stock espeak-ng"))
    return out


def make_backend(spec: dict):
    from . import backends
    b = spec["backend"]
    if b == "kokoro":
        return backends.KokoroBackend(spec["blend"], spec.get("lang", "en-us"), spec.get("mutate"))
    if b == "espeak":
        return backends.EspeakBackend(spec.get("voice", "en-us"), spec.get("pitch", 50), spec.get("wpm", 165),
                                      spec.get("chip"))
    if b == "native":
        return backends.NativeBackend(spec.get("genome"))
    if b == "anatomy":
        return backends.AnatomyBackend(spec.get("genome"))
    if b == "synth":
        return backends.SynthBackend(spec.get("preset", spec["name"]), spec.get("synth_options"))
    if b == "sam":
        return backends.SamBackend(
            pitch_hz=spec.get("pitch_hz", spec.get("base_f0", 198.0)),
            throat=spec.get("throat", 1.0),
            mouth=spec.get("mouth", 1.0),
            dac_bits=spec.get("dac_bits", 4),
            chip_rate=spec.get("chip_rate", 11025),
        )
    if b == "reference":
        voice_dir = resolve_contained_subdir(VOICES_DIR, spec.get("dir", spec["name"]), "reference voice directory")
        return backends.ReferenceBackend(spec, voice_dir)
    raise ValueError(f"unknown backend {b}")


def crossbreed_animals(species_a: str, species_b: str, ratio: float = 0.5,
                       backend: str = "native", seed: int = 0) -> dict:
    from . import synth
    return synth.crossbreed_animals(species_a, species_b, ratio=ratio, backend=backend, seed=seed)


# -- Option 4: blends and breeding -------------------------------------------
def blend(weights: dict[str, float], name: str | None = None, lang: str | None = None) -> dict:
    if not weights:
        raise ValueError("blend weights must not be empty")
    clean_weights: dict[str, float] = {}
    for v, w in weights.items():
        if v not in TAGS:
            raise KeyError(f"unknown kokoro voice {v}")
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(f"blend weight for {v!r} must be numeric, got {w!r}")
        fw = float(w)
        if not math.isfinite(fw) or fw < 0.0:
            raise ValueError(f"blend weight for {v!r} must be finite and >= 0, got {w!r}")
        clean_weights[v] = fw
    total_w = float(sum(clean_weights.values()))
    if not math.isfinite(total_w):
        raise ValueError("blend weights sum overflows finite range")
    if total_w <= 0.0:
        raise ValueError("blend weights must sum to > 0")
    male = sum(w for v, w in clean_weights.items() if v[1] == "m") > sum(w for v, w in clean_weights.items() if v[1] == "f")
    uk = sum(w for v, w in clean_weights.items() if v[0] == "b") > 0.5 * total_w
    return {"name": name or "blend-" + "-".join(v.split("_")[1] for v in clean_weights), "backend": "kokoro",
            "blend": clean_weights, "lang": lang or ("en-gb" if uk else "en-us"), "base_f0": 120 if male else 200,
            "about": "Option 4 - custom blend " + ", ".join(f"{v}:{w:g}" for v, w in clean_weights.items())}


def breed(seed: int = 0, gender: str = "f", accent: str | None = None, k: int = 3, mutate: float = 0.0) -> dict:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    seed = int(seed)
    if not isinstance(gender, str) or gender not in ("f", "m"):
        raise ValueError(f"gender must be 'f' or 'm', got {gender!r}")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")
    k = int(k)
    if isinstance(mutate, (bool, np.bool_)) or not isinstance(mutate, (int, float, np.integer, np.floating)):
        raise ValueError(f"mutate must be a finite non-negative number, got {mutate!r}")
    mutate_v = float(mutate)
    if not math.isfinite(mutate_v) or mutate_v < 0.0:
        raise ValueError(f"mutate must be a finite non-negative number, got {mutate!r}")
    rng = np.random.default_rng(seed)
    pool = [v for v, t in TAGS.items() if t.split()[0] == gender and (not accent or t.split()[1] == accent)]
    if not pool:
        raise ValueError(f"no stock voices match gender={gender!r}, accent={accent!r}")
    picks = list(rng.choice(pool, size=min(k, len(pool)), replace=False))
    w = rng.dirichlet(np.ones(len(picks)) * 1.5)
    spec = blend({p: round(float(x), 3) for p, x in zip(picks, w)}, name=f"bred-{gender}-{seed}")
    if mutate_v > 0.0:
        spec["mutate"] = {"seed": seed, "amount": mutate_v}
    spec["about"] = f"Option 4 - bred voice (seed {seed}): " + spec["about"].split(" blend ")[-1]
    return spec


# -- Option 8: text-described voice design ------------------------------------
def design(description: str, name: str | None = None) -> dict:
    d = description.lower()
    hit = {tag for tag, ws in WORDS.items() if any(re.search(rf"\b{re.escape(w)}\b", d) for w in ws.split())}
    gender = "f" if "f" in hit and "m" not in hit else "m" if "m" in hit and "f" not in hit else None
    accent = "uk" if "uk" in hit else "us" if "us" in hit else None
    quals = hit - {"f", "m", "uk", "us"}
    scores = {}
    for v, t in TAGS.items():
        tg = t.split()
        if gender and tg[0] != gender:
            continue
        s = sum(1.0 for q in quals if q in tg[2:])
        s += (2.0 if tg[1] == accent else -1.5) if accent else 0
        scores[v] = s
    top = sorted(scores, key=lambda v: (-scores[v], v))[:3]
    raw = np.array([scores[v] for v in top])
    w = np.exp((raw - raw.max()) / 1.2); w /= w.sum()
    spec = blend({v: round(float(x), 3) for v, x in zip(top, w)}, name=name or _slug(description),
                 lang="en-gb" if accent == "uk" else "en-us" if accent == "us" else None)
    speed = 1.0
    if quals & {"measured", "calm"}:
        speed -= 0.05
    if "energetic" in quals:
        speed += 0.07
    pers = {}
    if "playful" in quals:
        pers["amusement"] = 58
    if "calm" in quals:
        pers["excitement"] = 34
    if "energetic" in quals:
        pers["excitement"] = 66
    if "warm" in quals:
        pers["warmth"] = 92
    spec.update(speed=round(speed, 2), personality=pers, description=description,
                post={"warmth_db": 1.5 if "warm" in quals else 0.0, "high_db": 1.0 if "bright" in quals else 0.0},
                about=f"Option 8 - designed from text: \"{description}\"")
    if "deep" in quals:
        spec["base_f0"] -= 15
        spec["post"]["pitch_st"] = -1.0
    return spec
