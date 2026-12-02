"""Pure-stdlib newline-delimited JSON-RPC 2.0 stdio MCP server for zoe-voice.

Exposes zoe-voice synthesis, mood/policy transparency, ch-10 vocal pads,
singing, cymatics, zoe-body 44-segment vocal tract X-ray, Standard MIDI /
Atari ST Type 0 workflows, and consent/protected-audio guardrails over stdio
matching Zoe's stack (`protocolVersion: "2024-11-05"`).

All startup/diagnostic logs go strictly to ``sys.stderr``; ``sys.stdout``
carries only newline-delimited JSON-RPC 2.0 responses.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable

import mido
import numpy as np
import soundfile as sf

from . import anatomy, atari_midi, consent, cymatics, midi_io, paths, score, singing, synth, voices
from .engine import Zoe
from .mood import DEFAULT_BASELINE, DEFAULT_INTERESTS, Mood
from .paths import VOICES_DIR
from .score import CC, CONTROLS

SERVER_NAME = "zoe-voice"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

HONEST_IDENTITY: dict[str, bool] = {
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "impersonates_person": False,
}


# ---------------------------------------------------------------------------
# Validation, Path Guardrails & JSON Serialization Helpers
# ---------------------------------------------------------------------------


def _honest_identity() -> dict[str, bool]:
    return dict(HONEST_IDENTITY)


def _write_nonempty_wav(path: Path, audio: Any, sr: int) -> None:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        arr = np.zeros((1, arr.shape[1]) if arr.ndim == 2 else (1,), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr, int(sr))


def _reject_bool_int(
    name: str,
    val: Any,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def _reject_bool_float(
    name: str,
    val: Any,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {fv}")
    return fv


def _require_bool(name: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {val!r}")
    return bool(val)


def _require_nonempty_str(name: str, val: Any) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return val


def _validate_voice_name(val: Any) -> str:
    v = _require_nonempty_str("voice", val).strip()
    if "/" in v or "\\" in v or ".." in v or "\x00" in v or Path(v).name != v:
        raise ValueError(f"Invalid voice name: {v!r}")
    return v


def _assert_not_protected_path(raw_path: Any) -> Path:
    """Reject any path inside PROTECTED_DIRS lexically before any file I/O or stat."""
    if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
        raise ValueError("path must be a non-empty string")
    raw_str = str(raw_path)
    expanded = Path(raw_str).expanduser()
    lexical_abs = Path(os.path.abspath(str(expanded)))
    for prot in paths.PROTECTED_DIRS:
        prot_abs = Path(os.path.abspath(str(Path(prot).expanduser())))
        if lexical_abs == prot_abs or prot_abs in lexical_abs.parents:
            raise consent.ConsentError(
                f"Access denied: path '{raw_str}' is inside protected audio directory '{prot}'"
            )
    resolved = expanded.resolve(strict=False)
    for prot in paths.PROTECTED_DIRS:
        prot_res = Path(prot).expanduser().resolve(strict=False)
        if resolved == prot_res or prot_res in resolved.parents:
            raise consent.ConsentError(
                f"Access denied: path '{raw_str}' resolves inside protected audio directory '{prot}'"
            )
    return resolved


def _default_output_dir() -> Path:
    zoe_home = os.environ.get("ZOE_VOICE_HOME")
    if zoe_home and zoe_home.strip():
        out_dir = Path(zoe_home).expanduser() / "mcp_outputs"
    else:
        out_dir = Path(tempfile.gettempdir()) / "zoe_voice_mcp"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _default_out_path(prefix: str, suffix: str) -> Path:
    return _default_output_dir() / f"{prefix}_{uuid.uuid4().hex[:10]}{suffix}"


def _pick_arg(args: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in args and args[k] is not None:
            return args[k]
    return None


def _round_state(state: dict[str, float]) -> dict[str, float]:
    return {k: round(float(state[k]), 3) for k in CONTROLS}


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {val!r} is not allowed")


def _is_valid_request_id(req_id: Any) -> bool:
    if req_id is None:
        return True
    if isinstance(req_id, bool):
        return False
    if isinstance(req_id, (str, int)):
        return True
    if isinstance(req_id, float):
        return math.isfinite(req_id)
    return False


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in output payload: {obj!r}")
        return obj
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if hasattr(obj, "tolist"):
        return _json_safe(obj.tolist())
    if hasattr(obj, "item"):
        return _json_safe(obj.item())
    return str(obj)


# ---------------------------------------------------------------------------
# Stateful Session (Shared Mood & Validated Voice Cache)
# ---------------------------------------------------------------------------


class ZoeMcpSession:
    """Holds persistent Mood state and validated Zoe instances for one stdio MCP session."""

    def __init__(self, default_voice: str = "zoe-native") -> None:
        self.default_voice = default_voice
        self.active_voice = default_voice
        self.mood = Mood(DEFAULT_BASELINE, DEFAULT_INTERESTS)
        self.turn = 0
        self._zoes: dict[str, Zoe] = {}

    def get_zoe(self, voice: str | None = None, *, validate_backend: bool = True) -> Zoe:
        vname = _validate_voice_name(voice if voice is not None else self.active_voice)
        if vname in self._zoes:
            z = self._zoes[vname]
            if z.spec.get("backend") != "reference":
                z.mood = self.mood
                z.turn = self.turn
                return z
            self._zoes.pop(vname, None)
        z = Zoe(vname, auto_vocals=False)
        z.mood = self.mood
        z.turn = self.turn
        if z.spec.get("backend") == "reference":
            raw_dir = z.spec.get("dir", z.spec.get("name", vname))
            if not isinstance(raw_dir, (str, Path)) or not str(raw_dir).strip():
                raise consent.ConsentError("reference voice spec 'dir' must be a non-empty string")
            raw_dir_str = str(raw_dir)
            if raw_dir_str.lstrip().startswith("~"):
                _assert_not_protected_path(raw_dir_str.lstrip())
            consent_path = (VOICES_DIR / raw_dir_str / "consent.json").resolve(strict=False)
            voices_root = VOICES_DIR.resolve(strict=False)
            if voices_root not in consent_path.parents:
                raise ValueError(f"Invalid reference voice directory: {raw_dir_str!r}")
            status = _inspect_consent_slot(consent_path, "tts_clone")
            if not status["consented"]:
                raise consent.ConsentError(status["reason"])
        if validate_backend:
            _ = z.renderer.backend
        if z.spec.get("backend") != "reference":
            self._zoes[vname] = z
        return z

    def reset_mood(self) -> None:
        self.mood.state = dict(self.mood.baseline)
        self.mood.strikes = 0
        self.mood.history.clear()
        self.mood.boundary_i = 0


# ---------------------------------------------------------------------------
# Tool Implementations (13 Tools)
# ---------------------------------------------------------------------------


def tool_zoe_voice_status(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    include_stock = args.get("include_stock", True)
    include_stock = _require_bool("include_stock", include_stock)
    all_voices = voices.list_voices()
    if not include_stock:
        all_voices = [(n, a) for n, a in all_voices if not n.startswith("stock:")]
    policy, reason = session.mood.policy()
    return {
        "server": {
            "name": SERVER_NAME,
            "version": SERVER_VERSION,
            "protocol_version": DEFAULT_PROTOCOL_VERSION,
        },
        "active_voice": session.active_voice,
        "available_voices": [n for n, _ in all_voices],
        "voices": [{"name": n, "about": a} for n, a in all_voices],
        "songs": sorted(singing.BUILT_IN_SONGS.keys()),
        "synth_presets": list(synth.SYNTH_PRESETS),
        "vocals": list(score.VOCALS),
        "vocal_notes": dict(score.VOCAL_NOTES),
        "cc_numbers": dict(score.CC_NUMBERS),
        "midi_ports": atari_midi.list_midi_ports(),
        "state": _round_state(session.mood.state),
        "strikes": int(session.mood.strikes),
        "policy": policy,
        "reason": reason,
        "turn": int(session.turn),
        "protected_dirs": [str(d) for d in paths.PROTECTED_DIRS],
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_get_mood(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    _ = args
    policy, reason = session.mood.policy()
    st = _round_state(session.mood.state)
    return {
        "state": st,
        "mood": dict(st),
        "baseline": _round_state(session.mood.baseline),
        "strikes": int(session.mood.strikes),
        "tolerance": int(session.mood.tolerance),
        "policy": policy,
        "reason": reason,
        "cc_numbers": dict(score.CC_NUMBERS),
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_set_mood(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    reset_flag = args.get("reset", False)
    if reset_flag is None:
        reset_flag = False
    reset_flag = _require_bool("reset", reset_flag)
    if reset_flag:
        session.reset_mood()

    if "strikes" in args and args["strikes"] is not None:
        session.mood.strikes = _reject_bool_int("strikes", args["strikes"], min_val=0)

    for ctrl in CONTROLS:
        if ctrl in args and args[ctrl] is not None:
            val = _reject_bool_float(ctrl, args[ctrl])
            session.mood.set(ctrl, val)

    policy, reason = session.mood.policy()
    st = _round_state(session.mood.state)
    return {
        "reset": reset_flag,
        "state": st,
        "mood": dict(st),
        "baseline": _round_state(session.mood.baseline),
        "strikes": int(session.mood.strikes),
        "tolerance": int(session.mood.tolerance),
        "policy": policy,
        "reason": reason,
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_appraise(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    user_text = _pick_arg(args, ("user_text", "text"))
    user_text = _require_nonempty_str("user_text", user_text)
    ap = session.mood.hear(user_text)
    policy, reason = session.mood.policy()
    return {
        "user_text": user_text,
        "policy": policy,
        "reason": reason,
        "appraisal": {
            "rude": bool(ap.rude),
            "apology": bool(ap.apology),
            "deltas": {k: round(float(ap.deltas.get(k, 0.0)), 3) for k in CONTROLS},
            "notes": list(ap.notes),
        },
        "notes": list(ap.notes),
        "state": _round_state(session.mood.state),
        "strikes": int(session.mood.strikes),
        "tolerance": int(session.mood.tolerance),
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_speak(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    text = _require_nonempty_str("text", args.get("text"))
    voice_raw = args.get("voice")
    voice = _validate_voice_name(voice_raw) if voice_raw is not None else session.active_voice

    out_wav_raw = _pick_arg(args, ("out_wav", "wav_path", "out_path", "output_path"))
    out_wav_path = (
        _assert_not_protected_path(out_wav_raw)
        if out_wav_raw is not None
        else _default_out_path("speak", ".wav")
    )

    out_midi_raw = _pick_arg(args, ("out_midi", "midi_path"))
    out_midi_path = _assert_not_protected_path(out_midi_raw) if out_midi_raw is not None else None

    auto_vocals = _require_bool("auto_vocals", args.get("auto_vocals", False))
    spatial_3d = _require_bool("spatial_3d", args.get("spatial_3d", False))
    azimuth_deg = _reject_bool_float("azimuth_deg", args.get("azimuth_deg", 0.0))
    elevation_deg = _reject_bool_float("elevation_deg", args.get("elevation_deg", 0.0))
    seed = _reject_bool_int("seed", args.get("seed", 0), min_val=0)

    user_text = args.get("user_text")
    if user_text is not None and not isinstance(user_text, str):
        raise ValueError("user_text must be a string")

    z = session.get_zoe(voice, validate_backend=True)
    session.active_voice = voice
    z.seed = seed

    if user_text is not None:
        perf = z.respond(text, user_text=user_text)
    else:
        perf = z.perform(text, auto_vocals=auto_vocals)
        policy, reason = session.mood.policy()
        perf.policy, perf.reason = policy, reason

    session.turn = z.turn

    if spatial_3d:
        stereo = singing.spatialize_binaural_3d(
            perf.audio,
            sr=perf.sr,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
        )
        _write_nonempty_wav(out_wav_path, stereo, perf.sr)
        channels = 2
    else:
        perf.save(out_wav_path)
        channels = 1

    if out_midi_path is not None:
        perf.save_midi(out_midi_path)

    xray = (
        anatomy.telemetry_to_dict(perf.body_telemetry, max_frames=40)
        if perf.body_telemetry is not None
        else None
    )
    return {
        "voice": voice,
        "out_wav": str(out_wav_path),
        "wav_path": str(out_wav_path),
        "out_midi": str(out_midi_path) if out_midi_path is not None else None,
        "sr": int(perf.sr),
        "channels": channels,
        "duration_s": round(float(perf.duration), 4),
        "policy": perf.policy,
        "reason": perf.reason,
        "state": _round_state(perf.state),
        "strikes": int(session.mood.strikes),
        "summary": _json_safe(perf.summary()),
        "body_xray": xray,
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_trigger_vocal(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    vocal_raw = _require_nonempty_str("vocal", args.get("vocal"))
    v_name = score.canonical(vocal_raw)
    if v_name not in score.VOCALS:
        raise ValueError(f"Unknown vocal pad {vocal_raw!r}; choose from {score.VOCALS}")

    velocity = _reject_bool_int("velocity", args.get("velocity", 90), min_val=1, max_val=127)
    seed = _reject_bool_int("seed", args.get("seed", 0), min_val=0)
    voice_raw = args.get("voice")
    voice = _validate_voice_name(voice_raw) if voice_raw is not None else session.active_voice

    out_wav_raw = _pick_arg(args, ("out_wav", "wav_path", "out_path", "output_path"))
    out_wav_path = (
        _assert_not_protected_path(out_wav_raw)
        if out_wav_raw is not None
        else _default_out_path(f"vocal_{v_name}", ".wav")
    )

    z = session.get_zoe(voice, validate_backend=True)
    session.active_voice = voice
    z.seed = seed

    perf = z.perform(f"[{v_name} {velocity}]", auto_vocals=False)
    policy, reason = session.mood.policy()
    perf.policy, perf.reason = policy, reason
    session.turn = z.turn

    perf.save(out_wav_path)
    return {
        "vocal": v_name,
        "midi_note": int(score.VOCAL_NOTES[v_name]),
        "channel": 10,
        "velocity": int(velocity),
        "voice": voice,
        "out_wav": str(out_wav_path),
        "wav_path": str(out_wav_path),
        "sr": int(perf.sr),
        "duration_s": round(float(perf.duration), 4),
        "policy": policy,
        "reason": reason,
        "state": _round_state(session.mood.state),
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_sing(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    _ = session
    song_raw = _pick_arg(args, ("song", "lyrics", "text"))
    song = _require_nonempty_str("song", song_raw if song_raw is not None else "zoe")
    backend = _require_nonempty_str("backend", args.get("backend", "native"))

    bpm_raw = args.get("bpm")
    bpm = (
        _reject_bool_float("bpm", bpm_raw, min_val=20.0, max_val=400.0)
        if bpm_raw is not None
        else None
    )
    spatial_3d = _require_bool("spatial_3d", args.get("spatial_3d", True))
    harmony = _require_bool("harmony", args.get("harmony", False))
    azimuth_deg = _reject_bool_float("azimuth_deg", args.get("azimuth_deg", 0.0))
    elevation_deg = _reject_bool_float("elevation_deg", args.get("elevation_deg", 0.0))
    seed = _reject_bool_int("seed", args.get("seed", 0), min_val=0)

    out_wav_raw = _pick_arg(args, ("out_wav", "wav_path", "out_path", "output_path"))
    out_wav_path = (
        _assert_not_protected_path(out_wav_raw)
        if out_wav_raw is not None
        else _default_out_path("sing", ".wav")
    )

    res = singing.sing_song(
        song_or_lyrics=song,
        backend=backend,
        bpm=bpm,
        spatial_3d=spatial_3d,
        harmony=harmony,
        seed=seed,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
    )
    if spatial_3d:
        audio_arr = res["stereo"]
    elif harmony:
        audio_arr = res["stereo"].mean(axis=1)
    else:
        audio_arr = res["audio"]
    _write_nonempty_wav(out_wav_path, audio_arr, int(res["sr"]))
    channels = int(audio_arr.shape[1]) if getattr(audio_arr, "ndim", 1) == 2 else 1
    duration_s = float(audio_arr.shape[0]) / float(res["sr"])

    cym_preview = [
        {
            "phoneme": str(c["phoneme"]),
            "modes": [int(x) for x in c["modes"]],
            "kloster_a_tau": int(c["kloster_a_tau"]),
            "kloster_h2": float(c["kloster_h2"]),
        }
        for c in res.get("cymatics_preview", [])
    ]
    return {
        "title": str(res["title"]),
        "song_id": str(res["song_id"]),
        "backend": str(res["backend"]),
        "bpm": float(res["bpm"]),
        "spatial_3d": spatial_3d,
        "harmony": harmony,
        "sr": int(res["sr"]),
        "channels": channels,
        "duration_s": round(duration_s, 4),
        "out_wav": str(out_wav_path),
        "wav_path": str(out_wav_path),
        "note_count": len(res.get("midi_notes", [])),
        "midi_notes": _json_safe(res.get("midi_notes", [])),
        "cymatics_preview": cym_preview,
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_cymatics(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    _ = session
    phoneme_raw = _require_nonempty_str("phoneme", args.get("phoneme"))
    phoneme = phoneme_raw.strip().upper()
    f0_hz = _reject_bool_float("f0_hz", args.get("f0_hz", 232.0), strictly_positive=True)
    grid_size = _reject_bool_int("grid_size", args.get("grid_size", 64), min_val=1, max_val=256)
    formant_strength = _reject_bool_float(
        "formant_strength", args.get("formant_strength", 0.65), min_val=0.0, max_val=2.0
    )
    include_gem_raster = _require_bool("include_gem_raster", args.get("include_gem_raster", False))
    include_plate = _require_bool("include_plate", args.get("include_plate", False))

    res = cymatics.render_phoneme_cymatics(phoneme, f0_hz=f0_hz, grid_size=grid_size)
    out: dict[str, Any] = {
        "phoneme": str(res["phoneme"]),
        "ipa": str(res["ipa"]),
        "f0_hz": float(res["f0_hz"]),
        "modes": [int(m) for m in res["modes"]],
        "grid_size": int(res["grid_size"]),
        "kloster_a_tau": int(res["kloster_a_tau"]),
        "kloster_fill_fraction": float(res["kloster_fill_fraction"]),
        "kloster_h2": float(res["kloster_h2"]),
        "honest_identity": _honest_identity(),
    }
    if include_gem_raster:
        out["gem_raster"] = cymatics.encode_gem_3bitplane_raster(
            res["plate"], formant_strength=formant_strength
        )
    if include_plate:
        out["plate"] = [[round(float(v), 5) for v in row] for row in res["plate"]]
    return out


def tool_zoe_voice_anatomy_xray(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    text = _require_nonempty_str("text", args.get("text", "Hello, I am Zoe."))
    voice = _validate_voice_name(args.get("voice", "zoe-body"))
    max_frames = _reject_bool_int("max_frames", args.get("max_frames", 60), min_val=1, max_val=240)
    seed = _reject_bool_int("seed", args.get("seed", 0), min_val=0)

    out_wav_raw = _pick_arg(args, ("out_wav", "wav_path", "out_path", "output_path"))
    out_wav_path = _assert_not_protected_path(out_wav_raw) if out_wav_raw is not None else None

    spec = voices.load(voice)
    if spec.get("backend") != "anatomy":
        raise ValueError(
            f"Voice {voice!r} uses backend {spec.get('backend')!r}; zoe_voice_anatomy_xray requires an 'anatomy' voice (e.g. 'zoe-body')"
        )

    z = session.get_zoe(voice, validate_backend=True)
    z.seed = seed
    perf = z.perform(text, auto_vocals=False)
    policy, reason = session.mood.policy()
    session.turn = z.turn

    if out_wav_path is not None:
        perf.save(out_wav_path)

    tel = perf.body_telemetry
    tel_dict = anatomy.telemetry_to_dict(tel, max_frames=max_frames)
    ascii_xray = (
        anatomy.render_xray(tel, g=getattr(tel, "genome", None), max_snaps=5)
        if tel is not None
        else ""
    )
    return {
        "voice": voice,
        "text": text,
        "sr": int(perf.sr),
        "duration_s": round(float(perf.duration), 4),
        "out_wav": str(out_wav_path) if out_wav_path is not None else None,
        "telemetry": tel_dict,
        "body_xray": tel_dict,
        "ascii_xray": ascii_xray,
        "policy": policy,
        "reason": reason,
        "state": _round_state(perf.state),
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_export_midi(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    score_raw = _pick_arg(args, ("score", "markup", "text"))
    markup = _require_nonempty_str("score", score_raw)

    voice_raw = args.get("voice")
    voice = _validate_voice_name(voice_raw) if voice_raw is not None else session.active_voice
    fmt = _reject_bool_int("fmt", args.get("fmt", 1), min_val=0, max_val=1)
    tpb = _reject_bool_int("tpb", args.get("tpb", 480), min_val=1, max_val=32767)
    tempo_us = _reject_bool_int("tempo_us", args.get("tempo_us", 500000), min_val=1)
    seed = _reject_bool_int("seed", args.get("seed", 0), min_val=0)

    out_midi_raw = _pick_arg(args, ("out_midi", "midi_path", "out_path", "output_path"))
    out_midi_path = (
        _assert_not_protected_path(out_midi_raw)
        if out_midi_raw is not None
        else _default_out_path("export", ".mid")
    )

    z = session.get_zoe(voice, validate_backend=True)
    session.active_voice = voice
    z.seed = seed

    perf = z.perform(markup, auto_vocals=False)
    session.turn = z.turn

    midi_io.export(perf.timeline, out_midi_path, fmt=fmt, tpb=tpb, tempo_us=tempo_us)
    inspect = atari_midi.inspect_midi(out_midi_path)
    policy, reason = session.mood.policy()
    return {
        "out_midi": str(out_midi_path),
        "midi_path": str(out_midi_path),
        "format": fmt,
        "tpb": tpb,
        "tempo_us": tempo_us,
        "voice": voice,
        "duration_s": round(float(perf.duration), 4),
        "inspect": _json_safe(inspect),
        "policy": policy,
        "reason": reason,
        "state": _round_state(perf.state),
        "honest_identity": _honest_identity(),
    }


def tool_zoe_voice_atari_convert(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    _ = session
    in_raw = _pick_arg(args, ("in_path", "midi_path", "input_path", "src"))
    in_path = _assert_not_protected_path(in_raw)

    out_raw = _pick_arg(args, ("out_path", "out_midi", "output_path", "dst"))
    out_path = (
        _assert_not_protected_path(out_raw)
        if out_raw is not None
        else _default_out_path("atari_type0", ".mid")
    )

    tpb = _reject_bool_int("tpb", args.get("tpb", 192), min_val=1, max_val=32767)
    flatten_tempo = _require_bool("flatten_tempo", args.get("flatten_tempo", True))
    trim_cc = _require_bool("trim_cc", args.get("trim_cc", True))
    remove_sustain = _require_bool("remove_sustain", args.get("remove_sustain", False))

    if not in_path.is_file():
        raise FileNotFoundError(f"Input MIDI file not found: {in_path}")

    res = atari_midi.convert_to_atari_type0(
        in_path,
        out_path,
        tpb=tpb,
        flatten_tempo=flatten_tempo,
        trim_cc=trim_cc,
        remove_sustain=remove_sustain,
    )
    out = _json_safe(res)
    out["midi_path"] = str(out_path)
    out["honest_identity"] = _honest_identity()
    return out


def tool_zoe_voice_render_midi(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    midi_raw = _pick_arg(args, ("midi_path", "in_path", "path"))
    midi_path = _assert_not_protected_path(midi_raw)

    out_raw = _pick_arg(args, ("out_wav", "wav_path", "out_path", "output_path"))
    out_wav_path = (
        _assert_not_protected_path(out_raw)
        if out_raw is not None
        else _default_out_path("midi_render", ".wav")
    )

    voice_raw = args.get("voice")
    voice = _validate_voice_name(voice_raw) if voice_raw is not None else session.active_voice
    gap_rest = _reject_bool_float("gap_rest", args.get("gap_rest", 0.35), strictly_positive=True)
    psg_preview = _require_bool("psg_preview", args.get("psg_preview", False))
    seed = _reject_bool_int("seed", args.get("seed", 0), min_val=0)

    if not midi_path.is_file():
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")

    if psg_preview:
        audio, sr = atari_midi.preview_midi_psg(midi_path)
        _write_nonempty_wav(out_wav_path, audio, int(sr))
        events: list[Any] = []
        markup = ""
    else:
        z = session.get_zoe(voice, validate_backend=True)
        session.active_voice = voice
        events = midi_io.import_midi(midi_path, gap_rest=gap_rest)
        markup = score.to_markup(events)
        audio, _ = z.renderer.render(events, dict(session.mood.state), seed=seed)
        sr = 24000
        if len(audio) == 0:
            mid = mido.MidiFile(str(midi_path))
            has_notes = any(
                msg.type == "note_on" and msg.velocity > 0
                for tr in mid.tracks
                for msg in tr
            )
            if not has_notes:
                raise ValueError(f"MIDI file {midi_path} contains no renderable events")
            audio, sr = atari_midi.preview_midi_psg(midi_path)
        for ev in events:
            if isinstance(ev, CC):
                session.mood.set(ev.name, ev.value)
        session.turn += 1
        _write_nonempty_wav(out_wav_path, audio, int(sr))

    policy, reason = session.mood.policy()
    duration_s = float(len(audio)) / float(sr)
    return {
        "midi_path": str(midi_path),
        "out_wav": str(out_wav_path),
        "wav_path": str(out_wav_path),
        "voice": voice,
        "psg_preview": psg_preview,
        "sr": int(sr),
        "duration_s": round(duration_s, 4),
        "event_count": len(events),
        "score": markup,
        "policy": policy,
        "reason": reason,
        "state": _round_state(session.mood.state),
        "honest_identity": _honest_identity(),
    }


def _inspect_consent_slot(rec_file: Path, purpose: str) -> dict[str, Any]:
    """Check a single reference voice's consent.json without touching PROTECTED_DIRS."""
    try:
        _assert_not_protected_path(rec_file)
        if not rec_file.exists():
            return {
                "record_path": str(rec_file),
                "consented": False,
                "reason": f"no consent record at {rec_file}",
            }
        raw_rec = json.loads(rec_file.read_text())
        if not isinstance(raw_rec, dict):
            raise consent.ConsentError("consent record must be a JSON object")
        ev_raw = raw_rec.get("evidence")
        if ev_raw is not None:
            if not isinstance(ev_raw, str) or not ev_raw.strip():
                raise consent.ConsentError("consent record field 'evidence' must be a non-empty string")
            if ev_raw.lstrip().startswith("~"):
                _assert_not_protected_path(ev_raw.lstrip())
            _assert_not_protected_path((rec_file.parent / ev_raw).expanduser())
        refs = raw_rec.get("reference_audio", [])
        if refs is not None:
            if not isinstance(refs, list):
                raise consent.ConsentError("consent record field 'reference_audio' must be a list")
            for ref in refs:
                if not isinstance(ref, dict):
                    raise consent.ConsentError("consent record 'reference_audio' entry must be an object")
                ref_raw = str(ref.get("path", ""))
                if ref_raw.lstrip().startswith("~"):
                    _assert_not_protected_path(ref_raw.lstrip())
                ref_path = (rec_file.parent / ref_raw).expanduser()
                _assert_not_protected_path(ref_path)
        rec = consent.verify(rec_file, purpose)
        return {
            "record_path": str(rec_file),
            "consented": True,
            "speaker": rec.get("speaker"),
            "relationship": rec.get("relationship"),
            "scope": list(rec.get("scope", [])),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "record_path": str(rec_file),
            "consented": False,
            "reason": str(exc),
        }


def tool_zoe_voice_consent_status(session: ZoeMcpSession, args: dict[str, Any]) -> dict[str, Any]:
    _ = session
    purpose = _require_nonempty_str("purpose", args.get("purpose", "tts_clone"))
    if purpose not in consent.PURPOSES:
        raise ValueError(f"Unknown purpose {purpose!r}; choose from {consent.PURPOSES}")

    record_check: dict[str, Any] | None = None
    record_raw = args.get("record_path")
    if record_raw is not None:
        rec_p = _assert_not_protected_path(record_raw)
        record_check = _inspect_consent_slot(rec_p, purpose)

    slots: list[str] = ["actor", "self"]
    voice_arg = args.get("voice")
    if voice_arg is not None:
        v_str = _validate_voice_name(voice_arg)
        if v_str not in slots:
            slots.append(v_str)

    reference_voices: dict[str, Any] = {}
    voices_root = VOICES_DIR.resolve(strict=False)
    for slot in slots:
        try:
            spec = voices.load(slot)
        except Exception as exc:  # noqa: BLE001
            reference_voices[slot] = {"consented": False, "reason": str(exc)}
            continue
        if spec.get("backend") != "reference":
            reference_voices[slot] = {
                "backend": spec.get("backend"),
                "requires_reference_consent": False,
                "consented": True,
            }
            continue
        raw_dir = str(spec.get("dir", slot))
        rec_file = (VOICES_DIR / raw_dir / "consent.json").resolve(strict=False)
        if voices_root not in rec_file.parents:
            reference_voices[slot] = {"consented": False, "reason": f"Invalid reference voice directory: {raw_dir!r}"}
            continue
        status = _inspect_consent_slot(rec_file, purpose)
        status["backend"] = "reference"
        status["requires_reference_consent"] = True
        reference_voices[slot] = status

    protected_dirs = list(paths.PROTECTED_DIRS)
    has_protected_dirs = len(protected_dirs) > 0
    any_present = any(Path(d).is_dir() for d in protected_dirs)
    protected_audio_blocked = has_protected_dirs and (
        not any_present or bool(consent._protected_hashes())
    )

    return {
        "purpose": purpose,
        "protected_dirs": [
            {
                "path": str(d),
                "protected": True,
                "blocked_without_explicit_consent": True,
                "requires_scope": "use_existing_public_recordings",
            }
            for d in protected_dirs
        ],
        "protected_audio_blocked": protected_audio_blocked,
        "purposes": list(consent.PURPOSES),
        "relationships": list(consent.RELATIONSHIPS),
        "reference_voices": reference_voices,
        "record_check": record_check,
        "honest_identity": _honest_identity(),
    }


# ---------------------------------------------------------------------------
# Tool Definitions & JSON-RPC 2.0 Dispatch
# ---------------------------------------------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "name": "zoe_voice_status",
        "description": "Report available zoe-voice voices, active voice, mood state, policy, songs, synth presets, MIDI ports, protected audio guardrails, and honest-identity metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_stock": {
                    "type": "boolean",
                    "description": "Include stock:* Kokoro/espeak voices (default true).",
                    "default": True,
                }
            },
        },
    },
    {
        "name": "zoe_voice_get_mood",
        "description": "Inspect current 5-knob MIDI mood state (CC 20-24: excitement, boredom, warmth, amusement, irritation), baseline, strikes, and rudeness policy.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "zoe_voice_set_mood",
        "description": "Update any subset of mood controllers (clamped to [0, 127]), optionally reset mood/strikes to baseline, and return updated policy transparency.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "excitement": {"type": "number", "minimum": 0, "maximum": 127},
                "boredom": {"type": "number", "minimum": 0, "maximum": 127},
                "warmth": {"type": "number", "minimum": 0, "maximum": 127},
                "amusement": {"type": "number", "minimum": 0, "maximum": 127},
                "irritation": {"type": "number", "minimum": 0, "maximum": 127},
                "reset": {
                    "type": "boolean",
                    "description": "Reset mood state to baseline and clear strikes before applying values.",
                    "default": False,
                },
                "strikes": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional explicit strike count override.",
                },
            },
        },
    },
    {
        "name": "zoe_voice_appraise",
        "description": "Appraise human user text via Mood.hear(), updating mood controllers, strikes, and returning explicit policy (speak/boundary/terse/silent) and reason.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user_text": {
                    "type": "string",
                    "description": "Human utterance to appraise.",
                }
            },
            "required": ["user_text"],
        },
    },
    {
        "name": "zoe_voice_speak",
        "description": "Synthesize ZoeScore markup or plain text using zoe-native, zoe-body, synth, or consented voices, saving WAV (and optional MIDI) with policy & mood telemetry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text or ZoeScore markup to speak."},
                "voice": {
                    "type": "string",
                    "description": "Voice preset name (e.g. zoe-native, zoe-body, zoe-chip, synth:atari-psg).",
                    "default": "zoe-native",
                },
                "out_wav": {"type": "string", "description": "Optional output WAV path."},
                "out_midi": {"type": "string", "description": "Optional output Standard MIDI path."},
                "user_text": {
                    "type": "string",
                    "description": "Optional user prompt to appraise via Zoe.respond() before speaking.",
                },
                "auto_vocals": {"type": "boolean", "default": False},
                "spatial_3d": {"type": "boolean", "default": False},
                "azimuth_deg": {"type": "number", "default": 0.0},
                "elevation_deg": {"type": "number", "default": 0.0},
                "seed": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": ["text"],
        },
    },
    {
        "name": "zoe_voice_trigger_vocal",
        "description": "Trigger a channel-10 vocal drum pad (breath=36, gasp=37, sigh=38, hmm=40, chuckle=42, laugh=46) and write a WAV file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vocal": {
                    "type": "string",
                    "enum": list(score.VOCALS),
                    "description": "Vocal pad name.",
                },
                "velocity": {"type": "integer", "minimum": 1, "maximum": 127, "default": 90},
                "voice": {"type": "string", "default": "zoe-native"},
                "out_wav": {"type": "string", "description": "Optional output WAV path."},
                "seed": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": ["vocal"],
        },
    },
    {
        "name": "zoe_voice_sing",
        "description": "Synthesize pitched singing for built-in songs ('zoe', 'daisy', 'vowels') or custom lyrics with optional 3D binaural spatialization and harmony.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "song": {
                    "type": "string",
                    "description": "Built-in song id ('zoe', 'daisy', 'vowels') or custom lyrics.",
                    "default": "zoe",
                },
                "backend": {
                    "type": "string",
                    "description": "Singing backend ('native' or 'anatomy').",
                    "default": "native",
                },
                "bpm": {"type": ["number", "null"], "description": "Optional tempo override in BPM."},
                "spatial_3d": {"type": "boolean", "default": True},
                "harmony": {"type": "boolean", "default": False},
                "azimuth_deg": {"type": "number", "default": 0.0},
                "elevation_deg": {"type": "number", "default": 0.0},
                "seed": {"type": "integer", "minimum": 0, "default": 0},
                "out_wav": {"type": "string", "description": "Optional output WAV path."},
            },
        },
    },
    {
        "name": "zoe_voice_cymatics",
        "description": "Compute Chladni standing-wave sand plate eigenmodes, Kloster A_tau(p) & H_2 dispersion, and optional GEM 3-bitplane VDI raster for a phoneme.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "phoneme": {"type": "string", "description": "ARPAbet phoneme symbol (e.g. IY, AA, UW)."},
                "f0_hz": {"type": "number", "default": 232.0},
                "grid_size": {"type": "integer", "minimum": 1, "maximum": 256, "default": 64},
                "formant_strength": {"type": "number", "minimum": 0.0, "maximum": 2.0, "default": 0.65},
                "include_gem_raster": {"type": "boolean", "default": False},
                "include_plate": {"type": "boolean", "default": False},
            },
            "required": ["phoneme"],
        },
    },
    {
        "name": "zoe_voice_anatomy_xray",
        "description": "Run zoe-body physical vocal tract simulation and return 44-segment X-ray telemetry (diam_oral, velum, lung_vol, formants_hz, snapshots) plus ASCII cross-section.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "default": "Hello, I am Zoe."},
                "voice": {"type": "string", "default": "zoe-body"},
                "max_frames": {"type": "integer", "minimum": 1, "maximum": 240, "default": 60},
                "out_wav": {"type": "string", "description": "Optional output WAV path."},
                "seed": {"type": "integer", "minimum": 0, "default": 0},
            },
        },
    },
    {
        "name": "zoe_voice_render_midi",
        "description": "Import a Standard MIDI file (ch-1 lyrics/notes, CC 20-24, ch-10 vocals, REST markers) and render audio WAV (or Atari PSG preview).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "midi_path": {"type": "string", "description": "Input .mid file path."},
                "out_wav": {"type": "string", "description": "Optional output WAV path."},
                "voice": {"type": "string", "default": "zoe-native"},
                "gap_rest": {"type": "number", "default": 0.35},
                "psg_preview": {"type": "boolean", "default": False},
                "seed": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": ["midi_path"],
        },
    },
    {
        "name": "zoe_voice_export_midi",
        "description": "Perform a ZoeScore string and export a Standard MIDI File (SMF Type 0 or 1, selectable PPQN and tempo) with inspection metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "score": {"type": "string", "description": "ZoeScore markup or text to export."},
                "out_midi": {"type": "string", "description": "Optional output .mid file path."},
                "voice": {"type": "string", "default": "zoe-native"},
                "fmt": {"type": "integer", "enum": [0, 1], "default": 1},
                "tpb": {"type": "integer", "minimum": 1, "maximum": 32767, "default": 480},
                "tempo_us": {"type": "integer", "minimum": 1, "default": 500000},
                "seed": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": ["score"],
        },
    },
    {
        "name": "zoe_voice_atari_convert",
        "description": "Convert a Standard MIDI file into Atari ST / Cubase SMF Type 0 (ONETEMPO, CTL_TRIM, optional REMV_SUS) while guarding protected directories.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "in_path": {"type": "string", "description": "Input Standard MIDI file path."},
                "out_path": {"type": "string", "description": "Optional output Atari SMF Type 0 path."},
                "tpb": {"type": "integer", "minimum": 1, "maximum": 32767, "default": 192},
                "flatten_tempo": {"type": "boolean", "default": True},
                "trim_cc": {"type": "boolean", "default": True},
                "remove_sustain": {"type": "boolean", "default": False},
            },
            "required": ["in_path"],
        },
    },
    {
        "name": "zoe_voice_consent_status",
        "description": "Inspect consent status for reference voice slots and report protected audio directory guardrails without scanning or touching protected files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "voice": {"type": "string", "description": "Optional specific voice slot to inspect."},
                "record_path": {"type": "string", "description": "Optional consent.json path to verify."},
                "purpose": {"type": "string", "default": "tts_clone"},
            },
        },
    },
]

_TOOL_DISPATCH: dict[str, Callable[[ZoeMcpSession, dict[str, Any]], dict[str, Any]]] = {
    "zoe_voice_status": tool_zoe_voice_status,
    "zoe_voice_get_mood": tool_zoe_voice_get_mood,
    "zoe_voice_set_mood": tool_zoe_voice_set_mood,
    "zoe_voice_appraise": tool_zoe_voice_appraise,
    "zoe_voice_speak": tool_zoe_voice_speak,
    "zoe_voice_trigger_vocal": tool_zoe_voice_trigger_vocal,
    "zoe_voice_sing": tool_zoe_voice_sing,
    "zoe_voice_cymatics": tool_zoe_voice_cymatics,
    "zoe_voice_anatomy_xray": tool_zoe_voice_anatomy_xray,
    "zoe_voice_render_midi": tool_zoe_voice_render_midi,
    "zoe_voice_export_midi": tool_zoe_voice_export_midi,
    "zoe_voice_atari_convert": tool_zoe_voice_atari_convert,
    "zoe_voice_consent_status": tool_zoe_voice_consent_status,
}


def handle_request(req: dict[str, Any], session: ZoeMcpSession) -> dict[str, Any] | None:
    req_id = req.get("id")
    if not _is_valid_request_id(req_id):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {
                "code": -32600,
                "message": "Invalid Request: id must be a string, finite number, or null",
            },
        }

    if req.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32600,
                "message": "Invalid Request: jsonrpc must be '2.0'",
            },
        }

    method = req.get("method")
    if not isinstance(method, str) or not method.strip():
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: method must be a non-empty string"},
        }

    # Notifications have no id and MUST emit zero stdout bytes.
    if req_id is None:
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    raw_params = req.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif not isinstance(raw_params, dict):
        return err(-32602, "params must be a JSON object")
    else:
        params = raw_params

    if method == "initialize":
        proto = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
        return ok(
            {
                "protocolVersion": proto,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
        )

    if method == "ping":
        return ok({})

    if method == "tools/list":
        return ok({"tools": TOOLS})

    if method == "tools/call":
        name = params.get("name")
        if not isinstance(name, str) or name not in _TOOL_DISPATCH:
            return err(-32602, f"Unknown tool: {name!r}")
        raw_arguments = params.get("arguments")
        if raw_arguments is None:
            arguments: dict[str, Any] = {}
        elif not isinstance(raw_arguments, dict):
            return err(-32602, "Tool arguments must be a JSON object")
        else:
            arguments = raw_arguments

        try:
            with contextlib.redirect_stdout(sys.stderr):
                payload = _TOOL_DISPATCH[name](session, arguments)
                payload["honest_identity"] = _honest_identity()
                text = json.dumps(
                    payload,
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            return ok(
                {
                    "content": [{"type": "text", "text": text}],
                    "structuredContent": payload,
                    "isError": False,
                }
            )
        except Exception as exc:  # noqa: BLE001
            error_payload = {
                "error": str(exc),
                "honest_identity": _honest_identity(),
            }
            text = json.dumps(
                error_payload,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            return ok(
                {
                    "content": [{"type": "text", "text": text}],
                    "structuredContent": error_payload,
                    "isError": True,
                }
            )

    return err(-32601, f"Method not found: {method!r}")


def serve_stdio(session: ZoeMcpSession | None = None) -> int:
    saved_stdout_fd: int | None = None
    real_stdout = sys.stdout
    try:
        stdout_fd = sys.stdout.fileno()
    except (io.UnsupportedOperation, AttributeError, ValueError, OSError):
        stdout_fd = None

    if stdout_fd == 1:
        saved_stdout_fd = os.dup(1)
        real_stdout = os.fdopen(saved_stdout_fd, "w", encoding="utf-8", buffering=1, closefd=True)
        os.dup2(2, 1)  # route any accidental C/C++ fd-1 writes to stderr

    sess = session or ZoeMcpSession()

    def _emit(obj: dict[str, Any]) -> None:
        stream_encoding = getattr(real_stdout, "encoding", None) or "utf-8"
        try:
            try:
                encoded = json.dumps(obj, ensure_ascii=False, allow_nan=False)
                encoded.encode("utf-8")
                if stream_encoding.lower().replace("_", "-") != "utf-8":
                    encoded.encode(stream_encoding)
            except UnicodeEncodeError:
                encoded = json.dumps(obj, ensure_ascii=True, allow_nan=False)
                encoded.encode("utf-8")
        except Exception as exc:  # noqa: BLE001
            raw_id = obj.get("id") if isinstance(obj, dict) else None
            safe_id = raw_id if _is_valid_request_id(raw_id) else None
            encoded = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": safe_id,
                    "error": {
                        "code": -32603,
                        "message": f"Internal error: response serialization failed ({exc})",
                    },
                },
                ensure_ascii=True,
                allow_nan=False,
            )
        real_stdout.write(encoded + "\n")
        real_stdout.flush()

    try:
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                try:
                    _emit(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        }
                    )
                except BrokenPipeError:
                    break
                continue

            try:
                if not isinstance(req, dict):
                    _emit(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request"},
                        }
                    )
                    continue

                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        resp = handle_request(req, sess)
                except Exception as exc:  # noqa: BLE001
                    raw_id = req.get("id")
                    if raw_id is not None:
                        safe_id = raw_id if _is_valid_request_id(raw_id) else None
                        resp = {
                            "jsonrpc": "2.0",
                            "id": safe_id,
                            "error": {"code": -32603, "message": f"Internal error: {exc}"},
                        }
                    else:
                        resp = None

                if resp is not None:
                    _emit(resp)
            except BrokenPipeError:
                break
    finally:
        if saved_stdout_fd is not None:
            try:
                real_stdout.flush()
            except Exception:  # noqa: BLE001
                pass
            try:
                os.dup2(saved_stdout_fd, 1)
            finally:
                try:
                    real_stdout.close()
                except Exception:  # noqa: BLE001
                    pass

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="zoe-voice mcp",
        description="Run the zoe-voice pure-stdlib stdio JSON-RPC 2.0 MCP server.",
    )
    parser.add_argument(
        "--voice",
        default="zoe-native",
        help="Default session voice preset (default: zoe-native).",
    )
    ns = parser.parse_args(argv)
    print(f"[{SERVER_NAME}] starting stdio MCP server (default_voice={ns.voice})", file=sys.stderr)
    sys.stderr.flush()
    return serve_stdio(ZoeMcpSession(default_voice=ns.voice))


if __name__ == "__main__":
    raise SystemExit(main())
