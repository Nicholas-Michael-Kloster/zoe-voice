"""Local interactive Web Studio server for zoe-voice (pure Python stdlib HTTP/SSE).

Provides:
- Loopback-only ``ThreadingHTTPServer`` (``127.0.0.1``, ``localhost``, ``::1``)
- Thread-safe ``StudioEngine`` with isolated ``state_dir`` storage (never writes to REPO_ROOT)
- Zero-CDN Glass-Box Atelier SPA served from ``zoe_voice/static/``
- REST + SSE endpoints for mood CC 20-24, rudeness appraisal, ZoeScore synthesis,
  channel-10 vocal pads, singing + 3D binaural, anatomy X-ray telemetry,
  Chladni/GEM cymatics + STFT formant waterfall, and Standard MIDI / Atari ST export/import
- Strict consent verification and honest-identity metadata on every payload
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlparse
import wave

import numpy as np

from . import _phonetics, anatomy, atari_midi, backends, consent, cymatics, midi_io, native, paths, score, singing, synth, tracker, voices
from .dsp import SR, concat, limit, silence
from .mood import DEFAULT_BASELINE, DEFAULT_INTERESTS, Mood
from .prosody import decorate, params
from .score import CC, CONTROLS, VOCAL_NOTES, VOCALS, Rest, Say, Sing, Vocal
from .vocalizer import VocalBank

ALLOWED_BIND_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES: int = 2 * 1024 * 1024  # 2 MiB for base64 MIDI imports
MAX_DRAIN_BYTES: int = 8 * 1024 * 1024  # Bounded drain cap for oversized POST bodies

HONEST_IDENTITY: dict[str, bool] = {
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "impersonates_person": False,
}
HONEST_NOTICE: str = (
    "Synthesized digital instrument — not sentient, not Dr. Amanda Askell, "
    "and does not impersonate any person."
)

_ARTIFACT_AUDIO_RE = re.compile(r"^/api/audio/([a-f0-9]+)\.wav$")
_ARTIFACT_MIDI_RE = re.compile(r"^/api/midi/([a-f0-9]+)\.mid$")


def _assert_loopback_host(host: str) -> str:
    h = str(host).strip()
    if h.lower() not in ALLOWED_BIND_HOSTS:
        raise ValueError(
            f"Studio server refuses non-loopback host {host!r}; allowed: {sorted(ALLOWED_BIND_HOSTS)}"
        )
    return h


def _sanitize_json_value(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return str(obj)


def _json_dumps_bytes(payload: Any) -> bytes:
    clean = _sanitize_json_value(payload)
    return json.dumps(clean, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _reject_nonfinite_json_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {val}")


def _parse_finite_json_float(val: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite JSON float is not allowed: {val}")
    return f


def _require_nonneg_int(name: str, val: Any) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a non-negative integer, got bool")
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
        iv = int(val)
    elif isinstance(val, int):
        iv = int(val)
    else:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def _require_bool_flag(name: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {val!r}")
    return val


def _encode_wav_bytes(audio: np.ndarray, sr: int = SR) -> bytes:
    arr = np.asarray(audio, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        channels = 1
        pcm_f = arr
    elif arr.ndim == 2:
        channels = int(arr.shape[1])
        pcm_f = arr
    else:
        raise ValueError(f"Unsupported audio array shape: {arr.shape}")

    if pcm_f.size == 0:
        pcm_f = np.zeros((1, channels) if channels > 1 else (1,), dtype=np.float64)

    peak = float(np.max(np.abs(pcm_f)))
    if peak > 0.99:
        pcm_f = pcm_f * (0.98 / peak)
    pcm_i16 = np.clip(np.round(pcm_f * 32767.0), -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm_i16.tobytes())
    return buf.getvalue()


def _midi_notes_to_timeline(
    midi_notes: list[dict[str, Any]],
    bpm: float = 104.0,
    state: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    eff_bpm = max(20.0, float(bpm))
    st = dict(state or DEFAULT_BASELINE)
    tl: list[dict[str, Any]] = []
    for ev in midi_notes:
        t0 = max(0.0, float(ev.get("start_sec", 0.0)))
        dur = max(0.05, float(ev.get("duration_sec", 0.25)))
        note = int(max(0, min(127, int(ev.get("midi_note", 64)))))
        lyric = str(ev.get("lyric", "la")).strip() or "la"
        beats = max(0.05, dur * eff_bpm / 60.0)
        tl.append({
            "kind": "say",
            "t0": t0,
            "t1": t0 + dur,
            "text": lyric,
            "note": note,
            "pitch": float(note - 60),
            "sing": True,
            "beats": beats,
            "bpm": eff_bpm,
            "state": dict(st),
        })
    return tl


def _pick_cymatics_phoneme(text: str) -> str:
    try:
        parsed = _phonetics.text_to_phonemes(text or "zoe")
        phs = parsed.get("phonemes_only") or []
        for p in phs:
            spec = _phonetics.PHONEME_INVENTORY.get(p)
            if spec is not None and spec.kind == "vowel":
                return p
        for p in phs:
            if p in _phonetics.PHONEME_INVENTORY:
                return p
    except Exception:
        pass
    return "IY"


def _event_to_dict(ev: Any) -> dict[str, Any]:
    if isinstance(ev, Say):
        d: dict[str, Any] = {"kind": "say", "text": ev.text}
        if hasattr(ev, "pitch_st"):
            d["pitch_st"] = float(getattr(ev, "pitch_st"))
        return d
    if isinstance(ev, Sing):
        return {"kind": "sing", "text": ev.text, "note": int(ev.note), "beats": float(ev.beats), "bpm": float(ev.bpm)}
    if isinstance(ev, CC):
        return {"kind": "cc", "name": ev.name, "value": int(ev.value)}
    if isinstance(ev, Vocal):
        return {"kind": "vocal", "name": ev.name, "intensity": int(ev.intensity)}
    if isinstance(ev, Rest):
        return {"kind": "rest", "ms": int(ev.ms), "reason": ev.reason}
    return {"kind": "unknown", "repr": repr(ev)}


class StudioEngine:
    """Thread-safe stateful engine backing the zoe-voice Web Studio."""

    def __init__(self, state_dir: str | Path | None = None, max_artifacts: int = 64) -> None:
        self.lock = threading.RLock()
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if state_dir is not None:
            self.state_dir: Path | None = Path(state_dir)
            self.state_dir.mkdir(parents=True, exist_ok=True)
            self._work_dir: Path = self.state_dir
        else:
            self.state_dir = None
            self._temp_dir = tempfile.TemporaryDirectory(prefix="zoe_voice_studio_")
            self._work_dir = Path(self._temp_dir.name)

        self._mood_path: Path = self._work_dir / "studio_mood.json"
        self.mood = Mood(DEFAULT_BASELINE, interests=DEFAULT_INTERESTS)
        self._load_persisted_mood()

        self.current_voice: str = "zoe-native"
        self.turn: int = 0
        self._max_artifacts = max(8, int(max_artifacts))
        self._artifacts: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
        self._artifact_seq: int = 0
        self._sse_clients: set[queue.Queue[str]] = set()
        self._backend_cache: dict[tuple[str, str], Any] = {}

    def close(self) -> None:
        with self.lock:
            self._sse_clients.clear()
            self._backend_cache.clear()
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None

    def _voices_root(self) -> Path:
        if self.state_dir is not None:
            return self.state_dir / "voices"
        return paths.VOICES_DIR

    def _samples_root(self) -> Path:
        if self.state_dir is not None:
            return self.state_dir / "samples"
        return paths.SAMPLES_DIR

    def _load_persisted_mood(self) -> None:
        if self._mood_path.is_file():
            try:
                data = json.loads(self._mood_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.mood.load_dict(data)
            except Exception:
                pass

    def _persist_mood(self) -> None:
        try:
            self._mood_path.parent.mkdir(parents=True, exist_ok=True)
            self._mood_path.write_text(
                json.dumps(self.mood.to_dict(), indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _store_artifact(self, kind: str, ext: str, payload: bytes) -> str:
        with self.lock:
            self._artifact_seq += 1
            aid = f"{self._artifact_seq:08x}"
            self._artifacts[aid] = (kind, bytes(payload))
            while len(self._artifacts) > self._max_artifacts:
                self._artifacts.popitem(last=False)
            return f"/api/{kind}/{aid}.{ext}"

    def get_artifact(self, kind: str, aid: str) -> bytes | None:
        with self.lock:
            item = self._artifacts.get(aid)
            if item is None or item[0] != kind:
                return None
            return item[1]

    def subscribe_sse(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=32)
        with self.lock:
            self._sse_clients.add(q)
        return q

    def unsubscribe_sse(self, q: queue.Queue[str]) -> None:
        with self.lock:
            self._sse_clients.discard(q)

    def _state_snapshot_dict(self) -> dict[str, Any]:
        policy, reason = self.mood.policy()
        state = {k: round(float(self.mood.state[k]), 2) for k in CONTROLS}
        return {
            "state": state,
            "mood": dict(state),
            "strikes": int(self.mood.strikes),
            "policy": policy,
            "reason": reason,
            "voice": self.current_voice,
            "honest_identity": dict(HONEST_IDENTITY),
            "honest_notice": HONEST_NOTICE,
            "timestamp": round(time.time(), 3),
        }

    def snapshot_sse_frame(self, event_name: str = "state") -> str:
        with self.lock:
            payload = _json_dumps_bytes(self._state_snapshot_dict()).decode("utf-8")
        return f"event: {event_name}\ndata: {payload}\n\n"

    def _broadcast_state(self, extra: dict[str, Any] | None = None) -> None:
        snap = self._state_snapshot_dict()
        if extra:
            snap.update(extra)
        payload = _json_dumps_bytes(snap).decode("utf-8")
        frame = f"event: state\ndata: {payload}\n\n"
        dead: list[queue.Queue[str]] = []
        for q in list(self._sse_clients):
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put_nowait(frame)
            except Exception:
                dead.append(q)
        for q in dead:
            self._sse_clients.discard(q)

    def _export_timeline_bytes(
        self,
        timeline: list[dict[str, Any]],
        fmt: int = 1,
        tpb: int = 480,
        tempo_us: int = 500_000,
    ) -> bytes:
        tmp_mid = self._work_dir / f"_studio_tmp_{threading.get_ident()}.mid"
        try:
            midi_io.export(timeline, tmp_mid, fmt=fmt, tpb=tpb, tempo_us=tempo_us)
            return tmp_mid.read_bytes()
        finally:
            try:
                tmp_mid.unlink(missing_ok=True)
            except Exception:
                pass

    def _load_voice_spec(self, voice_name: str, genes: dict[str, Any] | None = None) -> dict[str, Any]:
        if not isinstance(voice_name, str):
            raise ValueError("'voice' must be a string")
        name = voice_name.strip()
        if not name:
            raise KeyError("voice name must not be empty")
        if "/" in name or "\\" in name or ".." in name or "\x00" in name or Path(name).name != name:
            raise ValueError(f"Invalid voice name: {name!r}")

        vroot = self._voices_root()
        sroot = self._samples_root()
        spec: dict[str, Any] | None = None
        custom_json = vroot / f"{name}.json"
        if self.state_dir is not None and custom_json.is_file():
            if custom_json.resolve().parent != vroot.resolve():
                raise ValueError(f"Invalid voice name: {name!r}")
            spec = json.loads(custom_json.read_text(encoding="utf-8"))
            if not isinstance(spec, dict):
                raise ValueError(f"voice spec {custom_json.name} must be a JSON object")
            spec["name"] = name
        else:
            spec = voices.load(name)
            if self.state_dir is not None and name in voices.BUILTIN:
                raw_dir = spec.get("dir", name)
                override_dir = paths.resolve_contained_subdir(vroot, raw_dir, "voice directory")
                override = override_dir / "voice.json"
                user_override = override.resolve(strict=False)
                if vroot.resolve() not in user_override.parents:
                    raise ValueError(f"Invalid voice directory: {raw_dir!r}")
                if user_override.is_file():
                    override_spec = json.loads(user_override.read_text(encoding="utf-8"))
                    if not isinstance(override_spec, dict):
                        raise ValueError(f"voice override {user_override.name} must be a JSON object")
                    spec.update(override_spec)
                    spec["name"] = name

        if spec.get("backend") == "reference" or "dir" in spec:
            paths.resolve_contained_subdir(vroot, spec.get("dir", name), "reference voice directory")
        if "samples" in spec:
            paths.resolve_contained_subdir(sroot, spec["samples"], "samples directory")

        if genes is not None:
            if not isinstance(genes, dict):
                raise ValueError("genes must be an object")
            backend_name = spec.get("backend")
            cur_g = dict(spec.get("genome") or {})
            if backend_name == "native":
                for k, v in genes.items():
                    if k in native.ALL_GENES:
                        if isinstance(v, bool):
                            raise ValueError(f"gene {k!r} must be numeric")
                        fv = float(v)
                        if not math.isfinite(fv):
                            raise ValueError(f"gene {k!r} must be finite")
                        lo, hi, _, _ = native.ALL_GENES[k]
                        cur_g[k] = float(max(lo, min(hi, fv)))
                    elif k in native.FLAGS:
                        cur_g[k] = _require_bool_flag(f"genes.{k}", v)
                spec["genome"] = cur_g
            elif backend_name == "anatomy":
                for k, v in genes.items():
                    if k in anatomy.ALL_BODY_GENES:
                        if isinstance(v, bool):
                            raise ValueError(f"gene {k!r} must be numeric")
                        fv = float(v)
                        if not math.isfinite(fv):
                            raise ValueError(f"gene {k!r} must be finite")
                        lo, hi, _, _ = anatomy.ALL_BODY_GENES[k]
                        cur_g[k] = float(max(lo, min(hi, fv)))
                    elif k in anatomy.BODY_FLAGS:
                        cur_g[k] = _require_bool_flag(f"genes.{k}", v)
                spec["genome"] = cur_g
        return spec

    def _get_backend(self, spec: dict[str, Any]):
        b = spec["backend"]
        if b == "reference":
            voice_dir = paths.resolve_contained_subdir(
                self._voices_root(), spec.get("dir", spec["name"]), "reference voice directory"
            )
            return backends.ReferenceBackend(spec, voice_dir)
        cache_key = (
            str(spec["name"]),
            json.dumps(spec.get("genome") or spec.get("blend") or spec.get("preset") or {}, sort_keys=True),
        )
        cached = self._backend_cache.get(cache_key)
        if cached is not None:
            return cached
        backend = voices.make_backend(spec)
        if len(self._backend_cache) >= 16:
            self._backend_cache.clear()
        self._backend_cache[cache_key] = backend
        return backend

    def _render_events(
        self,
        spec: dict[str, Any],
        events: list[Any],
        seed: int = 0,
    ) -> tuple[np.ndarray, list[dict[str, Any]], Any]:
        backend = self._get_backend(spec)
        raw_samples = spec["samples"] if "samples" in spec else spec["name"].replace(":", "_")
        sample_dir = paths.resolve_contained_subdir(self._samples_root(), raw_samples, "samples directory")
        bank = VocalBank(sample_dir)

        st = {k: float(self.mood.state[k]) for k in CONTROLS}
        rng = np.random.default_rng(seed)
        chunks: list[np.ndarray] = []
        tl: list[dict[str, Any]] = []
        t = 0.0
        for k in CONTROLS:
            tl.append(dict(t0=0.0, t1=0.0, kind="cc", name=k, value=int(round(st[k])), state=dict(st), init=True))

        def push(x: np.ndarray, **info: Any) -> None:
            nonlocal t
            d = len(x) / SR
            tl.append(dict(t0=t, t1=t + d, state=dict(st), **info))
            chunks.append(x)
            t += d

        if hasattr(backend, "reset_body"):
            backend.reset_body()
        if hasattr(backend, "last_telemetry"):
            backend.last_telemetry = None

        from .dsp import eq, fade, gain, normalize

        for ev in events:
            if isinstance(ev, CC):
                st[ev.name] = float(ev.value)
                tl.append(dict(t0=t, t1=t, kind="cc", name=ev.name, value=ev.value, state=dict(st)))
            elif isinstance(ev, Say):
                p = params(st, spec)
                for s in score.split_sentences(ev.text):
                    pst = p["pitch_st"] + float(np.clip(rng.normal(0, p["pitch_var"] * 0.5), -2.5, 2.5))
                    if s.rstrip().endswith("?"):
                        pst += 0.5
                    if getattr(backend, "expressive", False):
                        x = backend.synth(s, p["speed"], pst, expr=p)
                    else:
                        x = backend.synth(s, p["speed"], pst)
                    x = eq(normalize(x, 0.7), SR, p["low_db"], p["presence_db"], p["high_db"])
                    push(fade(gain(x, p["gain_db"])), kind="say", text=s, pitch=pst, speed=p["speed"])
                    push(silence(p["pause_s"] * 1000), kind="gap")
            elif isinstance(ev, Vocal):
                p = params(st, spec)
                f0 = spec.get("base_f0", 200) * 2 ** (p["pitch_st"] / 12)
                if not bank.samples.get(ev.name) and hasattr(backend, "synth_vocal"):
                    vx = backend.synth_vocal(ev.name, ev.intensity, f0, seed=int(rng.integers(1 << 30)))
                else:
                    vx = bank.get(ev.name, ev.intensity, f0, rng, spec.get("vocal_fscale", 1.0))
                push(vx, kind="vocal", name=ev.name, intensity=ev.intensity)
                push(silence(70), kind="gap")
            elif isinstance(ev, Rest):
                push(silence(ev.ms), kind="rest", ms=ev.ms, reason=ev.reason)
            elif isinstance(ev, Sing):
                p = params(st, spec)
                x = singing.synthesize_sing_event(
                    ev,
                    backend,
                    spec=spec,
                    expr=p,
                    seed=int(rng.integers(1 << 30)),
                    sr=SR,
                )
                x = eq(normalize(x, 0.7), SR, p["low_db"], p["presence_db"], p["high_db"])
                push(
                    fade(gain(x, p["gain_db"])),
                    kind="say",
                    text=ev.text,
                    pitch=float(ev.note - 60),
                    sing=True,
                    note=int(ev.note),
                    beats=float(ev.beats),
                    bpm=float(ev.bpm),
                )

        audio = limit(concat(chunks))
        tel = getattr(backend, "last_telemetry", None)
        if tel is not None:
            tel.genome = getattr(backend, "genome", None)
        return audio, tl, tel

    def _compute_cymatics_bundle(
        self,
        text: str,
        mono_audio: np.ndarray,
        sr: int = SR,
        f0_hz: float = 232.0,
        grid_size: int = 32,
        phoneme_override: str | None = None,
    ) -> dict[str, Any]:
        ph = phoneme_override if phoneme_override in _phonetics.PHONEME_INVENTORY else _pick_cymatics_phoneme(text)
        cy = cymatics.render_phoneme_cymatics(ph, f0_hz=float(f0_hz), grid_size=int(grid_size))
        gem = cymatics.encode_gem_3bitplane_raster(cy["plate"], formant_strength=0.65)
        mono = np.asarray(mono_audio, dtype=np.float32)
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        wf = cymatics.compute_formant_waterfall(mono, sr=int(sr), max_frames=48)
        return {
            "phoneme": cy["phoneme"],
            "ipa": cy["ipa"],
            "f0_hz": cy["f0_hz"],
            "modes": list(cy["modes"]),
            "grid_size": cy["grid_size"],
            "plate": np.round(cy["plate"], 4).tolist(),
            "kloster_a_tau": cy["kloster_a_tau"],
            "kloster_fill_fraction": cy["kloster_fill_fraction"],
            "kloster_h2": cy["kloster_h2"],
            "gem_raster": {
                "width": gem["width"],
                "height": gem["height"],
                "bitplanes": gem["bitplanes"],
                "words_per_row": gem["words_per_row"],
                "planes": gem["planes"],
                "raster_sha256": gem["raster_sha256"],
            },
            "waterfall": {
                "times": np.round(wf["times"], 4).tolist(),
                "freqs": np.round(wf["freqs"], 1).tolist(),
                "db_matrix": np.round(wf["db_matrix"], 2).tolist(),
            },
        }

    def get_consent_status(self) -> dict[str, Any]:
        vroot = self._voices_root()
        ref_status: dict[str, dict[str, Any]] = {}
        for ref_name in ("actor", "self"):
            rec_path = vroot / ref_name / "consent.json"
            if not rec_path.is_file():
                ref_status[ref_name] = {"consented": False, "reason": "no consent.json on file"}
                continue
            try:
                rec = consent.verify(rec_path, "tts_clone")
                ref_status[ref_name] = {
                    "consented": True,
                    "speaker": rec.get("speaker"),
                    "relationship": rec.get("relationship"),
                    "scope": rec.get("scope", []),
                }
            except consent.ConsentError as exc:
                ref_status[ref_name] = {"consented": False, "reason": str(exc)}
        protected_dirs = list(paths.PROTECTED_DIRS)
        amanda_in_protected = any("Amanda_Askell_Audio" in str(p) for p in protected_dirs)
        amanda_dir_present = any("Amanda_Askell_Audio" in str(p) and p.is_dir() for p in protected_dirs)
        amanda_blocked = amanda_in_protected and (
            not amanda_dir_present or bool(consent._protected_hashes())
        )
        return {
            "amanda_askell_audio_blocked": amanda_blocked,
            "protected_dirs": [str(p) for p in protected_dirs],
            "reference_voices": ref_status,
        }

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            vroot = self._voices_root()
            voices_list: list[dict[str, Any]] = []
            seen: set[str] = set()
            for name, spec in voices.BUILTIN.items():
                entry: dict[str, Any] = {
                    "name": name,
                    "backend": spec.get("backend", "unknown"),
                    "about": spec.get("about", ""),
                }
                if isinstance(spec.get("genome"), dict):
                    entry["genome"] = dict(spec["genome"])
                voices_list.append(entry)
                seen.add(name)

            if vroot.is_dir():
                for p in sorted(vroot.glob("*.json")):
                    if p.stem not in seen:
                        try:
                            sp = json.loads(p.read_text(encoding="utf-8"))
                            if not isinstance(sp, dict):
                                continue
                            entry = {
                                "name": p.stem,
                                "backend": sp.get("backend", "unknown"),
                                "about": sp.get("about", "Saved custom voice"),
                            }
                            if isinstance(sp.get("genome"), dict):
                                entry["genome"] = dict(sp["genome"])
                            voices_list.append(entry)
                            seen.add(p.stem)
                        except Exception:
                            pass

            for sp in sorted(native.ANIMALS):
                vn = f"animal:{sp}"
                voices_list.append({
                    "name": vn,
                    "backend": "native",
                    "about": native.ANIMALS[sp][1],
                    "genome": dict(native.animal(sp)),
                })
            for sp in sorted(anatomy.BODY_ANIMALS):
                vn = f"body-animal:{sp}"
                voices_list.append({
                    "name": vn,
                    "backend": "anatomy",
                    "about": anatomy.BODY_ANIMALS[sp][1],
                    "genome": dict(anatomy.animal(sp)),
                })
            for sp in synth.SYNTH_PRESETS:
                vn = f"synth:{sp}"
                if sp not in seen:
                    voices_list.append({"name": vn, "backend": "synth", "about": f"Creative synth preset: {sp}"})

            songs_list = [
                {"id": k, "title": v["title"], "bpm": float(v["bpm"])}
                for k, v in singing.BUILT_IN_SONGS.items()
            ]
            genes_meta = {
                "native": {
                    k: {"min": lo, "max": hi, "default": d, "about": about}
                    for k, (lo, hi, d, about) in native.ALL_GENES.items()
                },
                "body": {
                    k: {"min": lo, "max": hi, "default": d, "about": about}
                    for k, (lo, hi, d, about) in anatomy.ALL_BODY_GENES.items()
                },
            }
            cstatus = self.get_consent_status()
            snap = self._state_snapshot_dict()
            return {
                **snap,
                "voices": voices_list,
                "animals": sorted(native.ANIMALS.keys()),
                "body_animals": sorted(anatomy.BODY_ANIMALS.keys()),
                "synths": list(synth.SYNTH_PRESETS),
                "songs": songs_list,
                "vocals": list(VOCALS),
                "vocal_notes": dict(VOCAL_NOTES),
                "genes": genes_meta,
                "consent": cstatus,
                "consent_status": cstatus,
                "midi_ports": atari_midi.list_midi_ports(),
            }

    def update_mood(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")
        with self.lock:
            if "reset" in body and body["reset"] is not None:
                if _require_bool_flag("reset", body["reset"]):
                    self.mood = Mood(DEFAULT_BASELINE, interests=DEFAULT_INTERESTS)
            for k, v in body.items():
                if k in ("reset", "appraise", "user_text"):
                    continue
                ck = score.canonical(k)
                if ck in CONTROLS:
                    if isinstance(v, bool):
                        raise ValueError(f"Mood value for {k!r} must be numeric")
                    val = float(v)
                    if not math.isfinite(val):
                        raise ValueError(f"Mood value for {k!r} must be finite")
                    self.mood.set(ck, val)

            appraisal_info = None
            if "appraise" in body and body["appraise"] is not None:
                if not isinstance(body["appraise"], str):
                    raise ValueError("'appraise' must be a string")
            if "user_text" in body and body["user_text"] is not None:
                if not isinstance(body["user_text"], str):
                    raise ValueError("'user_text' must be a string")
            appraise_txt = body["appraise"] if body.get("appraise") is not None else body.get("user_text")
            if appraise_txt is not None:
                ap = self.mood.hear(appraise_txt)
                appraisal_info = {
                    "rude": ap.rude,
                    "apology": ap.apology,
                    "notes": list(ap.notes),
                    "deltas": dict(ap.deltas),
                }

            self._persist_mood()
            self._broadcast_state()
            out = self._state_snapshot_dict()
            if appraisal_info is not None:
                out["appraisal"] = appraisal_info
            return out

    def perform(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")
        raw_voice = body.get("voice")
        if raw_voice is not None and not isinstance(raw_voice, str):
            raise ValueError("'voice' must be a string")
        voice = (raw_voice.strip() if isinstance(raw_voice, str) else "") or self.current_voice or "zoe-native"
        raw_text = body.get("text", body.get("score", body.get("markup", "")))
        if not isinstance(raw_text, str):
            raise ValueError("'text' must be a string")
        if not raw_text.strip():
            raise ValueError("'text' must not be empty")

        spatial_3d = _require_bool_flag("spatial_3d", body["spatial_3d"]) if "spatial_3d" in body else False
        respond = _require_bool_flag("respond", body["respond"]) if "respond" in body else False
        genes = body.get("genes")
        seed = _require_nonneg_int("seed", body["seed"]) if "seed" in body else self.turn

        with self.lock:
            spec = self._load_voice_spec(voice, genes=genes)
            policy, reason = self.mood.policy()
            rng = np.random.default_rng(seed)

            if respond:
                if policy == "silent":
                    events: list[Any] = [Rest(1500, reason)]
                else:
                    reply_txt = self.mood.boundary_line() if policy == "boundary" else raw_text
                    events = score.parse(reply_txt)
                    if policy == "terse":
                        first = next((e for e in events if isinstance(e, Say)), None)
                        events = [Say(score.split_sentences(first.text)[0])] if first else []
                    else:
                        events = decorate(events, self.mood.state, rng)
            else:
                events = score.parse(raw_text)

            audio, tl, tel = self._render_events(spec, events, seed=seed)
            self.current_voice = spec["name"]

            for ev in events:
                if isinstance(ev, CC):
                    self.mood.set(ev.name, ev.value)
            if any(isinstance(e, Vocal) and e.name in ("laugh", "chuckle") for e in events):
                self.mood.bump("amusement", -20)
            self.turn += 1

            if not respond:
                policy, reason = self.mood.policy()

            wav_arr = singing.spatialize_binaural_3d(audio, sr=SR, spatial_3d=True) if spatial_3d else audio
            wav_bytes = _encode_wav_bytes(wav_arr, SR)
            audio_url = self._store_artifact("audio", "wav", wav_bytes)
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

            mid_bytes = self._export_timeline_bytes(tl, fmt=1, tpb=480)
            midi_url = self._store_artifact("midi", "mid", mid_bytes)

            body_xray = anatomy.telemetry_to_dict(tel, max_frames=90) if tel is not None else {}
            cym = self._compute_cymatics_bundle(
                raw_text,
                audio,
                sr=SR,
                f0_hz=float(spec.get("base_f0", 232.0)),
                grid_size=32,
            )
            tracker_text = tracker.render(tl, title=f"voice={spec['name']}", policy=policy, reason=reason)
            duration_s = round(float(len(audio)) / float(SR), 4)

            self._persist_mood()
            self._broadcast_state({"last_action": "perform", "voice": spec["name"]})
            snap = self._state_snapshot_dict()
            snap["policy"] = policy
            snap["reason"] = reason
            return {
                **snap,
                "voice": spec["name"],
                "backend": spec["backend"],
                "spatial_3d": spatial_3d,
                "respond": respond,
                "duration_s": duration_s,
                "sr": SR,
                "audio_url": audio_url,
                "wav_url": audio_url,
                "audio_b64": audio_b64,
                "midi_url": midi_url,
                "timeline": [_sanitize_json_value(e) for e in tl],
                "tracker": tracker_text,
                "body_xray": body_xray,
                "cymatics": cym,
                "waterfall": cym["waterfall"],
            }

    def trigger_vocal(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")
        raw_vocal = body.get("vocal")
        if raw_vocal is None:
            vocal_raw = ""
        elif not isinstance(raw_vocal, str):
            raise ValueError("'vocal' must be a string")
        else:
            vocal_raw = raw_vocal.strip().lower()
        vocal_name = score.canonical(vocal_raw)
        if vocal_name not in VOCALS:
            raise ValueError(f"Unknown vocal '{vocal_raw}'; expected one of {VOCALS}")
        vel_raw = body.get("velocity", 90)
        vel_i = _require_nonneg_int("velocity", vel_raw)
        velocity = int(max(1, min(127, vel_i)))
        raw_voice = body.get("voice")
        if raw_voice is not None and not isinstance(raw_voice, str):
            raise ValueError("'voice' must be a string")
        voice = (raw_voice.strip() if isinstance(raw_voice, str) else "") or self.current_voice or "zoe-native"
        seed = _require_nonneg_int("seed", body["seed"]) if "seed" in body else self.turn

        with self.lock:
            spec = self._load_voice_spec(voice)
            audio, tl, tel = self._render_events(spec, [Vocal(vocal_name, velocity)], seed=seed)
            if vocal_name in ("laugh", "chuckle"):
                self.mood.bump("amusement", -10)
            self.turn += 1

            wav_bytes = _encode_wav_bytes(audio, SR)
            audio_url = self._store_artifact("audio", "wav", wav_bytes)
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

            mid_bytes = self._export_timeline_bytes(tl, fmt=1, tpb=480)
            midi_url = self._store_artifact("midi", "mid", mid_bytes)
            midi_summary = {
                "channel": 10,
                "note": VOCAL_NOTES[vocal_name],
                "vocal": vocal_name,
                "velocity": velocity,
            }

            cym = self._compute_cymatics_bundle(
                vocal_name,
                audio,
                sr=SR,
                f0_hz=float(spec.get("base_f0", 224.0)),
                grid_size=32,
                phoneme_override="AA" if vocal_name in ("laugh", "gasp", "sigh") else "IY",
            )
            body_xray = anatomy.telemetry_to_dict(tel, max_frames=90) if tel is not None else {}

            self._persist_mood()
            self._broadcast_state({"last_action": "vocal", "vocal": vocal_name})
            snap = self._state_snapshot_dict()
            return {
                **snap,
                "vocal": vocal_name,
                "velocity": velocity,
                "voice": spec["name"],
                "duration_s": round(float(len(audio)) / float(SR), 4),
                "sr": SR,
                "audio_url": audio_url,
                "wav_url": audio_url,
                "audio_b64": audio_b64,
                "midi_url": midi_url,
                "midi_summary": midi_summary,
                "body_xray": body_xray,
                "cymatics": cym,
                "waterfall": cym["waterfall"],
            }

    def sing(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")
        raw_song = body.get("song")
        raw_lyrics = body.get("lyrics")
        if raw_song is not None and not isinstance(raw_song, str):
            raise ValueError("'song' must be a string")
        if raw_lyrics is not None and not isinstance(raw_lyrics, str):
            raise ValueError("'lyrics' must be a string")
        song_or_lyrics = (raw_song or raw_lyrics or "zoe").strip()
        if not song_or_lyrics:
            raise ValueError("'song' or 'lyrics' must not be empty")

        raw_voice_in = body.get("voice")
        if raw_voice_in is not None and not isinstance(raw_voice_in, str):
            raise ValueError("'voice' must be a string")
        raw_voice = (raw_voice_in or "").strip()
        raw_backend_in = body.get("backend")
        if raw_backend_in is not None and not isinstance(raw_backend_in, str):
            raise ValueError("'backend' must be a string")
        raw_backend_arg = (raw_backend_in or "").strip().lower()
        raw_backend = raw_backend_arg or raw_voice.lower() or "native"

        spatial_3d = _require_bool_flag("spatial_3d", body["spatial_3d"]) if "spatial_3d" in body else True
        if "harmony" in body:
            harmony = _require_bool_flag("harmony", body["harmony"])
        elif "choral" in body:
            harmony = _require_bool_flag("choral", body["choral"])
        else:
            harmony = False
        bpm_val = body.get("bpm")
        bpm: float | None = None
        if bpm_val is not None:
            if isinstance(bpm_val, bool) or not isinstance(bpm_val, (int, float)):
                raise ValueError("bpm must be a finite number between 20.0 and 1000.0")
            bpm = float(bpm_val)
            if not math.isfinite(bpm) or bpm < 20.0 or bpm > 1000.0:
                raise ValueError("bpm must be between 20.0 and 1000.0")
        seed = _require_nonneg_int("seed", body["seed"]) if "seed" in body else self.turn
        genes = body.get("genes")
        if genes is not None and not isinstance(genes, dict):
            raise ValueError("genes must be an object")

        with self.lock:
            genome = None
            if raw_voice:
                low_v = raw_voice.lower()
                if low_v in ("native", "zoe-native"):
                    eff_backend = "native"
                    if genes:
                        spec = self._load_voice_spec("zoe-native", genes=genes)
                        genome = spec.get("genome")
                elif low_v in ("anatomy", "body", "zoe-body"):
                    eff_backend = "anatomy"
                    if genes:
                        spec = self._load_voice_spec("zoe-body", genes=genes)
                        genome = spec.get("genome")
                else:
                    spec = self._load_voice_spec(raw_voice, genes=genes)
                    eff_backend = spec.get("backend", "")
                    genome = spec.get("genome")
                    if eff_backend not in ("native", "anatomy"):
                        raise ValueError(
                            f"unsupported singing voice {raw_voice!r} (backend {eff_backend!r}; use 'native' or 'anatomy')"
                        )
            elif raw_backend in ("zoe-body", "anatomy", "body"):
                eff_backend = "anatomy"
                if genes:
                    spec = self._load_voice_spec("zoe-body", genes=genes)
                    genome = spec.get("genome")
            elif raw_backend in ("zoe-native", "native"):
                eff_backend = "native"
                if genes:
                    spec = self._load_voice_spec("zoe-native", genes=genes)
                    genome = spec.get("genome")
            elif raw_backend.startswith(("body-animal:", "animal:")):
                spec = self._load_voice_spec(raw_backend, genes=genes)
                eff_backend = spec["backend"]
                genome = spec.get("genome")
            else:
                eff_backend = raw_backend

            res = singing.sing_song(
                song_or_lyrics=song_or_lyrics,
                backend=eff_backend,
                genome=genome,
                bpm=bpm,
                spatial_3d=spatial_3d,
                harmony=harmony,
                seed=seed,
                sr=SR,
            )
            self.turn += 1

            wav_arr = res["stereo"] if spatial_3d else res["audio"]
            wav_bytes = _encode_wav_bytes(wav_arr, res["sr"])
            audio_url = self._store_artifact("audio", "wav", wav_bytes)
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

            sing_tl = _midi_notes_to_timeline(res["midi_notes"], bpm=float(res["bpm"]), state=self.mood.state)
            mid_bytes = self._export_timeline_bytes(sing_tl, fmt=1, tpb=480)
            midi_url = self._store_artifact("midi", "mid", mid_bytes)
            midi_b64 = base64.b64encode(mid_bytes).decode("ascii")

            first_preview = (res.get("cymatics_preview") or [{}])[0]
            ph_override = first_preview.get("phoneme")
            first_hz = float((res.get("midi_notes") or [{}])[0].get("hz", 232.0))
            cym = self._compute_cymatics_bundle(
                song_or_lyrics,
                res["audio"],
                sr=res["sr"],
                f0_hz=first_hz,
                grid_size=32,
                phoneme_override=ph_override,
            )
            cym["preview"] = res.get("cymatics_preview", [])

            body_xray: dict[str, Any] = {}
            if eff_backend == "anatomy":
                first_lyric = str((res.get("midi_notes") or [{}])[0].get("lyric") or song_or_lyrics)
                full_genome = anatomy.complete(genome)
                _, tel = anatomy.synthesize(first_lyric, g=full_genome, sr=SR, seed=seed, return_telemetry=True)
                if tel is not None:
                    tel.genome = full_genome
                body_xray = anatomy.telemetry_to_dict(tel, max_frames=90)

            self._broadcast_state({"last_action": "sing", "song": res["song_id"]})
            snap = self._state_snapshot_dict()
            return {
                **snap,
                "song_id": res["song_id"],
                "title": res["title"],
                "bpm": res["bpm"],
                "backend": res["backend"],
                "spatial_3d": spatial_3d,
                "harmony": harmony,
                "duration_s": round(float(len(res["audio"])) / float(res["sr"]), 4),
                "sr": res["sr"],
                "audio_url": audio_url,
                "wav_url": audio_url,
                "audio_b64": audio_b64,
                "midi_url": midi_url,
                "midi_b64": midi_b64,
                "midi_notes": res["midi_notes"],
                "events": res["events"],
                "cymatics_preview": res["cymatics_preview"],
                "cymatics": cym,
                "waterfall": cym["waterfall"],
                "body_xray": body_xray,
                "tracker": tracker.render(sing_tl, title=f"sing={res['song_id']} ({res['bpm']:.0f} bpm)"),
            }

    def export_midi(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")
        raw_score = body.get("score", body.get("text", body.get("markup", "")))
        if not isinstance(raw_score, str):
            raise ValueError("'score' must be a string")
        markup = raw_score.strip()
        if not markup:
            raise ValueError("'score' must not be empty")
        fmt_raw = body.get("fmt", 1)
        tpb_raw = body.get("tpb", 480)
        if isinstance(fmt_raw, bool) or isinstance(tpb_raw, bool):
            raise ValueError("fmt and tpb must be integers")
        if isinstance(fmt_raw, float) and not fmt_raw.is_integer():
            raise ValueError("fmt must be 0 or 1")
        if isinstance(tpb_raw, float) and not tpb_raw.is_integer():
            raise ValueError("tpb must be between 1 and 32767")
        fmt = int(fmt_raw)
        tpb = int(tpb_raw)
        if fmt not in (0, 1):
            raise ValueError("fmt must be 0 or 1")
        if not (1 <= tpb <= 32767):
            raise ValueError("tpb must be between 1 and 32767")
        raw_voice = body.get("voice")
        if raw_voice is not None and not isinstance(raw_voice, str):
            raise ValueError("'voice' must be a string")
        voice = (raw_voice.strip() if isinstance(raw_voice, str) else "") or self.current_voice or "zoe-native"
        atari_clean = _require_bool_flag("atari_clean", body["atari_clean"]) if "atari_clean" in body else False

        with self.lock:
            spec = self._load_voice_spec(voice)
            events = score.parse(markup)
            _, tl, _ = self._render_events(spec, events, seed=self.turn)
            raw_mid = self._work_dir / f"_studio_exp_raw_{threading.get_ident()}.mid"
            out_mid = self._work_dir / f"_studio_exp_out_{threading.get_ident()}.mid"
            try:
                midi_io.export(tl, raw_mid, fmt=fmt, tpb=tpb)
                if atari_clean:
                    atari_midi.convert_to_atari_type0(raw_mid, out_mid, tpb=tpb)
                else:
                    out_mid.write_bytes(raw_mid.read_bytes())
                mid_bytes = out_mid.read_bytes()
                inspect_info = atari_midi.inspect_midi(out_mid)
                acia_info = atari_midi.simulate_acia_timing(out_mid)
            finally:
                raw_mid.unlink(missing_ok=True)
                out_mid.unlink(missing_ok=True)

            midi_url = self._store_artifact("midi", "mid", mid_bytes)
            midi_b64 = base64.b64encode(mid_bytes).decode("ascii")
            snap = self._state_snapshot_dict()
            return {
                **snap,
                "fmt": fmt,
                "tpb": tpb,
                "midi_url": midi_url,
                "midi_b64": midi_b64,
                "inspect": inspect_info,
                "acia": acia_info,
                "tracker": tracker.render(tl, title=f"export fmt={fmt} tpb={tpb}"),
            }

    def import_midi(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")
        midi_b64 = body.get("midi_b64", "")
        if not isinstance(midi_b64, str) or not midi_b64.strip():
            raise ValueError("'midi_b64' must be a non-empty base64 string")
        try:
            raw = base64.b64decode(midi_b64.strip(), validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 payload: {exc}") from exc
        if len(raw) < 14:
            raise ValueError("Invalid MIDI file: too short")

        tmp_mid = self._work_dir / f"_studio_imp_{threading.get_ident()}.mid"
        try:
            tmp_mid.write_bytes(raw)
            try:
                events = midi_io.import_midi(tmp_mid)
                markup = score.to_markup(events)
                inspect_info = atari_midi.inspect_midi(tmp_mid)
                acia_info = atari_midi.simulate_acia_timing(tmp_mid)
            except (OSError, EOFError, ValueError) as exc:
                raise ValueError(f"Invalid MIDI file: {exc}") from exc
        finally:
            tmp_mid.unlink(missing_ok=True)

        with self.lock:
            snap = self._state_snapshot_dict()
        return {
            **snap,
            "score": markup,
            "markup": markup,
            "events": [_event_to_dict(ev) for ev in events],
            "inspect": inspect_info,
            "acia": acia_info,
        }

    def tract_live(self, body: dict[str, Any]) -> dict[str, Any]:
        """Interactive Pink-Trombone-style live vocal-tract posture synthesis."""
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")

        def _req_float(key: str, default: float) -> float:
            raw = body.get(key, default)
            if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.number)):
                raise ValueError(f"{key!r} must be a finite number")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"{key!r} must be finite")
            return val

        tongue_pos = _req_float("tongue_pos", 22.0)
        tongue_diam = _req_float("tongue_diam", 1.45)
        jaw = _req_float("jaw", 0.55)
        lip_diam = _req_float("lip_diam", 1.55)
        lip_round = _req_float("lip_round", 0.25)
        tip_pos = _req_float("tip_pos", 36.0)
        tip_diam = _req_float("tip_diam", 2.50)
        velum = _req_float("velum", 0.04)
        f0_hz = _req_float("f0_hz", 224.0)
        dur_s = _req_float("dur_s", 0.42)
        if dur_s <= 0.0 or f0_hz <= 0.0:
            raise ValueError("'dur_s' and 'f0_hz' must be positive")
        genes = body.get("genes")
        seed = _require_nonneg_int("seed", body["seed"]) if "seed" in body else self.turn

        with self.lock:
            spec = self._load_voice_spec("zoe-body", genes=genes)
            genome = anatomy.complete(spec.get("genome"))
            audio, meta = anatomy.synthesize_posture(
                tongue_pos=tongue_pos,
                tongue_diam=tongue_diam,
                jaw=jaw,
                lip_diam=lip_diam,
                lip_round=lip_round,
                tip_pos=tip_pos,
                tip_diam=tip_diam,
                velum=velum,
                f0_hz=f0_hz,
                dur_s=dur_s,
                g=genome,
                sr=SR,
                seed=seed,
            )
            audio = limit(audio)
            self.turn += 1

            wav_bytes = _encode_wav_bytes(audio, SR)
            audio_url = self._store_artifact("audio", "wav", wav_bytes)
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

            # Infer closest phoneme for cymatics plate visualization
            if tip_diam < 0.44 or lip_diam < 0.35:
                ph = "S" if tip_pos >= 34.0 else "SH"
            elif velum > 0.40:
                ph = "NG" if tongue_pos < 24.0 else "N"
            elif tongue_pos >= 26.0 and tongue_diam < 1.15:
                ph = "IY"
            elif tongue_pos <= 18.0 and lip_round > 0.45:
                ph = "UW"
            elif tongue_pos <= 19.0 and tongue_diam >= 1.25:
                ph = "AA"
            elif tongue_pos >= 24.0:
                ph = "EH"
            else:
                ph = "AH"

            cym = self._compute_cymatics_bundle(
                ph,
                audio,
                sr=SR,
                f0_hz=float(meta["f0_hz"]),
                grid_size=32,
                phoneme_override=ph,
            )
            body_xray = {
                "n_tract": anatomy.N_TRACT,
                "ctrl_dt": anatomy.CTRL_DT,
                "times_s": [0.0],
                "diam_oral": [meta["diam_oral"]],
                "velum": [meta["velum"]],
                "lung_vol": [meta["lung_vol_end_l"]],
                "p_sub": [0.55],
                "p_oral": [0.18 if tip_diam < 0.44 else 0.04],
                "glottal_amp": [0.62],
                "f0_hz": [meta["f0_hz"]],
                "lung_drive": [float(genome["lung_pressure"])],
                "breaths_taken": 0,
                "start_lung_l": round(0.85 * float(genome["lung_capacity_l"]), 4),
                "end_lung_l": meta["lung_vol_end_l"],
                "min_lung_l": meta["lung_vol_end_l"],
                "lung_cap_l": float(genome["lung_capacity_l"]),
                "formants_hz": meta["formants_hz"],
                "trachea_length_cm": meta["trachea_length_cm"],
                "piriform_vol_cm3": meta["piriform_vol_cm3"],
            }
            snap = self._state_snapshot_dict()
            return {
                **snap,
                "audio_url": audio_url,
                "wav_url": audio_url,
                "audio_b64": audio_b64,
                "sr": SR,
                "duration_s": meta["duration_s"],
                "formants_hz": meta["formants_hz"],
                "posture": {
                    "tongue_pos": round(float(np.clip(tongue_pos, 9.0, 35.0)), 3),
                    "tongue_diam": round(float(np.clip(tongue_diam, 0.10, 2.60)), 3),
                    "jaw": round(float(np.clip(jaw, 0.05, 1.20)), 3),
                    "lip_diam": round(float(np.clip(lip_diam, 0.0, 2.80)), 3),
                    "lip_round": round(float(np.clip(lip_round, 0.0, 1.0)), 3),
                    "tip_pos": round(float(np.clip(tip_pos, 20.0, 42.5)), 3),
                    "tip_diam": round(float(np.clip(tip_diam, 0.0, 2.60)), 3),
                    "velum": round(float(np.clip(velum, 0.0, 1.20)), 3),
                    "f0_hz": meta["f0_hz"],
                },
                "body_xray": body_xray,
                "cymatics": cym,
                "waterfall": cym["waterfall"],
            }

    def atari_groove(self, body: dict[str, Any]) -> dict[str, Any]:
        """Generate an Atari ST GROOVE.PRG polyrhythmic SMF Type-0 file + YM2149 PSG preview."""
        if not isinstance(body, dict):
            raise ValueError("Request JSON must be an object")
        bars_raw = body.get("bars", 2)
        tpb_raw = body.get("tpb", 192)
        bpm_raw = body.get("bpm", 118.0)
        trans_raw = body.get("transpose", 0)
        if any(isinstance(x, (bool, np.bool_)) for x in (bars_raw, tpb_raw, bpm_raw, trans_raw)):
            raise ValueError("bars, tpb, bpm, and transpose must be numeric")
        if not isinstance(bars_raw, (int, np.integer)) or not isinstance(tpb_raw, (int, np.integer)) or not isinstance(trans_raw, (int, np.integer)):
            raise ValueError("bars, tpb, and transpose must be integers")
        if not isinstance(bpm_raw, (int, float, np.number)) or not math.isfinite(float(bpm_raw)):
            raise ValueError("bpm must be a finite number")
        bars = int(bars_raw)
        tpb = int(tpb_raw)
        bpm = float(bpm_raw)
        transpose = int(trans_raw)
        if not (1 <= bars <= 16):
            raise ValueError("bars must be in 1..16")
        if not (-24 <= transpose <= 24):
            raise ValueError("transpose must be in -24..24")
        seed = _require_nonneg_int("seed", body["seed"]) if "seed" in body else (1989 + self.turn)

        with self.lock:
            tmp_mid = self._work_dir / f"_studio_groove_{threading.get_ident()}.mid"
            try:
                res = atari_midi.build_zoe_groove_midi(
                    tmp_mid, bars=bars, bpm=bpm, tpb=tpb, transpose=transpose, seed=seed,
                )
                mid_bytes = tmp_mid.read_bytes()
                inspect_info = atari_midi.inspect_midi(tmp_mid)
                audio, sr = atari_midi.preview_midi_psg(tmp_mid, sr=SR)
            finally:
                tmp_mid.unlink(missing_ok=True)

            self.turn += 1
            wav_bytes = _encode_wav_bytes(audio, sr)
            audio_url = self._store_artifact("audio", "wav", wav_bytes)
            midi_url = self._store_artifact("midi", "mid", mid_bytes)
            midi_b64 = base64.b64encode(mid_bytes).decode("ascii")
            cym = self._compute_cymatics_bundle("IY", audio, sr=sr, f0_hz=220.0, grid_size=32, phoneme_override="IY")
            acia = res["acia"]
            tracker_txt = (
                f"ATARI ST GROOVE (SMF Type 0, tpb={tpb}, bpm={bpm:.0f}, bars={bars})\n"
                f"Tracks: 3 polyrhythmic (7-step shuttle melody, 5-step ch10 vocals, 4-step CC20 excitement)\n"
                f"Events: {res['event_count']} | Wire: {acia['wire_bytes']} bytes @ {acia['acia_baud']} baud "
                f"({acia['byte_us']} us/byte)\n"
                f"ACIA Burst Lag: peak={acia['peak_lag_ms']} ms (mean={acia['mean_lag_ms']} ms) | "
                f"Wire Util: {acia['bandwidth_pct']}%"
            )
            snap = self._state_snapshot_dict()
            return {
                **snap,
                "audio_url": audio_url,
                "wav_url": audio_url,
                "midi_url": midi_url,
                "midi_b64": midi_b64,
                "sr": sr,
                "duration_s": round(float(len(audio)) / float(sr), 4),
                "groove": {k: v for k, v in res.items() if k != "out_path"},
                "acia": acia,
                "inspect": inspect_info,
                "cymatics": cym,
                "waterfall": cym["waterfall"],
                "tracker": tracker_txt,
            }


class _StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], RequestHandlerClass, engine: StudioEngine) -> None:
        self.engine = engine
        self._stop_event = threading.Event()
        super().__init__(server_address, RequestHandlerClass)

    def shutdown(self) -> None:
        self._stop_event.set()
        super().shutdown()

    def server_close(self) -> None:
        self._stop_event.set()
        self.engine.close()
        super().server_close()


class _StudioHTTPServerV6(_StudioHTTPServer):
    address_family = socket.AF_INET6


class _PayloadTooLargeError(ValueError):
    """Raised when POST Content-Length exceeds MAX_BODY_BYTES."""


class _StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _StudioHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        code: int,
        content_type: str,
        payload: bytes,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            headers = dict(extra_headers or {})
            if self.close_connection and not any(k.lower() == "connection" for k in headers):
                headers["Connection"] = "close"
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if payload:
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _send_json(
        self,
        code: int,
        payload: Any,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._send_bytes(
            code,
            "application/json; charset=utf-8",
            _json_dumps_bytes(payload),
            extra_headers=extra_headers,
        )

    def _send_error_json(
        self,
        code: int,
        message: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        with self.server.engine.lock:
            pol, reason = self.server.engine.mood.policy()
            state = dict(self.server.engine.mood.state)
        self._send_json(
            code,
            {
                "error": str(message),
                "policy": pol,
                "reason": reason,
                "state": state,
                "mood": state,
                "honest_identity": dict(HONEST_IDENTITY),
            },
            extra_headers=extra_headers,
        )

    def handle_expect_100(self) -> bool:
        raw_len = self.headers.get("Content-Length", "")
        if raw_len:
            try:
                length = int(raw_len)
            except ValueError:
                length = -1
            if length > MAX_BODY_BYTES:
                self.close_connection = True
                self._send_error_json(413, f"Request body exceeds {MAX_BODY_BYTES} bytes")
                self.wfile.flush()
                return False
        return super().handle_expect_100()

    def _drain_oversized_body(
        self,
        length: int,
        max_drain: int = MAX_DRAIN_BYTES,
        idle_timeout: float = 0.2,
        max_drain_seconds: float = 1.0,
    ) -> None:
        to_drain = min(max(0, int(length)), int(max_drain))
        if to_drain <= 0:
            return
        orig_timeout = self.connection.gettimeout()
        deadline = time.monotonic() + float(max_drain_seconds)
        read_fn = getattr(self.rfile, "read1", self.rfile.read)
        try:
            remaining = to_drain
            while remaining > 0:
                rem_time = deadline - time.monotonic()
                if rem_time <= 0.0:
                    break
                self.connection.settimeout(min(float(idle_timeout), rem_time))
                chunk = read_fn(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (TimeoutError, OSError):
            pass
        finally:
            try:
                self.connection.settimeout(orig_timeout)
            except OSError:
                pass

    def _read_json(self) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise ValueError("Transfer-Encoding is not supported; send Content-Length")
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            self.close_connection = True
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0:
            self.close_connection = True
            raise ValueError("Invalid negative Content-Length header")
        if length == 0:
            raise ValueError("Empty JSON request body")
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._drain_oversized_body(length)
            raise _PayloadTooLargeError(f"Request body exceeds {MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        if len(raw) < length:
            self.close_connection = True
            raise EOFError("Truncated request body")
        doc = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_nonfinite_json_constant,
            parse_float=_parse_finite_json_float,
        )
        if not isinstance(doc, dict):
            raise ValueError("JSON request body must be an object")
        return doc

    def _serve_static(self, filename: str, content_type: str) -> None:
        target = (STATIC_DIR / filename).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_error_json(404, f"Static asset not found: {filename}")
            return
        self._send_bytes(200, content_type, target.read_bytes())

    def _serve_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        q = self.server.engine.subscribe_sse()
        try:
            initial = self.server.engine.snapshot_sse_frame("state").encode("utf-8")
            self.wfile.write(initial)
            self.wfile.flush()

            last_keepalive = time.monotonic()
            while not self.server._stop_event.is_set():
                try:
                    frame = q.get(timeout=0.35)
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()
                    last_keepalive = time.monotonic()
                except queue.Empty:
                    if time.monotonic() - last_keepalive >= 10.0:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last_keepalive = time.monotonic()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.server.engine.unsubscribe_sse(q)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/" or path == "/index.html":
                self._serve_static("index.html", "text/html; charset=utf-8")
                return
            if path == "/static/app.js":
                self._serve_static("app.js", "application/javascript; charset=utf-8")
                return
            if path == "/static/style.css":
                self._serve_static("style.css", "text/css; charset=utf-8")
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path == "/api/status":
                self._send_json(200, self.server.engine.get_status())
                return
            if path == "/api/events":
                self._serve_sse()
                return

            m_aud = _ARTIFACT_AUDIO_RE.match(path)
            if m_aud:
                data = self.server.engine.get_artifact("audio", m_aud.group(1))
                if data is None:
                    self._send_error_json(404, "Audio artifact not found")
                    return
                self._send_bytes(
                    200,
                    "audio/wav",
                    data,
                    extra_headers={"Content-Disposition": f'inline; filename="{m_aud.group(1)}.wav"'},
                )
                return

            m_mid = _ARTIFACT_MIDI_RE.match(path)
            if m_mid:
                data = self.server.engine.get_artifact("midi", m_mid.group(1))
                if data is None:
                    self._send_error_json(404, "MIDI artifact not found")
                    return
                self._send_bytes(
                    200,
                    "audio/midi",
                    data,
                    extra_headers={"Content-Disposition": f'attachment; filename="{m_mid.group(1)}.mid"'},
                )
                return

            self._send_error_json(404, f"Not found: {path}")
        except FileNotFoundError as exc:
            self._send_error_json(503, str(exc))
        except Exception as exc:
            self._send_error_json(500, f"Internal error: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/mood":
                self._send_json(200, self.server.engine.update_mood(body))
                return
            if path == "/api/perform":
                self._send_json(200, self.server.engine.perform(body))
                return
            if path == "/api/vocal":
                self._send_json(200, self.server.engine.trigger_vocal(body))
                return
            if path == "/api/sing":
                self._send_json(200, self.server.engine.sing(body))
                return
            if path == "/api/export-midi":
                self._send_json(200, self.server.engine.export_midi(body))
                return
            if path == "/api/import-midi":
                self._send_json(200, self.server.engine.import_midi(body))
                return
            if path == "/api/tract-live":
                self._send_json(200, self.server.engine.tract_live(body))
                return
            if path == "/api/atari-groove":
                self._send_json(200, self.server.engine.atari_groove(body))
                return
            self._send_error_json(404, f"Not found: {path}")
        except consent.ConsentError as exc:
            self._send_error_json(403, f"Consent required: {exc}")
        except KeyError as exc:
            self._send_error_json(404, str(exc))
        except _PayloadTooLargeError as exc:
            self._send_error_json(413, str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(503, str(exc))
        except (ValueError, TypeError, OverflowError, MemoryError, json.JSONDecodeError, EOFError) as exc:
            self._send_error_json(400, str(exc))
        except Exception as exc:
            self._send_error_json(500, f"Internal error: {exc}")


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    state_dir: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback-bound ThreadingHTTPServer for the zoe-voice Web Studio."""
    safe_host = _assert_loopback_host(host)
    if isinstance(port, (bool, np.bool_)) or not isinstance(port, (int, np.integer)):
        raise ValueError(f"port must be an integer in 0..65535, got {port!r}")
    port_i = int(port)
    if port_i < 0 or port_i > 65535:
        raise ValueError(f"port must be in 0..65535, got {port_i}")
    engine = StudioEngine(state_dir=state_dir)
    server_cls = _StudioHTTPServerV6 if ":" in safe_host else _StudioHTTPServer
    try:
        return server_cls((safe_host, port_i), _StudioHandler, engine=engine)
    except Exception:
        engine.close()
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="zoe-voice studio", description="Launch the local zoe-voice Web Studio")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback host (127.0.0.1, localhost, ::1)")
    ap.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765)")
    ap.add_argument("--state-dir", default=None, help="Directory for studio mood/temp state")
    ap.add_argument("--no-browser", action="store_true", help="Do not launch a desktop browser")
    args = ap.parse_args(argv)

    srv = create_studio_server(host=args.host, port=args.port, state_dir=args.state_dir)
    actual_port = srv.server_address[1]
    host_disp = f"[{args.host}]" if ":" in args.host and not args.host.startswith("[") else args.host
    url = f"http://{host_disp}:{actual_port}/"
    print(f"zoe-voice Studio listening on {url}", flush=True)

    if not args.no_browser:
        try:
            subprocess.Popen(
                ["xdg-open", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception:
            pass

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
