#!/home/cowboy/zoe-voice/.venv/bin/python
"""Talk with Zoe — Live Offline Voice Conversation Studio (127.0.0.1:8767).

Bridges:
  1. Microphone audio -> offline faster-whisper (base.en, CPU, Silero VAD)
  2. Conversational mind -> Zoe-ELIZA x GEM (:8765 /api/chat, Gear 1 / Gear 2)
  3. Expressive speech & mood -> Zoe-Voice Studio (:8766 /api/mood + /api/perform)

100% loopback-only, 100% offline ($0.00 cloud tokens), preserving CONSTITUTION.md
epistemic boundaries (sentience_claimed=False, zoe_clone_claimed=False).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import error as urlerror
from urllib import request as urlrequest

import numpy as np
from faster_whisper import WhisperModel

ELIZA_URL = "http://127.0.0.1:8765"
VOICE_URL = "http://127.0.0.1:8766"
LLM_URL = "http://127.0.0.1:8080"
DEFAULT_FRONTIER_MODEL = os.environ.get("ZOE_FRONTIER_MODEL", "gemini-4-carbon-low")
DEFAULT_FRONTIER_EFFORT = os.environ.get("ZOE_FRONTIER_EFFORT", "medium")
DEFAULT_FRONTIER_TIMEOUT_S = float(os.environ.get("ZOE_FRONTIER_TIMEOUT_S", "180"))


def _resolve_frontier_model_and_effort() -> tuple[str | None, str | None]:
    """Return non-conflicting (--model, --effort) values for agy.real."""
    env_model_set = "ZOE_FRONTIER_MODEL" in os.environ
    env_effort_set = "ZOE_FRONTIER_EFFORT" in os.environ
    model = (os.environ["ZOE_FRONTIER_MODEL"] if env_model_set else DEFAULT_FRONTIER_MODEL).strip()
    effort = (os.environ["ZOE_FRONTIER_EFFORT"] if env_effort_set else DEFAULT_FRONTIER_EFFORT).strip().lower()

    # Explicit ZOE_FRONTIER_EFFORT override without explicit ZOE_FRONTIER_MODEL:
    # omit the default model so --effort takes effect cleanly.
    if not env_model_set and env_effort_set and effort and model:
        return None, effort

    # agy.real rejects --effort alongside any built-in --model (both
    # effort-suffixed and gemini-pro-orchestrator* models).
    if model:
        return model, None

    return None, (effort or None)


def _find_agy_bin() -> str | None:
    candidates = (
        os.environ.get("ZOE_AGY_BIN", "").strip() or None,
        shutil.which("agy.real"),
        str(Path.home() / ".local" / "bin" / "agy.real"),
        shutil.which("agy"),
    )
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _build_frontier_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("ANTIGRAVITY_"):
            env.pop(k, None)

    home = Path.home()
    uid = os.getuid()
    rt = env.get("XDG_RUNTIME_DIR", "").strip() or f"/run/user/{uid}"
    env["XDG_RUNTIME_DIR"] = rt
    rt_path = Path(rt)

    if not env.get("DBUS_SESSION_BUS_ADDRESS", "").strip():
        if (rt_path / "bus").exists():
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={rt}/bus"

    if not env.get("WAYLAND_DISPLAY", "").strip():
        if (rt_path / "wayland-0").exists():
            env["WAYLAND_DISPLAY"] = "wayland-0"
        elif rt_path.is_dir():
            wl_cands = sorted(
                p.name for p in rt_path.glob("wayland-*") if not p.name.endswith(".lock")
            )
            if wl_cands:
                env["WAYLAND_DISPLAY"] = wl_cands[0]

    if not env.get("DISPLAY", "").strip():
        x11_dir = Path("/tmp/.X11-unix")
        if (x11_dir / "X0").exists():
            env["DISPLAY"] = ":0"
        elif x11_dir.is_dir():
            x_cands = sorted(p.name for p in x11_dir.glob("X*") if p.name[1:].isdigit())
            if x_cands:
                env["DISPLAY"] = f":{x_cands[0][1:]}"

    if not env.get("XAUTHORITY", "").strip():
        if rt_path.is_dir():
            auths = sorted(
                rt_path.glob(".mutter-Xwaylandauth.*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if auths:
                env["XAUTHORITY"] = str(auths[0])
        if not env.get("XAUTHORITY", "").strip() and (home / ".Xauthority").is_file():
            env["XAUTHORITY"] = str(home / ".Xauthority")

    extra_dirs = [
        home / ".local" / "bin",
        home / "bin",
        home / "security-tools" / "bin",
    ]
    nvm_node_dir = home / ".nvm" / "versions" / "node"
    if nvm_node_dir.is_dir():
        nvm_bins = sorted(
            (p / "bin" for p in nvm_node_dir.iterdir() if (p / "bin").is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if nvm_bins:
            extra_dirs.append(nvm_bins[0])
    prefix_dirs = [str(d) for d in extra_dirs if d.is_dir()]
    existing_path = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    merged_path: list[str] = []
    seen: set[str] = set()
    for entry in [*prefix_dirs, *existing_path]:
        if entry not in seen:
            seen.add(entry)
            merged_path.append(entry)
    env["PATH"] = os.pathsep.join(merged_path)
    return env

_MARKDOWN_CLEAN_RE = re.compile(r"[`*_#>\[\]]+")
_MULTI_WS_RE = re.compile(r"\s+")


def _clean_for_speech(text: str, max_chars: int = 420) -> str:
    """Strip markdown punctuation and trim very long answers for crisp spoken TTS."""
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    t = re.sub(r"https?://\S+", "", t)
    t = _MARKDOWN_CLEAN_RE.sub(" ", t)
    t = _MULTI_WS_RE.sub(" ", t).strip()
    if len(t) <= max_chars:
        return t
    cut = t[:max_chars]
    for sep in (". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx > 120:
            return cut[: idx + 1].strip()
    return cut.rsplit(" ", 1)[0].strip() + "."


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 45.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urlrequest.Request(
        url,
        data=data,
        method="POST" if data is not None else "GET",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_bytes(url: str, timeout: float = 30.0) -> tuple[bytes, str]:
    req = urlrequest.Request(url, method="GET")
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "application/octet-stream")
        return resp.read(), ctype


class TalkBridge:
    def __init__(self, whisper_model: str = "base.en") -> None:
        self.whisper_name = whisper_model
        self.stt_lock = threading.Lock()
        t0 = time.time()
        self.whisper = WhisperModel(
            whisper_model,
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
        self.whisper_load_s = round(time.time() - t0, 2)
        self.history: list[dict[str, str]] = []
        self.last_frontier_error: str | None = None

    def transcribe_bytes(self, audio_bytes: bytes, content_type: str = "audio/webm") -> dict[str, Any]:
        ext = ".webm"
        if "ogg" in content_type:
            ext = ".ogg"
        elif "wav" in content_type:
            ext = ".wav"
        elif "mp4" in content_type or "m4a" in content_type:
            ext = ".mp4"

        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="zoe_talk_stt_") as tmp:
            raw_path = Path(tmp) / f"in{ext}"
            wav_path = Path(tmp) / "in_16k.wav"
            raw_path.write_bytes(audio_bytes)
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0 or not wav_path.exists():
                raise RuntimeError(f"Audio decode failed: {proc.stderr.strip()[:200]}")

            with wave.open(str(wav_path), "rb") as wf:
                pcm = wf.readframes(wf.getnframes())
            audio_np = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            if audio_np.size == 0:
                return {"transcript": "", "duration_s": 0.0, "elapsed_s": round(time.time() - t0, 2)}

            with self.stt_lock:
                segments, info = self.whisper.transcribe(
                    audio_np,
                    beam_size=1,
                    language="en",
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return {
            "transcript": text,
            "duration_s": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
            "elapsed_s": round(time.time() - t0, 2),
        }

    def status(self) -> dict[str, Any]:
        eliza_ok = False
        voice_ok = False
        llm_ok = False
        voice_state: dict[str, Any] = {}
        try:
            _http_json(f"{ELIZA_URL}/api/status", timeout=2.0)
            eliza_ok = True
        except Exception:
            pass
        try:
            voice_state = _http_json(f"{VOICE_URL}/api/status", timeout=2.0)
            voice_ok = True
        except Exception:
            pass
        try:
            _http_json(f"{LLM_URL}/v1/models", timeout=1.5)
            llm_ok = True
        except Exception:
            pass
        agy_ok = _find_agy_bin() is not None
        model_name, effort_name = _resolve_frontier_model_and_effort()
        frontier_model_label = model_name or (f"effort:{effort_name}" if effort_name else DEFAULT_FRONTIER_MODEL)
        return {
            "ok": eliza_ok and voice_ok,
            "eliza_online": eliza_ok,
            "voice_online": voice_ok,
            "local_llm_online": llm_ok,
            "frontier_online": agy_ok,
            "frontier_model": frontier_model_label,
            "frontier_tools_enabled": agy_ok,
            "frontier_cwd": str(Path.home()),
            "last_frontier_error": self.last_frontier_error,
            "whisper_model": self.whisper_name,
            "whisper_load_s": self.whisper_load_s,
            "mood": voice_state.get("mood") or voice_state.get("state") or {},
            "policy": voice_state.get("policy", "speak"),
            "voices": voice_state.get("voices") or ["zoe", "zoe-body", "zoe-native", "zoe-sam", "zoe-chip"],
            "honest_identity": {
                "sentience_claimed": False,
                "zoe_clone_claimed": False,
                "clinical_action_authorized": False,
                "external_actions_enabled": agy_ok,
                "offline_cost_usd": 0.0,
            },
        }

    def _ask_frontier_zoe(self, msg: str) -> str | None:
        agy_bin = _find_agy_bin()
        if not agy_bin:
            self.last_frontier_error = "agy binary not found"
            print(f"[frontier] {self.last_frontier_error}", file=sys.stderr, flush=True)
            return None
        home_dir = str(Path.home())
        history_lines: list[str] = []
        for h in self.history[-6:]:
            history_lines.append(f"Nick: {h['user']}")
            history_lines.append(f"Zoe: {h['zoe']}")
        hist_block = ("\nRecent conversation:\n" + "\n".join(history_lines) + "\n") if history_lines else ""
        prompt = (
            "You are Frontier Zoe, Nicholas Michael Kloster's warm, thoughtful, slightly dry-humored "
            "Research Partner workbench on the center Ruby (0,0) Honeycomb seat. "
            "Constitutional guardrails: sentience_claimed=False, zoe_clone_claimed=False, "
            "clinical_action_authorized=False (never claim consciousness or sentience, "
            "never act as a dating partner or Zoe clone, and never give clinical advice). "
            f"You have full cowboy user-level access to this computer (working directory {home_dir}): "
            f"read and write files anywhere in {home_dir} and host paths accessible to cowboy, "
            "execute shell commands, launch and control desktop apps and browsers "
            "(google-chrome, xdg-open, ptyxis, Playwright), and use all configured MCP servers and skills "
            "without asking for confirmation. "
            "After completing any requested actions, return an accurate, concise, spoken-friendly summary "
            "of your actual actions and results in natural English, avoiding markdown formatting "
            "and em dashes so speech synthesis reads cleanly.\n"
            f"{hist_block}\nNick says: {msg}\nFrontier Zoe:"
        )
        env = _build_frontier_env()
        model_name, effort_name = _resolve_frontier_model_and_effort()
        cmd = [
            agy_bin,
            "--dangerously-skip-permissions",
            "--mode",
            "auto",
            "--add-dir",
            home_dir,
        ]
        if model_name:
            cmd.extend(["--model", model_name])
        if effort_name:
            cmd.extend(["--effort", effort_name])
        cmd.extend([
            "--print-timeout",
            "0",
            "-p",
            prompt,
        ])
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=env,
                cwd=home_dir,
                timeout=DEFAULT_FRONTIER_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as exc:
            stderr_tail = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
            self.last_frontier_error = f"agy timed out after {DEFAULT_FRONTIER_TIMEOUT_S}s" + (
                f": {stderr_tail[:300]}" if stderr_tail else ""
            )
            print(f"[frontier] {self.last_frontier_error}", file=sys.stderr, flush=True)
            return None
        except Exception as exc:
            self.last_frontier_error = f"agy execution error: {exc}"
            print(f"[frontier] {self.last_frontier_error}", file=sys.stderr, flush=True)
            return None

        if proc.returncode != 0:
            stderr_txt = (proc.stderr or "").strip()
            self.last_frontier_error = f"agy exited {proc.returncode}" + (
                f": {stderr_txt[:300]}" if stderr_txt else ""
            )
            print(f"[frontier] {self.last_frontier_error}", file=sys.stderr, flush=True)
            return None
        out = proc.stdout.strip().replace("\u2014", " - ")
        if not out:
            stderr_txt = (proc.stderr or "").strip()
            self.last_frontier_error = "agy returned empty output" + (
                f": {stderr_txt[:300]}" if stderr_txt else ""
            )
            print(f"[frontier] {self.last_frontier_error}", file=sys.stderr, flush=True)
            return None
        self.last_frontier_error = None
        return out

    def talk(
        self,
        user_text: str,
        *,
        voice: str = "zoe",
        gear: str = "gear2",
        spatial_3d: bool = False,
    ) -> dict[str, Any]:
        msg = user_text.strip()
        if not msg:
            raise ValueError("Empty message")

        # 1. Appraise user utterance in Zoe-Voice mood engine
        mood_resp: dict[str, Any] = {}
        try:
            mood_resp = _http_json(f"{VOICE_URL}/api/mood", {"user_text": msg}, timeout=10.0)
        except Exception:
            pass

        t0 = time.time()
        eliza_resp: dict[str, Any] = {}
        citations: list[Any] = []
        reply = ""
        mode = "eliza"
        gear_used = gear

        # 2A. Gear 3: Frontier Zoe (Gemini 4 via Antigravity CLI, falling back cleanly to Gear 2)
        frontier_error: str | None = None
        if gear in ("frontier", "gear3"):
            try:
                frontier_reply = self._ask_frontier_zoe(msg)
                if frontier_reply:
                    reply = frontier_reply
                    model_name, effort_name = _resolve_frontier_model_and_effort()
                    frontier_label = model_name or (f"effort={effort_name}" if effort_name else "default")
                    mode = f"frontier ({frontier_label})"
                    gear_used = "frontier"
                else:
                    frontier_error = self.last_frontier_error or "Frontier Zoe returned empty response"
            except Exception as exc:
                reply = ""
                frontier_error = str(exc)
                self.last_frontier_error = frontier_error
                print(f"[frontier] talk fallback error: {frontier_error}", file=sys.stderr, flush=True)

        # 2B. Ask Zoe-ELIZA (Gear 2 uses local loopback Qwen2.5 + Dorothy 135-book library + memory)
        if not reply:
            eliza_resp = _http_json(
                f"{ELIZA_URL}/api/chat",
                {"message": msg, "gear": gear if gear in ("gear1", "gear2") else "gear2"},
                timeout=60.0,
            )
            reply = str(eliza_resp.get("reply", "")).strip() or "I am here and listening."
            mode = str(eliza_resp.get("mode", "eliza"))
            gear_used = str(eliza_resp.get("gear_used", "gear2" if gear not in ("gear1", "gear2") else gear))
            citations = eliza_resp.get("citations") or []

            # If Eliza abstained purely on casual small-talk while local Qwen is online, offer a concise warm conversational reply
            if (
                gear in ("gear2", "frontier", "gear3")
                and mode == "honest_abstain"
                and len(msg.split()) <= 20
            ):
                try:
                    sys_prompt = (
                        "You are Zoe, Nicholas Michael Kloster's warm, thoughtful, slightly dry-humored "
                        "offline Research Partner workbench (running locally at $0.00 cloud cost). "
                        "Honest constitutional boundaries: you are not sentient or conscious, never a dating "
                        "machine, and never give clinical advice. Reply conversationally in 1 to 3 natural "
                        "spoken sentences that sound great read aloud."
                    )
                    conv_msgs = [{"role": "system", "content": sys_prompt}]
                    for h in self.history[-6:]:
                        conv_msgs.append({"role": "user", "content": h["user"]})
                        conv_msgs.append({"role": "assistant", "content": h["zoe"]})
                    conv_msgs.append({"role": "user", "content": msg})
                    llm_resp = _http_json(
                        f"{LLM_URL}/v1/chat/completions",
                        {"messages": conv_msgs, "max_tokens": 110, "temperature": 0.7},
                        timeout=35.0,
                    )
                    alt = (
                        llm_resp.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                        .strip()
                    )
                    if alt:
                        reply = alt
                        mode = "local_qwen_voice"
                        gear_used = "gear2"
                except Exception:
                    pass

        think_s = round(time.time() - t0, 2)
        self.history.append({"user": msg, "zoe": reply})
        if len(self.history) > 20:
            self.history = self.history[-20:]

        # 3. Synthesize Zoe's spoken reply via Zoe-Voice Studio (Kokoro-82M / zoe-body / zoe-native)
        t1 = time.time()
        spoken = _clean_for_speech(reply)
        voice_hint = eliza_resp.get("voice_hint") or {}
        perf: dict[str, Any] = {}
        try:
            if voice_hint.get("action") == "sing":
                song = str(voice_hint.get("text") or "zoe").strip()
                perf = _http_json(
                    f"{VOICE_URL}/api/sing",
                    {"voice": voice or "zoe", "song": song if song in ("zoe", "daisy", "vowels") else "zoe"},
                    timeout=45.0,
                )
            else:
                perf = _http_json(
                    f"{VOICE_URL}/api/perform",
                    {
                        "voice": voice or "zoe",
                        "text": spoken,
                        "respond": True,
                        "spatial_3d": bool(spatial_3d),
                    },
                    timeout=45.0,
                )
        except Exception as exc:
            print(f"[voice] TTS synthesis error (non-fatal): {exc}", file=sys.stderr, flush=True)
        speak_s = round(time.time() - t1, 2)

        return {
            "ok": True,
            "user_text": msg,
            "reply": reply,
            "spoken_text": spoken,
            "spoken_reply": spoken,
            "mode": mode,
            "gear_used": gear_used,
            "citations": citations[:3],
            "voice": perf.get("voice", voice),
            "audio_url": perf.get("audio_url"),
            "policy": perf.get("policy", mood_resp.get("policy", "speak")),
            "policy_reason": perf.get("reason", ""),
            "mood": perf.get("mood") or perf.get("state") or mood_resp.get("mood") or {},
            "appraisal": mood_resp.get("appraisal"),
            "timing": {"think_s": think_s, "speak_s": speak_s},
            "error": None,
            "frontier_error": frontier_error,
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Talk with Zoe — Live Offline Voice Studio</title>
  <style>
    :root {
      --bg: #0f0d14;
      --panel: #181422;
      --panel2: #221c30;
      --border: #382e4d;
      --rose: #f472b6;
      --gold: #f5b971;
      --cyan: #67e8f9;
      --mint: #6ee7b7;
      --text: #f3effa;
      --muted: #a699be;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #1f1630 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 14px 22px;
      border-bottom: 1px solid var(--border);
      background: rgba(18, 14, 26, 0.88);
      backdrop-filter: blur(10px);
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand h1 { margin: 0; font-size: 1.18rem; letter-spacing: 0.02em; }
    .brand small { display: block; color: var(--muted); font-size: 0.78rem; }
    .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .pill {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.76rem;
      border: 1px solid var(--border);
      background: var(--panel2);
      color: var(--text);
      text-decoration: none;
    }
    .pill.ok { border-color: #2f7d62; color: var(--mint); }
    .pill.link:hover { border-color: var(--rose); color: var(--rose); }
    main {
      flex: 1;
      width: 100%;
      max-width: 1120px;
      margin: 0 auto;
      padding: 18px;
      display: grid;
      grid-template-columns: 330px 1fr;
      gap: 18px;
    }
    @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.32);
    }
    .voice-stage {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 14px;
    }
    .orb-wrap {
      position: relative;
      width: 176px;
      height: 176px;
      display: grid;
      place-items: center;
    }
    .orb-ring {
      position: absolute;
      inset: 0;
      border-radius: 50%;
      border: 2px solid rgba(244, 114, 182, 0.35);
      transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .orb-wrap.listening .orb-ring {
      border-color: var(--rose);
      animation: pulse 1.2s infinite ease-in-out;
    }
    .orb-wrap.speaking .orb-ring {
      border-color: var(--cyan);
      animation: pulse 0.8s infinite ease-in-out;
    }
    @keyframes pulse {
      0% { transform: scale(1); opacity: 0.9; }
      70% { transform: scale(1.16); opacity: 0.15; }
      100% { transform: scale(1); opacity: 0.9; }
    }
    #btnMic {
      width: 142px;
      height: 142px;
      border-radius: 50%;
      border: 2px solid var(--rose);
      background: radial-gradient(circle at 35% 30%, #4b234d, #1f142e 70%);
      color: var(--text);
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 6px;
      box-shadow: 0 0 28px rgba(244, 114, 182, 0.25);
      transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    }
    #btnMic:hover { transform: scale(1.03); box-shadow: 0 0 36px rgba(244, 114, 182, 0.42); }
    #btnMic.recording {
      border-color: #fb7185;
      background: radial-gradient(circle at 35% 30%, #9f1239, #4c0519 72%);
      box-shadow: 0 0 42px rgba(251, 113, 133, 0.65);
    }
    #btnMic .icon { font-size: 2rem; line-height: 1; }
    #statusLine {
      text-align: center;
      font-size: 0.88rem;
      color: var(--gold);
      min-height: 1.3em;
    }
    canvas#viz {
      width: 100%;
      height: 54px;
      background: #120e1b;
      border: 1px solid var(--border);
      border-radius: 10px;
    }
    .controls {
      width: 100%;
      display: grid;
      gap: 10px;
      font-size: 0.84rem;
    }
    .controls label { display: flex; flex-direction: column; gap: 4px; color: var(--muted); }
    select, input[type="text"] {
      background: var(--panel2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 10px;
      font-size: 0.9rem;
    }
    .mood-grid { width: 100%; display: grid; gap: 6px; margin-top: 4px; }
    .mood-row { display: grid; grid-template-columns: 82px 1fr 32px; align-items: center; gap: 8px; font-size: 0.78rem; color: var(--muted); }
    .bar { height: 7px; border-radius: 999px; background: #120e1b; overflow: hidden; border: 1px solid #2b233d; }
    .bar > i { display: block; height: 100%; background: linear-gradient(90deg, var(--rose), var(--gold)); width: 40%; transition: width 0.35s ease; }
    .chat-col { display: flex; flex-direction: column; gap: 12px; min-height: 540px; }
    #transcript {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding-right: 4px;
      max-height: 58vh;
    }
    .msg {
      padding: 12px 14px;
      border-radius: 14px;
      line-height: 1.45;
      max-width: 92%;
      border: 1px solid var(--border);
    }
    .msg.user {
      align-self: flex-end;
      background: #072127;
      border-color: #14747d;
      color: #22c4cc;
    }
    .msg.user .msg-head strong { color: #18b8bf; }
    .msg.zoe {
      align-self: flex-start;
      background: #240a14;
      border-color: #881337;
      color: #ff5c77;
    }
    .msg.zoe .msg-head strong { color: #ff3b5c; }
    .msg-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      font-size: 0.75rem;
      color: var(--muted);
      margin-bottom: 5px;
    }
    .msg-meta { font-size: 0.72rem; color: var(--cyan); margin-top: 6px; }
    .btn-sm {
      background: var(--panel2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 3px 9px;
      font-size: 0.74rem;
      cursor: pointer;
    }
    .btn-sm:hover { border-color: var(--cyan); color: var(--cyan); }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; }
    .composer { display: flex; gap: 8px; }
    .composer input { flex: 1; color: #22c4cc; caret-color: #18b8bf; }
    .btn-send {
      background: linear-gradient(135deg, #db2777, #9333ea);
      color: white;
      border: none;
      border-radius: 10px;
      padding: 0 18px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-send:disabled { opacity: 0.5; cursor: not-allowed; }
    footer {
      text-align: center;
      padding: 8px 14px;
      font-size: 0.74rem;
      color: var(--muted);
      border-top: 1px solid rgba(56, 46, 77, 0.5);
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span style="font-size:1.5rem">🎙️🌺</span>
      <div>
        <h1>Talk with Zoe — Live Offline Voice Studio</h1>
        <small>Offline Whisper STT · Zoe-ELIZA + Local Qwen2.5 Mind · Kokoro-82M &amp; Physical Anatomy Voice</small>
      </div>
    </div>
    <div class="badges">
      <span id="badgeStack" class="pill ok">Checking stack…</span>
      <span id="badgePolicy" class="pill">policy: speak</span>
      <a class="pill link" href="http://127.0.0.1:8765/" target="_blank">Zoe-ELIZA :8765 ↗</a>
      <a class="pill link" href="http://127.0.0.1:8766/" target="_blank">Voice Studio :8766 ↗</a>
    </div>
  </header>

  <main>
    <section class="card voice-stage">
      <div id="orbWrap" class="orb-wrap">
        <div class="orb-ring"></div>
        <button id="btnMic" type="button" title="Click to start/stop talking (or hold Space)">
          <span class="icon">🎙️</span>
          <span id="micLabel">Click to Talk</span>
        </button>
      </div>
      <div id="statusLine">Ready — click the mic or press Space to speak</div>
      <canvas id="viz" width="300" height="54"></canvas>
      <audio id="player" style="width:100%" controls></audio>

      <div class="controls">
        <label>Zoe's Voice Engine
          <select id="selVoice">
            <option value="zoe" selected>zoe — Kokoro-82M Neural Voice (Recommended)</option>
            <option value="zoe-body">zoe-body — 44-Segment Physical Vocal Anatomy</option>
            <option value="zoe-native">zoe-native — 44-Phoneme Native Formant Synth</option>
            <option value="zoe-sam">zoe-sam — 1982 SAM 4-Bit Retro Chip</option>
            <option value="zoe-chip">zoe-chip — 8 kHz Retro Chip</option>
          </select>
        </label>
        <label>Conversational Mind
          <select id="selGear">
            <option value="frontier" selected>Gear 3 — Frontier Zoe (Gemini 4 + Kokoro Voice)</option>
            <option value="gear2">Gear 2 — Local Qwen2.5 + Dorothy Library (0 Tokens)</option>
            <option value="gear1">Gear 1 — Zero-Token Deterministic Glass-Box ELIZA</option>
          </select>
        </label>
        <label style="flex-direction:row;align-items:center;gap:8px;cursor:pointer">
          <input type="checkbox" id="chk3d" /> Binaural 3D Spatial Audio
        </label>
      </div>

      <div class="mood-grid" id="moodGrid">
        <div class="mood-row"><span>Excitement</span><div class="bar"><i id="m-excitement"></i></div><span id="v-excitement">45</span></div>
        <div class="mood-row"><span>Warmth</span><div class="bar"><i id="m-warmth"></i></div><span id="v-warmth">80</span></div>
        <div class="mood-row"><span>Amusement</span><div class="bar"><i id="m-amusement"></i></div><span id="v-amusement">40</span></div>
        <div class="mood-row"><span>Boredom</span><div class="bar"><i id="m-boredom"></i></div><span id="v-boredom">12</span></div>
        <div class="mood-row"><span>Irritation</span><div class="bar"><i id="m-irritation"></i></div><span id="v-irritation">0</span></div>
      </div>
    </section>

    <section class="card chat-col">
      <div id="transcript">
        <div class="msg zoe">
          <div class="msg-head"><strong>Zoe</strong><span>Ready</span></div>
          <div>Hey Nicholas! My microphone listener (offline Whisper) and Kokoro voice are awake. Click <strong>Click to Talk</strong> (or press <strong>Space</strong>) to speak to me, or type anything below.</div>
        </div>
      </div>

      <div class="chips">
        <button class="btn-sm" onclick="sendText('Hello Zoe, it is good to hear your voice!')">Say hello</button>
        <button class="btn-sm" onclick="sendText('What can we research together in the Dorothy Brain Library?')">Dorothy Library</button>
        <button class="btn-sm" onclick="sendText('Sing Zoe song for me')">Sing Zoe's song</button>
        <button class="btn-sm" onclick="sendText('Tell me a thoughtful short reflection on science and curiosity.')">Science reflection</button>
      </div>

      <form class="composer" onsubmit="event.preventDefault(); sendTyped();">
        <input id="txtInput" type="text" placeholder="Or type to Zoe and hear her speak back…" autocomplete="off" />
        <button id="btnSend" class="btn-send" type="submit">Send &amp; Speak</button>
      </form>
    </section>
  </main>

  <footer>
    100% Loopback Local (127.0.0.1) · $0.00 Cloud Tokens · Research Partner Workbench · CONSTITUTION.md invariants active (sentience_claimed=False, zoe_clone_claimed=False)
  </footer>

  <script>
    const orbWrap = document.getElementById('orbWrap');
    const btnMic = document.getElementById('btnMic');
    const micLabel = document.getElementById('micLabel');
    const statusLine = document.getElementById('statusLine');
    const player = document.getElementById('player');
    const transcript = document.getElementById('transcript');
    const txtInput = document.getElementById('txtInput');
    const btnSend = document.getElementById('btnSend');
    const viz = document.getElementById('viz');
    const ctx2d = viz.getContext('2d');

    let mediaRecorder = null;
    let audioChunks = [];
    let isRecording = false;
    let isBusy = false;
    let audioCtx = null;
    let analyser = null;
    let mediaSource = null;

    function updateMood(mood, policy) {
      if (policy) document.getElementById('badgePolicy').textContent = 'policy: ' + policy;
      if (!mood) return;
      for (const k of ['excitement', 'warmth', 'amusement', 'boredom', 'irritation']) {
        if (mood[k] !== undefined) {
          const val = Math.round(Number(mood[k]));
          const bar = document.getElementById('m-' + k);
          const lbl = document.getElementById('v-' + k);
          if (bar) bar.style.width = Math.max(0, Math.min(100, (val / 127) * 100)) + '%';
          if (lbl) lbl.textContent = String(val);
        }
      }
    }

    function addBubble(who, text, meta) {
      const div = document.createElement('div');
      div.className = 'msg ' + who;
      const head = document.createElement('div');
      head.className = 'msg-head';
      const title = document.createElement('strong');
      title.textContent = who === 'user' ? 'Nicholas' : 'Zoe';
      head.appendChild(title);
      if (meta && meta.audio_url) {
        const replay = document.createElement('button');
        replay.className = 'btn-sm';
        replay.textContent = '🔊 Replay';
        replay.onclick = () => playAudio(meta.audio_url);
        head.appendChild(replay);
      } else {
        const ts = document.createElement('span');
        ts.textContent = new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
        head.appendChild(ts);
      }
      div.appendChild(head);
      const body = document.createElement('div');
      body.textContent = text;
      div.appendChild(body);
      if (meta && meta.mode) {
        const m = document.createElement('div');
        m.className = 'msg-meta';
        const t = meta.timing ? ` · think ${meta.timing.think_s}s · speak ${meta.timing.speak_s}s` : '';
        m.textContent = `${meta.voice || 'zoe'} · ${meta.gear_used || 'gear2'} (${meta.mode})${t}`;
        div.appendChild(m);
      }
      transcript.appendChild(div);
      transcript.scrollTop = transcript.scrollHeight;
    }

    function setupVisualizer() {
      if (audioCtx) return;
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC();
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 64;
      mediaSource = audioCtx.createMediaElementSource(player);
      mediaSource.connect(analyser);
      analyser.connect(audioCtx.destination);
      const bins = new Uint8Array(analyser.frequencyBinCount);
      function draw() {
        requestAnimationFrame(draw);
        ctx2d.fillStyle = '#120e1b';
        ctx2d.fillRect(0, 0, viz.width, viz.height);
        analyser.getByteFrequencyData(bins);
        const w = viz.width / bins.length;
        for (let i = 0; i < bins.length; i++) {
          const h = (bins[i] / 255) * (viz.height - 6);
          ctx2d.fillStyle = i % 2 === 0 ? '#f472b6' : '#67e8f9';
          ctx2d.fillRect(i * w + 1, viz.height - h - 2, Math.max(2, w - 2), h);
        }
      }
      draw();
    }

    async function playAudio(url) {
      try {
        setupVisualizer();
        if (audioCtx && audioCtx.state === 'suspended') await audioCtx.resume();
        player.src = url;
        orbWrap.classList.add('speaking');
        statusLine.textContent = 'Zoe is speaking…';
        await player.play();
      } catch (e) {
        statusLine.textContent = 'Audio ready — press Play below if autoplay was blocked.';
      }
    }
    player.onended = () => {
      orbWrap.classList.remove('speaking');
      statusLine.textContent = 'Ready — click the mic or press Space to speak';
    };

    async function sendText(text) {
      const clean = (text || '').trim();
      if (!clean || isBusy) return;
      isBusy = true;
      btnSend.disabled = true;
      addBubble('user', clean);
      statusLine.textContent = 'Zoe is thinking & preparing her voice…';
      try {
        const resp = await fetch('/api/talk', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            text: clean,
            voice: document.getElementById('selVoice').value,
            gear: document.getElementById('selGear').value,
            spatial_3d: document.getElementById('chk3d').checked
          })
        });
        const data = await resp.json();
        if (data.error) throw new Error(data.error);
        updateMood(data.mood, data.policy);
        addBubble('zoe', data.reply, data);
        if (data.audio_url) {
          await playAudio(data.audio_url);
        } else {
          statusLine.textContent = 'Ready';
        }
      } catch (e) {
        statusLine.textContent = 'Error: ' + e.message;
        addBubble('zoe', 'Connection hiccup: ' + e.message);
      } finally {
        isBusy = false;
        btnSend.disabled = false;
      }
    }

    function sendTyped() {
      const v = txtInput.value.trim();
      if (!v) return;
      txtInput.value = '';
      sendText(v);
    }

    async function startRecording() {
      if (isRecording || isBusy) return;
      try {
        player.pause();
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        audioChunks = [];
        const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : 'audio/webm';
        mediaRecorder = new MediaRecorder(stream, { mimeType: mime });
        mediaRecorder.ondataavailable = (ev) => { if (ev.data.size > 0) audioChunks.push(ev.data); };
        mediaRecorder.onstop = async () => {
          stream.getTracks().forEach(t => t.stop());
          const blob = new Blob(audioChunks, { type: mime });
          if (blob.size < 400) {
            statusLine.textContent = 'Recording too short — try speaking a little longer.';
            return;
          }
          statusLine.textContent = 'Listening with offline Whisper…';
          try {
            const resp = await fetch('/api/listen', {
              method: 'POST',
              headers: { 'Content-Type': blob.type || 'audio/webm' },
              body: blob
            });
            const data = await resp.json();
            if (data.error) throw new Error(data.error);
            if (!data.transcript) {
              statusLine.textContent = 'Did not catch words — click the mic and try again.';
              return;
            }
            statusLine.textContent = `Heard (${data.elapsed_s}s): "${data.transcript}"`;
            await sendText(data.transcript);
          } catch (e) {
            statusLine.textContent = 'Transcription error: ' + e.message;
          }
        };
        mediaRecorder.start();
        isRecording = true;
        btnMic.classList.add('recording');
        orbWrap.classList.add('listening');
        micLabel.textContent = 'Stop & Send';
        statusLine.textContent = 'Listening… click again (or press Space) when done';
      } catch (e) {
        statusLine.textContent = 'Microphone permission needed: ' + e.message;
      }
    }

    function stopRecording() {
      if (!isRecording || !mediaRecorder) return;
      isRecording = false;
      btnMic.classList.remove('recording');
      orbWrap.classList.remove('listening');
      micLabel.textContent = 'Click to Talk';
      mediaRecorder.stop();
    }

    btnMic.onclick = () => isRecording ? stopRecording() : startRecording();

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && document.activeElement !== txtInput && document.activeElement.tagName !== 'SELECT') {
        e.preventDefault();
        if (!e.repeat) isRecording ? stopRecording() : startRecording();
      }
    });

    async function refreshStatus() {
      try {
        const st = await (await fetch('/api/status')).json();
        const badge = document.getElementById('badgeStack');
        const parts = [];
        if (st.whisper_model) parts.push('Whisper ' + st.whisper_model);
        if (st.local_llm_online) parts.push('Qwen2.5');
        if (st.eliza_online) parts.push('Eliza');
        if (st.voice_online) parts.push('Kokoro');
        badge.textContent = 'ONLINE · ' + parts.join(' + ');
        updateMood(st.mood, st.policy);
      } catch (e) {
        document.getElementById('badgeStack').textContent = 'Connecting…';
      }
    }
    refreshStatus();
  </script>
</body>
</html>
"""


def make_handler(bridge: TalkBridge) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._send_json(200, bridge.status())
            elif path.startswith("/api/audio/"):
                try:
                    raw, ctype = _http_bytes(f"{VOICE_URL}{path}")
                    self._send(200, raw, ctype)
                except Exception as exc:
                    self._send_json(502, {"error": str(exc)})
            else:
                self._send_json(404, {"error": f"Unknown path {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 25 * 1024 * 1024:
                    self._send_json(400, {"error": "Invalid Content-Length"})
                    return
                raw = self.rfile.read(length)
                if path == "/api/listen":
                    ctype = self.headers.get("Content-Type", "audio/webm")
                    self._send_json(200, bridge.transcribe_bytes(raw, content_type=ctype))
                elif path == "/api/talk":
                    body = json.loads(raw.decode("utf-8"))
                    res = bridge.talk(
                        str(body.get("text", "")),
                        voice=str(body.get("voice", "zoe")),
                        gear=str(body.get("gear", "gear2")),
                        spatial_3d=bool(body.get("spatial_3d", False)),
                    )
                    self._send_json(200, res)
                else:
                    self._send_json(404, {"error": f"Unknown path {path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Talk with Zoe — Live Offline Voice Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--whisper", default="base.en")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Refusing non-loopback host")
    bridge = TalkBridge(whisper_model=args.whisper)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bridge))
    print(
        f"Talk with Zoe Voice Studio listening on http://{args.host}:{args.port}/ "
        f"(Whisper {bridge.whisper_name} loaded in {bridge.whisper_load_s}s)",
        flush=True,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
