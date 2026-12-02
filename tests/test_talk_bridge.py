"""Unit tests for zoe_talk_bridge.py and zoe_video_call.py Frontier Zoe full-access integration."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

import zoe_talk_bridge as ztb
import zoe_video_call as zvc
from zoe_voice import paths as zv_paths


class _FakeWhisper:
    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs

    def transcribe(self, *args, **kwargs):
        return [], SimpleNamespace(duration=0.0)


@pytest.fixture
def talk_bridge(monkeypatch):
    monkeypatch.setattr(ztb, "WhisperModel", _FakeWhisper)
    return ztb.TalkBridge(whisper_model="base.en")


def test_find_agy_bin_prefers_agy_real_and_zoe_agy_bin(monkeypatch, tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    local_bin = tmp_path / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    local_bin.mkdir(parents=True)

    shadow_agy = bin_dir / "agy"
    shadow_agy.write_text("#!/bin/sh\necho local_qwen\n", encoding="utf-8")
    shadow_agy.chmod(0o755)

    real_agy = local_bin / "agy.real"
    real_agy.write_text("#!/bin/sh\necho real\n", encoding="utf-8")
    real_agy.chmod(0o755)

    monkeypatch.delenv("ZOE_AGY_BIN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{bin_dir}:{local_bin}")

    # Prefers agy.real over shadowed ~/bin/agy even if ~/bin is first in PATH
    assert ztb._find_agy_bin() == str(real_agy)

    # Non-executable ZOE_AGY_BIN is skipped in favor of valid agy.real
    bad_custom = tmp_path / "non_exec_agy"
    bad_custom.write_text("#!/bin/sh\n", encoding="utf-8")
    bad_custom.chmod(0o644)
    monkeypatch.setenv("ZOE_AGY_BIN", str(bad_custom))
    assert ztb._find_agy_bin() == str(real_agy)

    # Valid executable ZOE_AGY_BIN takes top priority
    good_custom = tmp_path / "custom_agy"
    good_custom.write_text("#!/bin/sh\n", encoding="utf-8")
    good_custom.chmod(0o755)
    monkeypatch.setenv("ZOE_AGY_BIN", str(good_custom))
    assert ztb._find_agy_bin() == str(good_custom)


def test_build_frontier_env_strips_antigravity_and_injects_gui_and_path(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    rt = tmp_path / "run_user"
    home.mkdir()
    rt.mkdir()
    (rt / "bus").write_text("", encoding="utf-8")
    (rt / "wayland-0").write_text("", encoding="utf-8")

    old_auth = rt / ".mutter-Xwaylandauth.OLD"
    new_auth = rt / ".mutter-Xwaylandauth.NEW"
    old_auth.write_text("old", encoding="utf-8")
    new_auth.write_text("new", encoding="utf-8")
    os.utime(old_auth, (1000, 1000))
    os.utime(new_auth, (2000, 2000))

    local_bin = home / ".local" / "bin"
    user_bin = home / "bin"
    sec_bin = home / "security-tools" / "bin"
    nvm_old = home / ".nvm" / "versions" / "node" / "v20.0.0" / "bin"
    nvm_new = home / ".nvm" / "versions" / "node" / "v24.16.0" / "bin"
    for d in (local_bin, user_bin, sec_bin, nvm_old, nvm_new):
        d.mkdir(parents=True)
    os.utime(nvm_old, (1000, 1000))
    os.utime(nvm_new, (2000, 2000))

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(rt))
    monkeypatch.setenv("ANTIGRAVITY_AGENT", "1")
    monkeypatch.setenv("ANTIGRAVITY_TRACE", "abc")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "")
    monkeypatch.setenv("WAYLAND_DISPLAY", "")
    monkeypatch.delenv("XAUTHORITY", raising=False)
    monkeypatch.setenv("DISPLAY", "")
    monkeypatch.setenv("PATH", f"{user_bin}:/usr/bin")

    env = ztb._build_frontier_env()

    assert not any(k.startswith("ANTIGRAVITY_") for k in env)
    assert env["XDG_RUNTIME_DIR"] == str(rt)
    assert env["DBUS_SESSION_BUS_ADDRESS"] == f"unix:path={rt}/bus"
    assert env["WAYLAND_DISPLAY"] == "wayland-0"
    assert env["XAUTHORITY"] == str(new_auth)
    assert env["DISPLAY"].startswith(":")

    path_parts = env["PATH"].split(os.pathsep)
    assert path_parts[:4] == [str(local_bin), str(user_bin), str(sec_bin), str(nvm_new)]
    assert path_parts.count(str(user_bin)) == 1
    assert "/usr/bin" in path_parts


def test_ask_frontier_zoe_flags_cwd_timeout_and_prompt(monkeypatch, talk_bridge: ztb.TalkBridge) -> None:
    monkeypatch.delenv("ZOE_FRONTIER_MODEL", raising=False)
    monkeypatch.delenv("ZOE_FRONTIER_EFFORT", raising=False)
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="Checked home directory successfully.\u2014Ready.", stderr="")

    monkeypatch.setattr(ztb, "_find_agy_bin", lambda: "/home/cowboy/.local/bin/agy.real")
    monkeypatch.setattr(ztb, "_build_frontier_env", lambda: {"PATH": "/usr/bin", "DISPLAY": ":0"})
    monkeypatch.setattr(ztb.subprocess, "run", fake_run)

    reply = talk_bridge._ask_frontier_zoe("List files in my home folder")

    assert reply == "Checked home directory successfully. - Ready."
    cmd = captured["cmd"]
    kwargs = captured["kwargs"]

    assert cmd[0] == "/home/cowboy/.local/bin/agy.real"
    assert "--dangerously-skip-permissions" in cmd
    assert "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "auto"
    assert "--add-dir" in cmd and cmd[cmd.index("--add-dir") + 1] == str(Path.home())
    assert "--print-timeout" in cmd and cmd[cmd.index("--print-timeout") + 1] == "0"
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == ztb.DEFAULT_FRONTIER_MODEL
    assert "--effort" not in cmd
    assert "--disable-slash-commands" not in cmd

    prompt = cmd[cmd.index("-p") + 1]
    assert "Do not call any tools" not in prompt
    assert "read and write files" in prompt
    assert "shell commands" in prompt
    assert "sentience_claimed=False" in prompt
    assert "zoe_clone_claimed=False" in prompt
    assert "clinical_action_authorized=False" in prompt

    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["cwd"] == str(Path.home())
    assert kwargs["timeout"] >= 180
    assert kwargs["env"] == {"PATH": "/usr/bin", "DISPLAY": ":0"}


def test_frontier_model_and_effort_conflict_avoidance(monkeypatch, talk_bridge: ztb.TalkBridge) -> None:
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    monkeypatch.setattr(ztb, "_find_agy_bin", lambda: "/home/cowboy/.local/bin/agy.real")
    monkeypatch.setattr(ztb, "_build_frontier_env", lambda: {"PATH": "/usr/bin"})
    monkeypatch.setattr(ztb.subprocess, "run", fake_run)

    # 1. Effort-suffixed model override omits --effort even when ZOE_FRONTIER_EFFORT is set
    monkeypatch.setenv("ZOE_FRONTIER_MODEL", "gemini-4-neon-high")
    monkeypatch.setenv("ZOE_FRONTIER_EFFORT", "low")
    assert talk_bridge._ask_frontier_zoe("case 1") == "OK"
    cmd1 = captured_cmds[-1]
    assert "--model" in cmd1 and cmd1[cmd1.index("--model") + 1] == "gemini-4-neon-high"
    assert "--effort" not in cmd1

    # 2. Unsuffixed model (e.g. gemini-pro-orchestrator*) also omits --effort even when ZOE_FRONTIER_EFFORT is set
    monkeypatch.setenv("ZOE_FRONTIER_MODEL", "gemini-pro-orchestrator")
    monkeypatch.setenv("ZOE_FRONTIER_EFFORT", "high")
    assert talk_bridge._ask_frontier_zoe("case 2") == "OK"
    cmd2 = captured_cmds[-1]
    assert "--model" in cmd2 and cmd2[cmd2.index("--model") + 1] == "gemini-pro-orchestrator"
    assert "--effort" not in cmd2

    # 2b. Unsuffixed model with ZOE_FRONTIER_EFFORT unset also omits default --effort
    monkeypatch.setenv("ZOE_FRONTIER_MODEL", "gemini-pro-orchestrator")
    monkeypatch.delenv("ZOE_FRONTIER_EFFORT", raising=False)
    assert talk_bridge._ask_frontier_zoe("case 2b") == "OK"
    cmd2b = captured_cmds[-1]
    assert "--model" in cmd2b and cmd2b[cmd2b.index("--model") + 1] == "gemini-pro-orchestrator"
    assert "--effort" not in cmd2b

    # 3. Empty model override omits --model and passes --effort
    monkeypatch.setenv("ZOE_FRONTIER_MODEL", "")
    monkeypatch.setenv("ZOE_FRONTIER_EFFORT", "low")
    assert talk_bridge._ask_frontier_zoe("case 3") == "OK"
    cmd3 = captured_cmds[-1]
    assert "--model" not in cmd3
    assert "--effort" in cmd3 and cmd3[cmd3.index("--effort") + 1] == "low"

    # 4. Effort-only env override (ZOE_FRONTIER_MODEL unset) omits default suffixed model and passes --effort
    monkeypatch.delenv("ZOE_FRONTIER_MODEL", raising=False)
    monkeypatch.setenv("ZOE_FRONTIER_EFFORT", "high")
    assert talk_bridge._ask_frontier_zoe("case 4") == "OK"
    cmd4 = captured_cmds[-1]
    assert "--model" not in cmd4
    assert "--effort" in cmd4 and cmd4[cmd4.index("--effort") + 1] == "high"


def test_ask_frontier_zoe_logs_stderr_and_fallback_on_failure(monkeypatch, capsys, talk_bridge: ztb.TalkBridge) -> None:
    monkeypatch.setattr(ztb, "_find_agy_bin", lambda: "/home/cowboy/.local/bin/agy.real")

    def fake_run_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom permission trace")

    monkeypatch.setattr(ztb.subprocess, "run", fake_run_fail)
    assert talk_bridge._ask_frontier_zoe("hello") is None
    err_out = capsys.readouterr().err
    assert "boom permission trace" in err_out
    assert talk_bridge.last_frontier_error and "agy exited 2" in talk_bridge.last_frontier_error

    def fake_run_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout=180, stderr="slow mcp")

    monkeypatch.setattr(ztb.subprocess, "run", fake_run_timeout)

    def fake_http_json(url: str, payload=None, timeout: float = 45.0):
        if url.endswith("/api/mood"):
            return {"policy": "speak", "mood": {"warmth": 80}}
        if url.endswith("/api/chat"):
            return {"reply": "Gear 2 fallback reply.", "mode": "eliza_qwen", "gear_used": "gear2"}
        if url.endswith("/api/perform"):
            return {"voice": "zoe", "audio_url": "/api/audio/fallback.wav", "policy": "speak"}
        return {}

    monkeypatch.setattr(ztb, "_http_json", fake_http_json)
    res = talk_bridge.talk("hello", gear="frontier")
    err_out2 = capsys.readouterr().err
    assert "timed out" in err_out2
    assert res["ok"] is True
    assert res["error"] is None
    assert res["frontier_error"] and "timed out" in res["frontier_error"]
    assert res["gear_used"] == "gear2"
    assert res["reply"] == "Gear 2 fallback reply."
    assert res["spoken_text"] == "Gear 2 fallback reply."
    assert res["spoken_reply"] == "Gear 2 fallback reply."


def test_http_status_and_talk_contract(monkeypatch, talk_bridge: ztb.TalkBridge) -> None:
    monkeypatch.setattr(ztb, "_find_agy_bin", lambda: "/home/cowboy/.local/bin/agy.real")
    monkeypatch.setattr(
        talk_bridge,
        "_ask_frontier_zoe",
        lambda msg: f"Executed action for: {msg}",
    )

    def fake_http_json(url: str, payload=None, timeout: float = 45.0):
        if url.endswith("/api/status"):
            return {"ok": True, "mood": {"warmth": 82}, "policy": "speak", "voices": ["zoe"]}
        if url.endswith("/v1/models"):
            return {"data": [{"id": "qwen2.5"}]}
        if url.endswith("/api/mood"):
            return {"policy": "speak", "mood": {"warmth": 82}}
        if url.endswith("/api/perform"):
            return {"voice": "zoe", "audio_url": "/api/audio/test.wav", "policy": "speak", "mood": {"warmth": 82}}
        return {}

    monkeypatch.setattr(ztb, "_http_json", fake_http_json)

    srv = ztb.ThreadingHTTPServer(("127.0.0.1", 0), ztb.make_handler(talk_bridge))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/api/status", timeout=5.0) as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
        assert st["ok"] is True
        assert st["frontier_online"] is True
        assert st["frontier_tools_enabled"] is True
        assert st["frontier_cwd"] == str(Path.home())
        assert st["honest_identity"]["sentience_claimed"] is False
        assert st["honest_identity"]["zoe_clone_claimed"] is False
        assert st["honest_identity"]["clinical_action_authorized"] is False
        assert st["honest_identity"]["external_actions_enabled"] is True

        req = urllib.request.Request(
            f"{base}/api/talk",
            data=json.dumps({"text": "check home", "gear": "frontier"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            talk_res = json.loads(resp.read().decode("utf-8"))
        assert talk_res["ok"] is True
        assert talk_res["gear_used"] == "frontier"
        assert talk_res["reply"] == "Executed action for: check home"
        assert talk_res["spoken_text"] == "Executed action for: check home"
        assert talk_res["spoken_reply"] == "Executed action for: check home"
        assert talk_res["error"] is None
        assert talk_res["frontier_error"] is None
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_video_call_frontier_mode_and_fast_call_compat(monkeypatch) -> None:
    coord = zvc.VideoCallCoordinator()
    calls: list[tuple[str, dict | None, float]] = []

    def fake_http_json(url: str, payload=None, timeout: float = 45.0):
        calls.append((url, payload, timeout))
        if url.endswith("/api/status"):
            return {"ok": True, "mood": {"warmth": 80}, "policy": "speak"}
        if url.endswith("/v1/models"):
            return {"data": []}
        if url.endswith("/api/mood"):
            return {"policy": "speak", "mood": {"warmth": 80}}
        if url == f"{zvc.BRIDGE_URL}/api/talk":
            return {
                "reply": "Checked monorepo cleanly.",
                "spoken_reply": "Checked monorepo cleanly.",
                "mode": "frontier (gemini-4-carbon-low)",
                "voice": "zoe",
                "audio_url": "/api/audio/vc1.wav",
                "policy": "speak",
                "mood": {"warmth": 80},
                "timing": {"think_s": 0.2, "speak_s": 0.1},
            }
        if url == f"{zvc.LLM_URL}/v1/chat/completions":
            return {"choices": [{"message": {"content": "Hi Nick, fast call reply!"}}]}
        if url == f"{zvc.VOICE_URL}/api/perform":
            return {"voice": "zoe", "audio_url": "/api/audio/vc2.wav", "policy": "speak"}
        return {}

    monkeypatch.setattr(zvc, "_http_json", fake_http_json)

    st = coord.status()
    assert st["frontier_available"] is True
    assert st["honest_identity"]["external_actions_enabled"] is True

    # Frontier mode must NOT be hijacked by _RESEARCH_HINT_RE ("monorepo", "library")
    f_res = coord.turn("check monorepo library", mode="frontier")
    assert f_res["reply"] == "Checked monorepo cleanly."
    assert f_res["spoken_reply"] == "Checked monorepo cleanly."
    assert f_res["engine"].startswith("frontier:")
    bridge_calls = [c for c in calls if c[0] == f"{zvc.BRIDGE_URL}/api/talk"]
    assert len(bridge_calls) == 1
    assert bridge_calls[0][1]["gear"] == "frontier"
    assert bridge_calls[0][2] >= 200.0

    # fast_call preserves existing :8080 + :8766 behavior
    calls.clear()
    fc_res = coord.turn("hello Zoe", mode="fast_call")
    assert fc_res["reply"] == "Hi Nick, fast call reply!"
    assert fc_res["engine"] == "local_qwen_call"
    assert any(c[0] == f"{zvc.LLM_URL}/v1/chat/completions" for c in calls)


def test_protected_dirs_intact() -> None:
    expected = Path.home() / "Downloads" / "Amanda_Askell_Audio"
    assert expected in zv_paths.PROTECTED_DIRS
