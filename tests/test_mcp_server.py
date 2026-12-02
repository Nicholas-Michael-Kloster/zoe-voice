"""Stdlib unittest integration & unit tests for zoe-voice M3 MCP server."""
from __future__ import annotations

import io
import json
import os
import select
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import mido
import numpy as np
import soundfile as sf

from zoe_voice import cymatics, mcp_server
from zoe_voice.paths import KOKORO_MODEL, KOKORO_VOICES, PROTECTED_DIRS

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TOOLS = {
    "zoe_voice_status",
    "zoe_voice_get_mood",
    "zoe_voice_set_mood",
    "zoe_voice_appraise",
    "zoe_voice_speak",
    "zoe_voice_trigger_vocal",
    "zoe_voice_sing",
    "zoe_voice_cymatics",
    "zoe_voice_anatomy_xray",
    "zoe_voice_render_midi",
    "zoe_voice_export_midi",
    "zoe_voice_atari_convert",
    "zoe_voice_consent_status",
}
EXPECTED_HONEST_IDENTITY = {
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "impersonates_person": False,
}


def _make_isolated_zoe_home(base: Path) -> Path:
    home = base / "zoe_home"
    (home / "voices").mkdir(parents=True, exist_ok=True)
    (home / "samples").mkdir(parents=True, exist_ok=True)
    (home / "demos").mkdir(parents=True, exist_ok=True)
    for dname in ("models", "consent"):
        src = REPO_ROOT / dname
        dst = home / dname
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
    return home


class _StdioMcpHarness:
    """Line-delimited JSON-RPC 2.0 subprocess client using stdlib only."""

    def __init__(
        self,
        zoe_home: Path,
        env_extra: dict[str, str] | None = None,
        cmd: list[str] | None = None,
    ) -> None:
        env = os.environ.copy()
        env["ZOE_VOICE_HOME"] = str(zoe_home)
        env["PYTHONPATH"] = str(REPO_ROOT)
        if env_extra:
            env.update(env_extra)
        self.proc = subprocess.Popen(
            cmd or [sys.executable, "-u", "-m", "zoe_voice.mcp_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            cwd=str(REPO_ROOT),
            env=env,
        )
        self._buf = bytearray()
        self._next_id = 1
        self._closed: tuple[int, str] | None = None

    def send_raw(self, raw_line: str) -> None:
        assert self.proc.stdin is not None
        if not raw_line.endswith("\n"):
            raw_line += "\n"
        self.proc.stdin.write(raw_line.encode("utf-8"))
        self.proc.stdin.flush()

    def read_line(self, timeout: float = 15.0) -> str | None:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        while True:
            idx = self._buf.find(b"\n")
            if idx != -1:
                line = bytes(self._buf[:idx]).decode("utf-8")
                del self._buf[: idx + 1]
                return line
            ready, _, _ = select.select([fd], [], [], timeout)
            if not ready:
                return None
            chunk = os.read(fd, 4096)
            if not chunk:
                return None
            self._buf.extend(chunk)

    def request(
        self,
        method: str,
        params: Any = None,
        req_id: Any = None,
    ) -> dict[str, Any]:
        if req_id is None:
            req_id = self._next_id
            self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self.send_raw(json.dumps(payload))
        line = self.read_line()
        assert line is not None, f"No response for {method!r}"
        return json.loads(line)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.send_raw(json.dumps(payload))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if "error" in resp:
            raise AssertionError(f"Unexpected JSON-RPC error for {name}: {resp['error']}")
        return resp["result"]

    def close(self) -> tuple[int, str]:
        if self._closed is not None:
            return self._closed
        assert self.proc.stdin is not None
        assert self.proc.stderr is not None
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
        rc = self.proc.wait(timeout=10)
        stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace")
        if self.proc.stdout and not self.proc.stdout.closed:
            self.proc.stdout.close()
        if not self.proc.stderr.closed:
            self.proc.stderr.close()
        self._closed = (rc, stderr_txt)
        return self._closed


class TestMcpConfig(unittest.TestCase):
    def test_mcp_config_example_schema(self) -> None:
        cfg_path = REPO_ROOT / "mcp_config.example.json"
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        servers = data.get("mcpServers")
        self.assertIsInstance(servers, dict)
        self.assertIn("zoe-voice", servers)
        srv = servers["zoe-voice"]
        self.assertEqual(srv["command"], "/home/cowboy/zoe-voice/.venv/bin/python")
        self.assertEqual(srv["args"], ["-u", "-m", "zoe_voice.mcp_server"])
        self.assertIsInstance(srv["env"], dict)
        self.assertEqual(srv["env"].get("PYTHONPATH"), str(REPO_ROOT))


class TestMcpServerStdio(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.zoe_home = _make_isolated_zoe_home(self.tmp_dir)
        self.client = _StdioMcpHarness(self.zoe_home)

    def tearDown(self) -> None:
        self.client.close()
        self._tmp.cleanup()

    def _assert_ok_tool(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        res = self.client.call_tool(name, args)
        self.assertIs(res.get("isError"), False, f"{name} returned error: {res}")
        content = res.get("content")
        self.assertIsInstance(content, list)
        self.assertGreaterEqual(len(content), 1)
        self.assertEqual(content[0].get("type"), "text")
        self.assertTrue(content[0].get("text", "").strip())
        sc = res.get("structuredContent")
        self.assertIsInstance(sc, dict)
        self.assertEqual(sc.get("honest_identity"), EXPECTED_HONEST_IDENTITY)
        return sc

    def _assert_valid_wav(self, path: Path, min_dur_s: float = 0.05) -> None:
        self.assertTrue(path.is_file(), f"Missing WAV: {path}")
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        self.assertGreater(sr, 0)
        self.assertGreater(data.shape[0], 0)
        self.assertTrue(np.all(np.isfinite(data)))
        self.assertGreaterEqual(data.shape[0] / sr, min_dur_s)
        self.assertGreater(float(np.max(np.abs(data))), 1e-4)

    def test_lifecycle_notifications_errors_and_id_zero(self) -> None:
        init = self.client.request(
            "initialize",
            {"protocolVersion": "2024-11-05", "clientInfo": {"name": "unittest", "version": "1.0"}},
            req_id=0,
        )
        self.assertEqual(init["id"], 0)
        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")
        self.assertIn("tools", init["result"]["capabilities"])
        self.assertEqual(init["result"]["serverInfo"]["name"], "zoe-voice")

        # Notification emits zero bytes; next ping matches its own id
        self.client.notify("notifications/initialized", {})
        self.client.send_raw("")  # blank lines ignored cleanly
        pong = self.client.request("ping", {}, req_id=101)
        self.assertEqual(pong["id"], 101)
        self.assertEqual(pong["result"], {})

        listed = self.client.request("tools/list", {}, req_id=102)["result"]
        tools = listed["tools"]
        names = {t["name"] for t in tools}
        self.assertEqual(names, EXPECTED_TOOLS)
        for t in tools:
            self.assertIsInstance(t["description"], str)
            self.assertTrue(t["description"].strip())
            self.assertIsInstance(t["inputSchema"], dict)

        # JSON-RPC errors
        self.client.send_raw("{bad json")
        r_parse = json.loads(self.client.read_line() or "")
        self.assertEqual(r_parse["error"]["code"], -32700)

        self.client.send_raw("[1, 2, 3]")
        r_arr = json.loads(self.client.read_line() or "")
        self.assertEqual(r_arr["error"]["code"], -32600)

        self.client.send_raw(json.dumps({"jsonrpc": "2.0", "id": 103, "method": 42}))
        r_bad_method = json.loads(self.client.read_line() or "")
        self.assertEqual(r_bad_method["id"], 103)
        self.assertEqual(r_bad_method["error"]["code"], -32600)

        r_unk_method = self.client.request("no/such/method", {}, req_id=104)
        self.assertEqual(r_unk_method["error"]["code"], -32601)

        r_bad_params = self.client.request("tools/call", ["bad"], req_id=105)
        self.assertEqual(r_bad_params["error"]["code"], -32602)

        r_bad_args = self.client.request(
            "tools/call",
            {"name": "zoe_voice_status", "arguments": ["bad"]},
            req_id=106,
        )
        self.assertEqual(r_bad_args["error"]["code"], -32602)

        r_unk_tool = self.client.request(
            "tools/call",
            {"name": "nonexistent_tool", "arguments": {}},
            req_id=107,
        )
        self.assertEqual(r_unk_tool["error"]["code"], -32602)

        rc, stderr_txt = self.client.close()
        self.assertEqual(rc, 0)
        self.assertIn("starting stdio MCP server", stderr_txt)

    def test_persistent_mood_escalation_clamping_and_voice_switch(self) -> None:
        mood0 = self._assert_ok_tool("zoe_voice_get_mood")
        self.assertIn("state", mood0)

        clamped = self._assert_ok_tool("zoe_voice_set_mood", {"excitement": 250, "irritation": -20})
        self.assertEqual(round(clamped["state"]["excitement"]), 127)
        self.assertEqual(round(clamped["state"]["irritation"]), 0)

        # Bool-as-int / NaN rejection must return isError=True + honest_identity
        bad_bool = self.client.call_tool("zoe_voice_set_mood", {"excitement": True})
        self.assertIs(bad_bool["isError"], True)
        self.assertEqual(bad_bool["structuredContent"]["honest_identity"], EXPECTED_HONEST_IDENTITY)

        self._assert_ok_tool("zoe_voice_set_mood", {"reset": True})

        # 4-step escalation: boundary -> terse -> silent -> speak
        r1 = self._assert_ok_tool("zoe_voice_appraise", {"user_text": "You are an idiot."})
        self.assertEqual(r1["policy"], "boundary")
        self.assertTrue(r1["reason"])

        r2 = self._assert_ok_tool("zoe_voice_appraise", {"user_text": "Shut up, you are useless."})
        self.assertEqual(r2["policy"], "terse")
        self.assertTrue(r2["reason"])

        r3 = self._assert_ok_tool("zoe_voice_appraise", {"user_text": "Nobody asked, moron."})
        self.assertEqual(r3["policy"], "silent")
        self.assertTrue(r3["reason"])

        r4 = self._assert_ok_tool("zoe_voice_appraise", {"user_text": "Sorry, my bad."})
        self.assertEqual(r4["policy"], "speak")

        self._assert_ok_tool("zoe_voice_set_mood", {"reset": True})

        # CC tag persistence across speak & voice switch (zoe-native -> zoe-body)
        w1 = self.tmp_dir / "speak_native.wav"
        sp1 = self._assert_ok_tool(
            "zoe_voice_speak",
            {
                "text": '[excitement=111 warmth=97] "Café resonance" — naïve test! [hmm 70]',
                "voice": "zoe-native",
                "out_wav": str(w1),
            },
        )
        self._assert_valid_wav(w1, min_dur_s=0.1)
        self.assertEqual(round(sp1["state"]["excitement"]), 111)
        self.assertEqual(round(sp1["state"]["warmth"]), 97)

        xray = self._assert_ok_tool("zoe_voice_anatomy_xray", {"text": "Tract check."})
        self.assertEqual(round(xray["state"]["excitement"]), 111)
        tel = xray["telemetry"]
        self.assertEqual(tel["n_tract"], 44)
        self.assertEqual(len(tel["diam_oral"][0]), 44)
        self.assertIn("formants_hz", tel)
        self.assertIn("snapshots", tel)

    def test_all_creative_vocal_sing_cymatics_and_midi_tools(self) -> None:
        status = self._assert_ok_tool("zoe_voice_status")
        self.assertIn("zoe-native", status["available_voices"])
        self.assertIn("zoe-body", status["available_voices"])

        # Vocal pad (channel 10)
        voc_wav = self.tmp_dir / "vocal_laugh.wav"
        voc = self._assert_ok_tool(
            "zoe_voice_trigger_vocal",
            {"vocal": "laugh", "velocity": 95, "out_wav": str(voc_wav)},
        )
        self.assertEqual(voc["midi_note"], 46)
        self.assertEqual(voc["channel"], 10)
        self._assert_valid_wav(voc_wav, min_dur_s=0.05)

        bad_voc = self.client.call_tool("zoe_voice_trigger_vocal", {"vocal": "airhorn"})
        self.assertIs(bad_voc["isError"], True)
        self.assertEqual(bad_voc["structuredContent"]["honest_identity"], EXPECTED_HONEST_IDENTITY)

        bad_vel = self.client.call_tool(
            "zoe_voice_trigger_vocal", {"vocal": "laugh", "velocity": True}
        )
        self.assertIs(bad_vel["isError"], True)

        # Singing (built-in + custom lyrics)
        sing_wav = self.tmp_dir / "sing_zoe.wav"
        sg = self._assert_ok_tool("zoe_voice_sing", {"song": "zoe", "out_wav": str(sing_wav)})
        self._assert_valid_wav(sing_wav, min_dur_s=0.2)
        self.assertGreater(sg["note_count"], 0)

        custom_wav = self.tmp_dir / "sing_custom.wav"
        self._assert_ok_tool(
            "zoe_voice_sing",
            {"song": "Sand ripples across the plate", "spatial_3d": False, "out_wav": str(custom_wav)},
        )
        self._assert_valid_wav(custom_wav, min_dur_s=0.2)

        # Cymatics + GEM 3-bitplane SHA-256 decode verification
        cym = self._assert_ok_tool(
            "zoe_voice_cymatics",
            {"phoneme": "IY", "f0_hz": 232.0, "grid_size": 64, "include_gem_raster": True},
        )
        self.assertEqual(len(cym["modes"]), 4)
        self.assertGreater(cym["kloster_a_tau"], 0)
        decoded = cymatics.decode_gem_3bitplane_raster(cym["gem_raster"])
        self.assertEqual(decoded.shape, (3, 64, 64))

        bad_phoneme = self.client.call_tool("zoe_voice_cymatics", {"phoneme": "INVALID_ZZ"})
        self.assertIs(bad_phoneme["isError"], True)

        # MIDI export -> Atari convert -> Render MIDI
        raw_mid = self.tmp_dir / "exp.mid"
        exp = self._assert_ok_tool(
            "zoe_voice_export_midi",
            {"score": "[excitement=102] Hello Atari! [sigh 80]", "out_midi": str(raw_mid)},
        )
        self.assertTrue(raw_mid.is_file())
        self.assertEqual(exp["format"], 1)

        atari_mid = self.tmp_dir / "atari.mid"
        conv = self._assert_ok_tool(
            "zoe_voice_atari_convert",
            {"in_path": str(raw_mid), "out_path": str(atari_mid), "tpb": 192},
        )
        self.assertEqual(conv["format"], 0)
        self.assertEqual(conv["tpb"], 192)
        mid_obj = mido.MidiFile(str(atari_mid))
        self.assertEqual(mid_obj.type, 0)
        self.assertEqual(mid_obj.ticks_per_beat, 192)

        ren_wav = self.tmp_dir / "rendered_midi.wav"
        self._assert_ok_tool(
            "zoe_voice_render_midi",
            {"midi_path": str(atari_mid), "out_wav": str(ren_wav), "voice": "zoe-native"},
        )
        self._assert_valid_wav(ren_wav, min_dur_s=0.1)

        # Bool-as-int rejection in MIDI tools
        bad_tpb_bool = self.client.call_tool(
            "zoe_voice_atari_convert",
            {"in_path": str(raw_mid), "out_path": str(self.tmp_dir / "bad.mid"), "tpb": True},
        )
        self.assertIs(bad_tpb_bool["isError"], True)

        bad_tpb_zero = self.client.call_tool(
            "zoe_voice_atari_convert",
            {"in_path": str(raw_mid), "out_path": str(self.tmp_dir / "bad0.mid"), "tpb": 0},
        )
        self.assertIs(bad_tpb_zero["isError"], True)

        missing_ren = self.client.call_tool(
            "zoe_voice_render_midi",
            {"midi_path": str(self.tmp_dir / "missing.mid")},
        )
        self.assertIs(missing_ren["isError"], True)

    def test_consent_and_protected_dirs_guardrails(self) -> None:
        cstatus = self._assert_ok_tool("zoe_voice_consent_status")
        self.assertTrue(cstatus["protected_audio_blocked"])
        self.assertIn("Amanda_Askell_Audio", json.dumps(cstatus))
        self.assertFalse(cstatus["reference_voices"]["actor"]["consented"])
        self.assertFalse(cstatus["reference_voices"]["self"]["consented"])

        for bad_voice in ("actor", "self"):
            res = self.client.call_tool(
                "zoe_voice_speak", {"text": "Blocked", "voice": bad_voice}
            )
            self.assertIs(res["isError"], True)
            self.assertEqual(res["structuredContent"]["honest_identity"], EXPECTED_HONEST_IDENTITY)
            self.assertIn("consent", res["structuredContent"]["error"].lower())

        prot_probe = str(PROTECTED_DIRS[0] / "never_touch.wav")
        r_atari = self.client.call_tool(
            "zoe_voice_atari_convert",
            {"in_path": prot_probe, "out_path": str(self.tmp_dir / "out.mid")},
        )
        self.assertIs(r_atari["isError"], True)
        self.assertEqual(r_atari["structuredContent"]["honest_identity"], EXPECTED_HONEST_IDENTITY)

        r_ren = self.client.call_tool("zoe_voice_render_midi", {"midi_path": prot_probe})
        self.assertIs(r_ren["isError"], True)

        r_spk = self.client.call_tool(
            "zoe_voice_speak", {"text": "Hi", "out_wav": prot_probe}
        )
        self.assertIs(r_spk["isError"], True)

        # Loop remains responsive after all errors
        alive = self._assert_ok_tool("zoe_voice_status")
        self.assertEqual(alive["honest_identity"], EXPECTED_HONEST_IDENTITY)

    def test_nan_infinity_and_jsonrpc_envelope_survive_stdio_loop(self) -> None:
        bad_lines = [
            '{"jsonrpc":"2.0","id":NaN,"method":"ping"}',
            '{"jsonrpc":"2.0","id":Infinity,"method":"ping"}',
            '{"jsonrpc":"2.0","id":-Infinity,"method":"ping"}',
            '{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"zoe_voice_set_mood","arguments":{"excitement":NaN}}}',
        ]
        for raw in bad_lines:
            self.client.send_raw(raw)
            resp = json.loads(self.client.read_line() or "")
            self.assertIsNone(resp["id"])
            self.assertEqual(resp["error"]["code"], -32700)

        self.client.send_raw('{"jsonrpc":"1.0","id":11,"method":"ping"}')
        r_v1 = json.loads(self.client.read_line() or "")
        self.assertEqual(r_v1["id"], 11)
        self.assertEqual(r_v1["error"]["code"], -32600)

        self.client.send_raw('{"id":12,"method":"ping"}')
        r_missing_v = json.loads(self.client.read_line() or "")
        self.assertEqual(r_missing_v["id"], 12)
        self.assertEqual(r_missing_v["error"]["code"], -32600)

        for bad_id in ("false", "[]", "{}"):
            self.client.send_raw(f'{{"jsonrpc":"2.0","id":{bad_id},"method":"ping"}}')
            r_bad_id = json.loads(self.client.read_line() or "")
            self.assertIsNone(r_bad_id["id"])
            self.assertEqual(r_bad_id["error"]["code"], -32600)

        r_str = self.client.request("ping", {}, req_id="str-id")
        self.assertEqual(r_str["id"], "str-id")
        self.assertEqual(r_str["result"], {})

        r_float = self.client.request("ping", {}, req_id=1.5)
        self.assertEqual(r_float["id"], 1.5)
        self.assertEqual(r_float["result"], {})

        rc, _ = self.client.close()
        self.assertEqual(rc, 0)

    def test_consent_record_evidence_protected_path_blocked_in_stdio(self) -> None:
        prot_target = PROTECTED_DIRS[0] / "fake_evidence.txt"
        cases = [
            ("abs.json", str(prot_target)),
            ("rel.json", os.path.relpath(prot_target, start=self.tmp_dir)),
            ("tilde.json", "~/Downloads/Amanda_Askell_Audio/fake_evidence.txt"),
        ]
        symlink_ev = self.tmp_dir / "link_evidence.txt"
        symlink_ev.symlink_to(prot_target)
        cases.append(("sym.json", symlink_ev.name))

        for fname, ev_val in cases:
            rec_path = self.tmp_dir / fname
            rec_path.write_text(
                json.dumps(
                    {
                        "speaker": "Test",
                        "relationship": "self",
                        "scope": ["tts_clone"],
                        "evidence": ev_val,
                        "reference_audio": [],
                    }
                ),
                encoding="utf-8",
            )
            res = self._assert_ok_tool(
                "zoe_voice_consent_status",
                {"record_path": str(rec_path)},
            )
            chk = res["record_check"]
            self.assertFalse(chk["consented"], f"Expected blocked for {fname}: {chk}")
            self.assertIn("protected", chk["reason"].lower())

    def test_sing_harmony_without_spatial_3d_preserves_harmony_mono(self) -> None:
        dry_wav = self.tmp_dir / "sing_vowels_dry.wav"
        harm_wav = self.tmp_dir / "sing_vowels_harmony.wav"

        dry_res = self._assert_ok_tool(
            "zoe_voice_sing",
            {
                "song": "vowels",
                "spatial_3d": False,
                "harmony": False,
                "seed": 0,
                "out_wav": str(dry_wav),
            },
        )
        harm_res = self._assert_ok_tool(
            "zoe_voice_sing",
            {
                "song": "vowels",
                "spatial_3d": False,
                "harmony": True,
                "seed": 0,
                "out_wav": str(harm_wav),
            },
        )
        self.assertEqual(dry_res["channels"], 1)
        self.assertEqual(harm_res["channels"], 1)

        dry_arr, dry_sr = sf.read(str(dry_wav), dtype="float32", always_2d=True)
        harm_arr, harm_sr = sf.read(str(harm_wav), dtype="float32", always_2d=True)
        self.assertEqual(dry_sr, harm_sr)
        self.assertEqual(dry_arr.shape[1], 1)
        self.assertEqual(harm_arr.shape[1], 1)
        self.assertTrue(np.all(np.isfinite(dry_arr)))
        self.assertTrue(np.all(np.isfinite(harm_arr)))

        n = min(dry_arr.shape[0], harm_arr.shape[0])
        self.assertGreater(n, 0)
        self.assertGreater(float(np.max(np.abs(harm_arr[:n] - dry_arr[:n]))), 1e-3)

    @unittest.skipUnless(
        KOKORO_MODEL.exists() and KOKORO_VOICES.exists(),
        "Kokoro ONNX models not present",
    )
    def test_kokoro_voices_clean_json_stdout_with_debug_logging(self) -> None:
        debug_client = _StdioMcpHarness(self.zoe_home, env_extra={"LOG_LEVEL": "DEBUG"})
        try:
            init = debug_client.request(
                "initialize",
                {"protocolVersion": "2024-11-05"},
                req_id=1,
            )
            self.assertEqual(init["id"], 1)

            zoe_wav = self.tmp_dir / "kokoro_zoe.wav"
            r1 = debug_client.call_tool(
                "zoe_voice_speak",
                {"text": "Hello from Kokoro Zoe.", "voice": "zoe", "out_wav": str(zoe_wav)},
            )
            self.assertIs(r1["isError"], False)
            self._assert_valid_wav(zoe_wav, min_dur_s=0.1)

            bella_wav = self.tmp_dir / "kokoro_af_bella.wav"
            r2 = debug_client.call_tool(
                "zoe_voice_speak",
                {"text": "Hello stock voice.", "voice": "stock:af_bella", "out_wav": str(bella_wav)},
            )
            self.assertIs(r2["isError"], False)
            self._assert_valid_wav(bella_wav, min_dur_s=0.1)

            pong = debug_client.request("ping", {}, req_id=99)
            self.assertEqual(pong["id"], 99)
            self.assertEqual(pong["result"], {})
            rc, _ = debug_client.close()
            self.assertEqual(rc, 0)
        finally:
            debug_client.close()

    def test_unpaired_utf16_surrogates_survive_stdio_loop(self) -> None:
        self.client.send_raw('{"jsonrpc":"2.0","id":"\\uD800","method":"ping"}')
        line1 = self.client.read_line()
        self.assertIsNotNone(line1)
        resp1 = json.loads(line1 or "")
        self.assertEqual(resp1["id"], "\ud800")
        self.assertEqual(resp1["result"], {})

        self.client.send_raw(
            '{"jsonrpc":"2.0","id":2,"method":"tools/call",'
            '"params":{"name":"zoe_voice_appraise","arguments":{"user_text":"hi \\uD800"}}}'
        )
        line2 = self.client.read_line()
        self.assertIsNotNone(line2)
        resp2 = json.loads(line2 or "")
        self.assertEqual(resp2["id"], 2)
        self.assertIs(resp2["result"]["isError"], False)
        self.assertEqual(resp2["result"]["structuredContent"]["user_text"], "hi \ud800")
        self.assertEqual(
            json.loads(resp2["result"]["content"][0]["text"])["user_text"],
            "hi \ud800",
        )

        surr_wav = self.tmp_dir / "surr.wav"
        self.client.send_raw(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "zoe_voice_speak",
                        "arguments": {
                            "text": "hi \ud800",
                            "voice": "zoe-native",
                            "out_wav": str(surr_wav),
                        },
                    },
                },
                ensure_ascii=True,
            )
        )
        line3 = self.client.read_line()
        self.assertIsNotNone(line3)
        resp3 = json.loads(line3 or "")
        self.assertEqual(resp3["id"], 3)
        self.assertIs(resp3["result"]["isError"], False)
        self._assert_valid_wav(surr_wav, min_dur_s=0.05)

        self.client.send_raw(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "zoe_voice_appraise",
                        "arguments": {"user_text": "Café — naïve"},
                    },
                },
                ensure_ascii=False,
            )
        )
        line4 = self.client.read_line()
        self.assertIsNotNone(line4)
        self.assertIn("Café — naïve", line4 or "")
        self.assertNotIn("\\u00e9", line4 or "")
        resp4 = json.loads(line4 or "")
        self.assertEqual(resp4["id"], 4)
        self.assertIs(resp4["result"]["isError"], False)

        pong = self.client.request("ping", {}, req_id=5)
        self.assertEqual(pong["id"], 5)
        self.assertEqual(pong["result"], {})
        rc, _ = self.client.close()
        self.assertEqual(rc, 0)


class TestMcpServerUnitResilience(unittest.TestCase):
    def test_handle_request_and_emit_serialization_resilience(self) -> None:
        sess = mcp_server.ZoeMcpSession()
        bad_id_resp = mcp_server.handle_request(
            {"jsonrpc": "2.0", "id": float("nan"), "method": "ping"},
            sess,
        )
        self.assertIsNotNone(bad_id_resp)
        assert bad_id_resp is not None
        self.assertIsNone(bad_id_resp["id"])
        self.assertEqual(bad_id_resp["error"]["code"], -32600)

        fake_stdin = io.StringIO(
            '{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            '{"jsonrpc":"2.0","id":2,"method":"ping"}\n'
        )
        fake_stdout = io.StringIO()
        real_handle = mcp_server.handle_request

        def _flaky_handle(req: dict[str, Any], s: mcp_server.ZoeMcpSession) -> dict[str, Any] | None:
            if req.get("id") == 1:
                return {"jsonrpc": "2.0", "id": 1, "result": {"bad": float("nan")}}
            return real_handle(req, s)

        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(sys, "stdout", fake_stdout),
            mock.patch.object(mcp_server, "handle_request", side_effect=_flaky_handle),
        ):
            rc = mcp_server.serve_stdio(sess)

        self.assertEqual(rc, 0)
        lines = [json.loads(line) for line in fake_stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[0]["error"]["code"], -32603)
        self.assertEqual(lines[1]["id"], 2)
        self.assertEqual(lines[1]["result"], {})

    def test_inspect_consent_slot_blocks_protected_evidence_before_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rec_path = tmp / "consent.json"
            rec_path.write_text(
                json.dumps(
                    {
                        "speaker": "Test",
                        "relationship": "self",
                        "scope": ["tts_clone"],
                        "evidence": str(PROTECTED_DIRS[0] / "fake_evidence.txt"),
                        "reference_audio": [],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch("zoe_voice.consent.verify") as mock_verify:
                res = mcp_server._inspect_consent_slot(rec_path, "tts_clone")
                mock_verify.assert_not_called()
            self.assertFalse(res["consented"])
            self.assertIn("protected", res["reason"].lower())

            with mock.patch("zoe_voice.consent.verify") as mock_verify2:
                res2 = mcp_server._inspect_consent_slot(
                    PROTECTED_DIRS[0] / "consent.json",
                    "tts_clone",
                )
                mock_verify2.assert_not_called()
            self.assertFalse(res2["consented"])
            self.assertIn("protected", res2["reason"].lower())

    def test_emit_surrogate_fallback_and_32603_surrogate_id(self) -> None:
        sess = mcp_server.ZoeMcpSession()
        raw_buf = io.BytesIO()
        strict_stdout = io.TextIOWrapper(
            raw_buf, encoding="utf-8", errors="strict", line_buffering=True
        )
        fake_stdin = io.StringIO(
            '{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            '{"jsonrpc":"2.0","id":"\\uD800","method":"ping"}\n'
            '{"jsonrpc":"2.0","id":3,"method":"ping"}\n'
        )
        real_handle = mcp_server.handle_request

        def _custom_handle(
            req: dict[str, Any], s: mcp_server.ZoeMcpSession
        ) -> dict[str, Any] | None:
            if req.get("id") == 1:
                return {"jsonrpc": "2.0", "id": 1, "result": {"text": "Café"}}
            if req.get("id") == "\ud800":
                return {"jsonrpc": "2.0", "id": "\ud800", "result": {"bad": float("nan")}}
            return real_handle(req, s)

        with (
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(sys, "stdout", strict_stdout),
            mock.patch.object(mcp_server, "handle_request", side_effect=_custom_handle),
        ):
            rc = mcp_server.serve_stdio(sess)

        strict_stdout.flush()
        raw_bytes = raw_buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn(b"Caf\xc3\xa9", raw_bytes)
        lines = [
            json.loads(line)
            for line in raw_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0]["id"], 1)
        self.assertEqual(lines[0]["result"]["text"], "Café")
        self.assertEqual(lines[1]["id"], "\ud800")
        self.assertEqual(lines[1]["error"]["code"], -32603)
        self.assertEqual(lines[2]["id"], 3)
        self.assertEqual(lines[2]["result"], {})

    def test_speak_reference_voice_blocks_protected_evidence_before_verify(self) -> None:
        from zoe_voice import voices as zv_voices

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            voices_dir = tmp / "voices"
            for slot, spec_extra, ev_val in (
                (
                    "crafted_default_dir",
                    {},
                    str(PROTECTED_DIRS[0] / "fake_evidence.txt"),
                ),
                (
                    "crafted_custom_dir",
                    {"dir": "custom_ref_dir"},
                    "~/Downloads/Amanda_Askell_Audio/fake_evidence.txt",
                ),
                (
                    "crafted_ws_tilde",
                    {"dir": "ws_ref_dir"},
                    " ~/Downloads/Amanda_Askell_Audio/fake_evidence.txt",
                ),
            ):
                dir_name = spec_extra.get("dir", slot)
                slot_dir = voices_dir / dir_name
                slot_dir.mkdir(parents=True, exist_ok=True)
                (voices_dir / f"{slot}.json").write_text(
                    json.dumps(
                        {
                            "backend": "reference",
                            "engine_cmd": "echo should_never_run",
                            **spec_extra,
                        }
                    ),
                    encoding="utf-8",
                )
                (slot_dir / "consent.json").write_text(
                    json.dumps(
                        {
                            "speaker": "Crafted",
                            "relationship": "self",
                            "granted_by": "Crafted",
                            "date": "2026-01-01",
                            "scope": ["tts_clone"],
                            "evidence": ev_val,
                            "reference_audio": [],
                        }
                    ),
                    encoding="utf-8",
                )

                sess = mcp_server.ZoeMcpSession()
                with (
                    mock.patch.object(mcp_server, "VOICES_DIR", voices_dir),
                    mock.patch.object(zv_voices, "VOICES_DIR", voices_dir),
                    mock.patch("zoe_voice.consent.verify") as mock_verify,
                ):
                    resp = mcp_server.handle_request(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "tools/call",
                            "params": {
                                "name": "zoe_voice_speak",
                                "arguments": {
                                    "text": "Should be blocked",
                                    "voice": slot,
                                    "out_wav": str(tmp / f"{slot}.wav"),
                                },
                            },
                        },
                        sess,
                    )
                    mock_verify.assert_not_called()

                self.assertIsNotNone(resp)
                assert resp is not None
                result = resp["result"]
                self.assertIs(result["isError"], True)
                sc = result["structuredContent"]
                self.assertIn("protected", sc["error"].lower())
                self.assertEqual(sc["honest_identity"], EXPECTED_HONEST_IDENTITY)
                self.assertNotIn(slot, sess._zoes)

    def test_terse_nonsay_and_cc_only_write_nonempty_wavs(self) -> None:
        import wave

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            zoe_home = _make_isolated_zoe_home(tmp)
            client = _StdioMcpHarness(zoe_home)
            try:
                # [cc]-only score produces non-empty WAV (nframes >= 1)
                cc_wav = tmp / "cc_only.wav"
                r_cc = client.call_tool(
                    "zoe_voice_speak",
                    {"text": "[excitement=110]", "voice": "zoe-native", "out_wav": str(cc_wav)},
                )
                self.assertIs(r_cc["isError"], False)
                with wave.open(str(cc_wav), "rb") as wf:
                    self.assertGreaterEqual(wf.getnframes(), 1)

                # Escalate to terse policy, then speak non-Say scores (mono & spatial_3d)
                client.call_tool("zoe_voice_appraise", {"user_text": "you are stupid"})
                terse_mono = tmp / "terse_sing_mono.wav"
                r_tm = client.call_tool(
                    "zoe_voice_speak",
                    {
                        "text": "[sing note=64 beats=1.0 hello]",
                        "user_text": "you are useless",
                        "spatial_3d": False,
                        "out_wav": str(terse_mono),
                    },
                )
                self.assertIs(r_tm["isError"], False)
                self.assertEqual(r_tm["structuredContent"]["policy"], "terse")
                with wave.open(str(terse_mono), "rb") as wf:
                    self.assertGreaterEqual(wf.getnframes(), 1)

                terse_3d = tmp / "terse_laugh_3d.wav"
                r_t3 = client.call_tool(
                    "zoe_voice_speak",
                    {
                        "text": "[laugh 90]",
                        "user_text": "stop talking",
                        "spatial_3d": True,
                        "out_wav": str(terse_3d),
                    },
                )
                self.assertIs(r_t3["isError"], False)
                self.assertEqual(r_t3["structuredContent"]["policy"], "terse")
                with wave.open(str(terse_3d), "rb") as wf:
                    self.assertGreaterEqual(wf.getnframes(), 1)
                    self.assertEqual(wf.getnchannels(), 2)
            finally:
                client.close()

    def test_cli_bare_mcp_entrypoint_initialize_and_exit_zero(self) -> None:
        cli_bin = Path(sys.executable).parent / "zoe-voice"
        cmds: list[list[str]] = [[sys.executable, "-m", "zoe_voice.cli", "mcp"]]
        if cli_bin.exists():
            cmds.insert(0, [str(cli_bin), "mcp"])

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for idx, cmd in enumerate(cmds):
                with self.subTest(cmd=cmd):
                    home = _make_isolated_zoe_home(base / f"cli_mcp_{idx}")
                    cli_client = _StdioMcpHarness(home, cmd=cmd)
                    try:
                        init = cli_client.request(
                            "initialize",
                            {
                                "protocolVersion": "2024-11-05",
                                "clientInfo": {"name": "cli-regression", "version": "1.0"},
                            },
                            req_id=1,
                        )
                        self.assertEqual(init["id"], 1)
                        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")
                        self.assertEqual(init["result"]["serverInfo"]["name"], "zoe-voice")

                        cli_client.notify("notifications/initialized", {})
                        pong = cli_client.request("ping", {}, req_id=2)
                        self.assertEqual(pong["id"], 2)
                        self.assertEqual(pong["result"], {})

                        rc, stderr_txt = cli_client.close()
                        self.assertEqual(rc, 0, stderr_txt)
                        self.assertIn("default_voice=zoe-native", stderr_txt)
                    finally:
                        cli_client.close()


if __name__ == "__main__":
    unittest.main()
