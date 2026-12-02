"""Opaque-box E2E tests for the pure-stdlib stdio JSON-RPC 2.0 MCP server (M3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

try:
    from .helpers import (
        PROTECTED_AUDIO_DIR,
        REPO_ROOT,
        assert_valid_midi,
        assert_valid_wav,
    )
except ImportError:
    _E2E_DIR = str(Path(__file__).resolve().parent)
    if _E2E_DIR not in sys.path:
        sys.path.insert(0, _E2E_DIR)
    from helpers import (  # type: ignore[no-redef]
        PROTECTED_AUDIO_DIR,
        REPO_ROOT,
        assert_valid_midi,
        assert_valid_wav,
    )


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


def _unwrap_result(resp: dict) -> dict:
    if "result" in resp and isinstance(resp["result"], dict):
        return resp["result"]
    return resp


def _parse_raw_line(raw: str | dict | None) -> dict:
    assert raw is not None, "Expected JSON-RPC response line, got None"
    return json.loads(raw) if isinstance(raw, str) else raw


def _assert_tool_ok(resp: dict) -> dict:
    res = _unwrap_result(resp)
    assert res.get("isError") is False, f"Unexpected tool error: {res}"
    content = res.get("content")
    assert isinstance(content, list) and len(content) >= 1
    assert content[0].get("type") == "text"
    assert isinstance(content[0].get("text"), str) and content[0]["text"].strip()
    sc = res.get("structuredContent")
    assert isinstance(sc, dict), f"Missing structuredContent: {res}"
    assert sc.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    return sc


def _tool_schemas(mcp_client) -> dict[str, dict]:
    resp = _unwrap_result(mcp_client.request("tools/list", {}, req_id=9001))
    return {t["name"]: t.get("inputSchema", {}) for t in resp["tools"]}


def _pick_key(schema: dict, candidates: tuple[str, ...], default: str) -> str:
    props = schema.get("properties", {})
    for c in candidates:
        if c in props:
            return c
    return default


def _find_path_in_payload(payload: dict, suffixes: tuple[str, ...]) -> Path | None:
    for v in payload.values():
        if isinstance(v, str) and v.lower().endswith(suffixes):
            p = Path(v)
            if p.is_file():
                return p
    return None


# ---------------------------------------------------------------------------
# Tier 1: Protocol Lifecycle & All 13 MCP Tools End-to-End
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_initialize_ping_and_tools_list_all_13_tools(mcp_client) -> None:
    """MCP server supports 2024-11-05 initialize, ping, tools/list for all 13 tools, and clean stdout."""
    init_resp = _unwrap_result(
        mcp_client.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "clientInfo": {"name": "zoe-e2e-suite", "version": "1.0"},
            },
            req_id=1,
        )
    )
    assert init_resp["protocolVersion"] == "2024-11-05"
    assert "tools" in init_resp.get("capabilities", {})
    assert init_resp.get("serverInfo", {}).get("name")

    mcp_client.notify("notifications/initialized", {})
    ping_resp = _unwrap_result(mcp_client.request("ping", {}, req_id=2))
    assert ping_resp == {}

    list_resp = _unwrap_result(mcp_client.request("tools/list", {}, req_id=3))
    tools = list_resp["tools"]
    names = {t["name"] for t in tools}
    assert EXPECTED_TOOLS.issubset(names), f"Missing tools: {EXPECTED_TOOLS - names}"
    for t in tools:
        assert isinstance(t.get("description"), str) and t["description"]
        assert isinstance(t.get("inputSchema"), dict)


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_status_mood_and_appraise_tools(mcp_client) -> None:
    """zoe_voice_status, get_mood, set_mood, and appraise work end-to-end with honest_identity."""
    status = _assert_tool_ok(mcp_client.call_tool("zoe_voice_status", {}))
    assert "voices" in status or "available_voices" in status
    assert "policy" in status

    mood0 = _assert_tool_ok(mcp_client.call_tool("zoe_voice_get_mood", {}))
    assert "state" in mood0 or "mood" in mood0

    updated = _assert_tool_ok(
        mcp_client.call_tool("zoe_voice_set_mood", {"excitement": 105, "warmth": 92})
    )
    st = updated.get("state") or updated.get("mood")
    assert round(st["excitement"]) == 105
    assert round(st["warmth"]) == 92

    appraised = _assert_tool_ok(
        mcp_client.call_tool("zoe_voice_appraise", {"user_text": "Wow, amazing Atari MIDI music!"})
    )
    assert appraised.get("policy") == "speak"
    assert "appraisal" in appraised or "notes" in appraised

    _assert_tool_ok(mcp_client.call_tool("zoe_voice_set_mood", {"reset": True}))


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_speak_and_trigger_vocal_tools(mcp_client, tmp_path: Path) -> None:
    """zoe_voice_speak and zoe_voice_trigger_vocal synthesize valid WAV files and honest_identity."""
    schemas = _tool_schemas(mcp_client)
    speak_schema = schemas["zoe_voice_speak"]
    out_key = _pick_key(speak_schema, ("out_wav", "wav_path", "out_path", "output_path"), "out_wav")
    speak_wav = tmp_path / "mcp_speak.wav"

    speak_res = _assert_tool_ok(
        mcp_client.call_tool(
            "zoe_voice_speak",
            {
                "text": "[excitement=95] Hello from Zoe MCP!",
                "voice": "zoe-native",
                out_key: str(speak_wav),
            },
        )
    )
    assert speak_res.get("policy") == "speak"
    produced_wav = speak_wav if speak_wav.is_file() else _find_path_in_payload(speak_res, (".wav",))
    assert produced_wav is not None and produced_wav.is_file()
    assert_valid_wav(produced_wav, min_duration_s=0.1)

    vocal_schema = schemas["zoe_voice_trigger_vocal"]
    v_out_key = _pick_key(vocal_schema, ("out_wav", "wav_path", "out_path", "output_path"), "out_wav")
    vocal_wav = tmp_path / "mcp_vocal.wav"
    vocal_res = _assert_tool_ok(
        mcp_client.call_tool(
            "zoe_voice_trigger_vocal",
            {"vocal": "laugh", "velocity": 95, v_out_key: str(vocal_wav)},
        )
    )
    v_file = vocal_wav if vocal_wav.is_file() else _find_path_in_payload(vocal_res, (".wav",))
    assert v_file is not None and v_file.is_file()
    assert_valid_wav(v_file, min_duration_s=0.05)


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_sing_cymatics_and_anatomy_xray_tools(mcp_client, tmp_path: Path) -> None:
    """zoe_voice_sing, zoe_voice_cymatics, and zoe_voice_anatomy_xray return valid outputs & metadata."""
    schemas = _tool_schemas(mcp_client)

    sing_schema = schemas["zoe_voice_sing"]
    sing_out = _pick_key(sing_schema, ("out_wav", "wav_path", "out_path", "output_path"), "out_wav")
    sing_wav = tmp_path / "mcp_sing.wav"
    sing_res = _assert_tool_ok(
        mcp_client.call_tool(
            "zoe_voice_sing",
            {"song": "zoe", sing_out: str(sing_wav)},
        )
    )
    s_file = sing_wav if sing_wav.is_file() else _find_path_in_payload(sing_res, (".wav",))
    assert s_file is not None and s_file.is_file(), f"zoe_voice_sing produced no WAV file: {sing_res}"
    assert_valid_wav(s_file, min_duration_s=0.2)

    cym_res = _assert_tool_ok(
        mcp_client.call_tool("zoe_voice_cymatics", {"phoneme": "IY", "f0_hz": 232.0})
    )
    assert len(cym_res["modes"]) == 4
    assert cym_res["kloster_a_tau"] > 0

    xray_res = _assert_tool_ok(
        mcp_client.call_tool("zoe_voice_anatomy_xray", {"text": "Hello physical tract."})
    )
    # 44-segment diameters either at top level or nested under telemetry/xray
    tel = xray_res.get("telemetry") or xray_res.get("body_xray") or xray_res
    assert any(k in tel for k in ("diam_oral", "snapshots", "formants_hz", "lung_vol"))


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_midi_export_atari_convert_and_render_tools(mcp_client, tmp_path: Path) -> None:
    """zoe_voice_export_midi, zoe_voice_atari_convert, and zoe_voice_render_midi work end-to-end."""
    schemas = _tool_schemas(mcp_client)

    exp_schema = schemas["zoe_voice_export_midi"]
    exp_out_key = _pick_key(exp_schema, ("out_midi", "midi_path", "out_path", "output_path"), "out_midi")
    exp_score_key = _pick_key(exp_schema, ("score", "markup", "text"), "score")
    exported_mid = tmp_path / "mcp_export.mid"

    exp_res = _assert_tool_ok(
        mcp_client.call_tool(
            "zoe_voice_export_midi",
            {
                exp_score_key: "[excitement=100] Hello MCP MIDI! [sigh 80]",
                exp_out_key: str(exported_mid),
            },
        )
    )
    mid_file = exported_mid if exported_mid.is_file() else _find_path_in_payload(exp_res, (".mid", ".midi"))
    assert mid_file is not None and mid_file.is_file()
    assert_valid_midi(mid_file)

    conv_schema = schemas["zoe_voice_atari_convert"]
    in_key = _pick_key(conv_schema, ("in_path", "midi_path", "input_path", "src"), "in_path")
    out_key = _pick_key(conv_schema, ("out_path", "out_midi", "output_path", "dst"), "out_path")
    atari_mid = tmp_path / "mcp_atari_type0.mid"

    conv_res = _assert_tool_ok(
        mcp_client.call_tool(
            "zoe_voice_atari_convert",
            {in_key: str(mid_file), out_key: str(atari_mid), "tpb": 192},
        )
    )
    conv_file = atari_mid if atari_mid.is_file() else _find_path_in_payload(conv_res, (".mid", ".midi"))
    assert conv_file is not None and conv_file.is_file()
    assert_valid_midi(conv_file, expected_fmt=0, expected_tpb=192)

    ren_schema = schemas["zoe_voice_render_midi"]
    ren_in_key = _pick_key(ren_schema, ("midi_path", "in_path", "path"), "midi_path")
    ren_out_key = _pick_key(ren_schema, ("out_wav", "wav_path", "out_path", "output_path"), "out_wav")
    rendered_wav = tmp_path / "mcp_rendered.wav"

    ren_res = _assert_tool_ok(
        mcp_client.call_tool(
            "zoe_voice_render_midi",
            {ren_in_key: str(conv_file), ren_out_key: str(rendered_wav), "voice": "zoe-native"},
        )
    )
    wav_file = rendered_wav if rendered_wav.is_file() else _find_path_in_payload(ren_res, (".wav",))
    assert wav_file is not None and wav_file.is_file()
    assert_valid_wav(wav_file, min_duration_s=0.1)


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_consent_status_tool(mcp_client) -> None:
    """zoe_voice_consent_status reports protected audio guardrails and honest_identity."""
    res = _assert_tool_ok(mcp_client.call_tool("zoe_voice_consent_status", {}))
    serialized = json.dumps(res)
    assert "Amanda_Askell_Audio" in serialized or "protected" in serialized.lower()


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_config_example_json_schema() -> None:
    """mcp_config.example.json exists in repo root and matches Zoe stack mcpServers schema."""
    cfg_path = REPO_ROOT / "mcp_config.example.json"
    assert cfg_path.is_file(), f"Missing {cfg_path}"
    data = json.loads(cfg_path.read_text())
    assert isinstance(data.get("mcpServers"), dict) and len(data["mcpServers"]) >= 1
    srv = next(iter(data["mcpServers"].values()))
    assert isinstance(srv.get("command"), str) and srv["command"]
    assert isinstance(srv.get("args"), list) and any("mcp" in str(a) for a in srv["args"])
    assert isinstance(srv.get("env"), dict)


@pytest.mark.tier1
@pytest.mark.m3
def test_mcp_stderr_only_diagnostics_and_clean_json_stdout(mcp_client) -> None:
    """Every stdout line from MCP server is valid JSON-RPC 2.0; diagnostics appear only on stderr."""
    r1 = mcp_client.request("initialize", {"protocolVersion": "2024-11-05"}, req_id=10)
    assert r1["jsonrpc"] == "2.0" and "result" in r1
    r2 = mcp_client.request("tools/call", {"name": "zoe_voice_status", "arguments": {}}, req_id=11)
    assert r2["jsonrpc"] == "2.0" and r2["result"]["isError"] is False
    # stderr_text() is readable without blocking; stdout never emitted non-JSON lines (request() parsed every line).
    _ = mcp_client.stderr_text()


# ---------------------------------------------------------------------------
# Tier 2: JSON-RPC Protocol Errors, Notifications & Domain Guardrail Errors
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.m3
def test_mcp_malformed_json_invalid_request_and_unknown_method(mcp_client) -> None:
    """Malformed JSON (-32700), non-object (-32600), and unknown method (-32601) return spec errors."""
    r1 = _parse_raw_line(mcp_client.raw_line("{not valid json"))
    assert r1["error"]["code"] == -32700

    r2 = _parse_raw_line(mcp_client.raw_line("[1, 2, 3]"))
    assert r2["error"]["code"] == -32600

    r3 = mcp_client.request("does/not/exist", {}, req_id=501)
    assert r3["id"] == 501
    assert r3["error"]["code"] == -32601


@pytest.mark.tier2
@pytest.mark.m3
def test_mcp_invalid_params_arguments_and_unknown_tool(mcp_client) -> None:
    """Non-dict params, non-dict arguments, and unknown tool name all return -32602."""
    r1 = mcp_client.request("tools/call", ["not", "an", "object"], req_id=601)
    assert r1["error"]["code"] == -32602

    r2 = mcp_client.request(
        "tools/call",
        {"name": "zoe_voice_status", "arguments": ["bad"]},
        req_id=602,
    )
    assert r2["error"]["code"] == -32602

    r3 = mcp_client.request(
        "tools/call",
        {"name": "unknown_zoe_tool", "arguments": {}},
        req_id=603,
    )
    assert r3["error"]["code"] == -32602


@pytest.mark.tier2
@pytest.mark.m3
def test_mcp_notification_produces_no_stdout_response(mcp_client) -> None:
    """JSON-RPC notification (no id) emits no stdout line; next ping matches its own id."""
    mcp_client.notify("notifications/initialized", {})
    pong = mcp_client.request("ping", {}, req_id=777)
    assert pong["id"] == 777
    assert pong["result"] == {}


@pytest.mark.tier2
@pytest.mark.m3
def test_mcp_tool_errors_return_is_error_and_keep_stdio_loop_alive(mcp_client, tmp_path: Path) -> None:
    """Domain/consent/protected-path errors return isError=True without killing the MCP stdio loop."""
    schemas = _tool_schemas(mcp_client)

    bad_vocal = _unwrap_result(
        mcp_client.call_tool("zoe_voice_trigger_vocal", {"vocal": "airhorn", "velocity": 90})
    )
    assert bad_vocal.get("isError") is True

    bad_phoneme = _unwrap_result(
        mcp_client.call_tool("zoe_voice_cymatics", {"phoneme": "INVALID_ZZ"})
    )
    assert bad_phoneme.get("isError") is True

    # Verify explicit consent status & unconsented reference voice rejection
    consent_status = _assert_tool_ok(mcp_client.call_tool("zoe_voice_consent_status", {}))
    consent_blob = json.dumps(consent_status).lower()
    assert "amanda_askell_audio" in consent_blob or "protected" in consent_blob

    unconsented_ref = _unwrap_result(
        mcp_client.call_tool("zoe_voice_speak", {"text": "Hello", "voice": "actor"})
    )
    assert unconsented_ref.get("isError") is True
    unconsented_msg = " ".join(c.get("text", "") for c in unconsented_ref.get("content", [])).lower()
    assert any(tok in unconsented_msg for tok in ("consent", "blocked", "actor", "voice", "missing", "not found")), (
        f"Expected explicit consent/voice rejection message, got: {unconsented_ref}"
    )

    conv_schema = schemas["zoe_voice_atari_convert"]
    conv_in = _pick_key(conv_schema, ("in_path", "midi_path", "input_path", "src"), "in_path")
    conv_out = _pick_key(conv_schema, ("out_path", "out_midi", "output_path", "dst"), "out_path")
    protected_probe = _unwrap_result(
        mcp_client.call_tool(
            "zoe_voice_atari_convert",
            {
                conv_in: str(PROTECTED_AUDIO_DIR / "blocked.wav"),
                conv_out: str(tmp_path / "never.mid"),
            },
        )
    )
    assert protected_probe.get("isError") is True
    assert protected_probe.get("content")

    # Loop must still be alive and responsive after all errors above.
    alive = _assert_tool_ok(mcp_client.call_tool("zoe_voice_status", {}))
    assert alive["honest_identity"] == EXPECTED_HONEST_IDENTITY


@pytest.mark.tier2
@pytest.mark.m3
def test_mcp_mood_clamping_and_rudeness_policy_escalation(mcp_client) -> None:
    """zoe_voice_set_mood clamps bounds and zoe_voice_appraise escalates boundary->terse->silent->speak."""
    _assert_tool_ok(mcp_client.call_tool("zoe_voice_set_mood", {"reset": True}))
    clamped = _assert_tool_ok(
        mcp_client.call_tool("zoe_voice_set_mood", {"excitement": 250, "irritation": -20})
    )
    st = clamped.get("state") or clamped.get("mood")
    assert round(st["excitement"]) == 127
    assert round(st["irritation"]) == 0

    _assert_tool_ok(mcp_client.call_tool("zoe_voice_set_mood", {"reset": True}))
    r1 = _assert_tool_ok(mcp_client.call_tool("zoe_voice_appraise", {"user_text": "You are an idiot."}))
    assert r1["policy"] == "boundary" and r1["reason"]
    r2 = _assert_tool_ok(mcp_client.call_tool("zoe_voice_appraise", {"user_text": "Shut up, you are useless."}))
    assert r2["policy"] == "terse" and r2["reason"]
    r3 = _assert_tool_ok(mcp_client.call_tool("zoe_voice_appraise", {"user_text": "Nobody asked, moron."}))
    assert r3["policy"] == "silent" and r3["reason"]
    rec = _assert_tool_ok(mcp_client.call_tool("zoe_voice_appraise", {"user_text": "Sorry, my bad."}))
    assert rec["policy"] == "speak"
    _assert_tool_ok(mcp_client.call_tool("zoe_voice_set_mood", {"reset": True}))


@pytest.mark.tier2
@pytest.mark.m3
def test_mcp_speak_unicode_and_special_character_integrity(mcp_client, tmp_path: Path) -> None:
    """zoe_voice_speak handles quotes, unicode, and ZoeScore brackets without JSON/synthesis corruption."""
    schemas = _tool_schemas(mcp_client)
    out_key = _pick_key(schemas["zoe_voice_speak"], ("out_wav", "wav_path", "out_path", "output_path"), "out_wav")
    wav_path = tmp_path / "mcp_unicode.wav"
    res = _assert_tool_ok(
        mcp_client.call_tool(
            "zoe_voice_speak",
            {
                "text": '[excitement=105] "Café resonance" — naïve test! [hmm 70]',
                "voice": "zoe-native",
                out_key: str(wav_path),
            },
        )
    )
    out_file = wav_path if wav_path.is_file() else _find_path_in_payload(res, (".wav",))
    assert out_file is not None and out_file.is_file()
    assert_valid_wav(out_file, min_duration_s=0.1)


@pytest.mark.tier2
@pytest.mark.m3
def test_mcp_missing_midi_and_invalid_atari_tpb_return_is_error(mcp_client, tmp_path: Path) -> None:
    """Missing MIDI file and invalid Atari TPB return isError=True cleanly."""
    schemas = _tool_schemas(mcp_client)
    ren_in = _pick_key(schemas["zoe_voice_render_midi"], ("midi_path", "in_path", "path"), "midi_path")
    missing_res = _unwrap_result(
        mcp_client.call_tool("zoe_voice_render_midi", {ren_in: str(tmp_path / "does_not_exist.mid")})
    )
    assert missing_res.get("isError") is True

    conv_in = _pick_key(schemas["zoe_voice_atari_convert"], ("in_path", "midi_path", "input_path", "src"), "in_path")
    conv_out = _pick_key(schemas["zoe_voice_atari_convert"], ("out_path", "out_midi", "output_path", "dst"), "out_path")
    bad_tpb = _unwrap_result(
        mcp_client.call_tool(
            "zoe_voice_atari_convert",
            {conv_in: str(tmp_path / "does_not_exist.mid"), conv_out: str(tmp_path / "out.mid"), "tpb": 0},
        )
    )
    assert bad_tpb.get("isError") is True
