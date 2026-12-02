"""Tier 3 cross-feature integration & Tier 4 real-world E2E scenarios + repo boundary checks."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

try:
    from .helpers import (
        ATARI_MIDI_DIR,
        MONOREPO_DIR,
        PROTECTED_AUDIO_DIR,
        REPO_ROOT,
        StudioHttpClient,
        VENV_PYTHON,
        assert_strace_boundary,
        assert_valid_midi,
        assert_valid_wav,
        run_cli,
        run_cli_traced,
        snapshot_dir_stat,
    )
except ImportError:
    _E2E_DIR = str(Path(__file__).resolve().parent)
    if _E2E_DIR not in sys.path:
        sys.path.insert(0, _E2E_DIR)
    from helpers import (  # type: ignore[no-redef]
        ATARI_MIDI_DIR,
        MONOREPO_DIR,
        PROTECTED_AUDIO_DIR,
        REPO_ROOT,
        StudioHttpClient,
        VENV_PYTHON,
        assert_strace_boundary,
        assert_valid_midi,
        assert_valid_wav,
        run_cli,
        run_cli_traced,
        snapshot_dir_stat,
    )


EXPECTED_HONEST_IDENTITY = {
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "impersonates_person": False,
}


def _unwrap_result(resp: dict) -> dict:
    if "result" in resp and isinstance(resp["result"], dict):
        return resp["result"]
    return resp


def _last_json_line(stdout: str) -> dict:
    for line in reversed(stdout.strip().splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    raise AssertionError(f"No JSON line in stdout:\n{stdout}")


def _find_path_in_payload(payload: dict, suffixes: tuple[str, ...]) -> Path | None:
    for v in payload.values():
        if isinstance(v, str) and v.lower().endswith(suffixes):
            p = Path(v)
            if p.is_file():
                return p
    return None


def _pick_key(schema: dict, candidates: tuple[str, ...], default: str) -> str:
    props = schema.get("properties", {})
    for c in candidates:
        if c in props:
            return c
    return default


def _verify_gem_3bitplane_roundtrip(decoded: np.ndarray, raster: dict) -> None:
    h = int(raster["height"])
    w = int(raster["width"])
    wpr = int(raster["words_per_row"])
    assert decoded.shape == (3, h, w)
    assert decoded.dtype == np.uint8
    repacked_planes: list[list[int]] = []
    for plane in decoded:
        words: list[int] = []
        for row in range(h):
            for w_idx in range(wpr):
                val = 0
                for b in plane[row, w_idx * 16 : (w_idx + 1) * 16]:
                    val = (val << 1) | int(b)
                words.append(val)
        repacked_planes.append(words)
    assert repacked_planes == raster["planes"]
    repacked_body = {k: v for k, v in raster.items() if k != "raster_sha256"}
    repacked_body["planes"] = repacked_planes
    repacked_sha = hashlib.sha256(
        json.dumps(repacked_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert repacked_sha == raster["raster_sha256"]


def _extract_audio_bytes(client: StudioHttpClient, resp_json: dict) -> bytes:
    for key in ("audio_url", "wav_url", "url"):
        val = resp_json.get(key)
        if isinstance(val, str) and val.endswith(".wav"):
            return client.get_bytes(val)
    for key in ("audio_b64", "wav_b64", "audio_base64"):
        val = resp_json.get(key)
        if isinstance(val, str) and val:
            return base64.b64decode(val)
    raise AssertionError(f"No audio in {resp_json}")


def _extract_midi_bytes(client: StudioHttpClient, resp_json: dict) -> bytes:
    for key in ("midi_url", "url"):
        val = resp_json.get(key)
        if isinstance(val, str) and val.endswith(".mid"):
            return client.get_bytes(val)
    for key in ("midi_b64", "midi_base64"):
        val = resp_json.get(key)
        if isinstance(val, str) and val:
            return base64.b64decode(val)
    raise AssertionError(f"No MIDI in {resp_json}")


# ---------------------------------------------------------------------------
# Tier 3: Pairwise Cross-Feature Combinatorial Tests (>= 8)
# ---------------------------------------------------------------------------


@pytest.mark.tier3
@pytest.mark.m1
@pytest.mark.m2
def test_tier3_mood_appraisal_body_xray_atari_convert_and_cli_midi_render(
    isolated_zoe_home: Path, tmp_path: Path
) -> None:
    """Pairwise: Mood appraisal -> zoe-body X-ray -> MIDI export -> Atari Type 0 -> CLI midi-render."""
    from zoe_voice import Zoe, anatomy, atari_midi

    z = Zoe("zoe-body", seed=5, auto_vocals=False)
    perf = z.respond(
        "[excitement=110] Atari music is alive! [chuckle 85]",
        user_text="Wow, this Atari MIDI synth is amazing!",
    )
    assert perf.policy == "speak"
    assert perf.body_telemetry is not None
    tel_dict = anatomy.telemetry_to_dict(perf.body_telemetry)
    assert len(tel_dict["diam_oral"][0]) == 44

    raw_mid = tmp_path / "body_raw.mid"
    perf.save_midi(raw_mid)
    atari_mid = tmp_path / "body_atari.mid"
    atari_midi.convert_to_atari_type0(raw_mid, atari_mid, tpb=192)
    assert_valid_midi(atari_mid, expected_fmt=0, expected_tpb=192)

    out_wav = tmp_path / "cli_rendered.wav"
    res = run_cli(
        ["midi-render", str(atari_mid), "-v", "zoe-native", "-o", str(out_wav), "-q", "--json"],
        zoe_home=isolated_zoe_home,
    )
    assert res.returncode == 0, res.stderr
    assert_valid_wav(out_wav, min_duration_s=0.1)


@pytest.mark.tier3
@pytest.mark.m3
def test_tier3_mcp_mood_sing_cymatics_and_midi_export(mcp_client, tmp_path: Path) -> None:
    """Pairwise: MCP set_mood -> zoe_voice_sing -> zoe_voice_cymatics -> zoe_voice_export_midi."""
    list_resp = _unwrap_result(mcp_client.request("tools/list", {}, req_id=101))
    schemas = {t["name"]: t.get("inputSchema", {}) for t in list_resp["tools"]}

    r1 = _unwrap_result(mcp_client.call_tool("zoe_voice_set_mood", {"excitement": 108, "amusement": 95}))
    assert r1["isError"] is False
    assert r1["structuredContent"]["honest_identity"] == EXPECTED_HONEST_IDENTITY

    sing_out_key = next((k for k in ("out_wav", "wav_path", "out_path") if k in schemas["zoe_voice_sing"].get("properties", {})), "out_wav")
    sing_wav = tmp_path / "t3_sing.wav"
    r2 = _unwrap_result(mcp_client.call_tool("zoe_voice_sing", {"song": "vowels", sing_out_key: str(sing_wav)}))
    assert r2["isError"] is False
    s_file = sing_wav if sing_wav.is_file() else _find_path_in_payload(r2["structuredContent"], (".wav",))
    assert s_file is not None and s_file.is_file(), f"zoe_voice_sing produced no WAV file: {r2}"
    assert_valid_wav(s_file, min_duration_s=0.2)

    r3 = _unwrap_result(mcp_client.call_tool("zoe_voice_cymatics", {"phoneme": "AA", "f0_hz": 240.0}))
    assert r3["isError"] is False
    assert len(r3["structuredContent"]["modes"]) == 4

    exp_out_key = next((k for k in ("out_midi", "midi_path", "out_path") if k in schemas["zoe_voice_export_midi"].get("properties", {})), "out_midi")
    exp_score_key = next((k for k in ("score", "markup", "text") if k in schemas["zoe_voice_export_midi"].get("properties", {})), "score")
    exp_mid = tmp_path / "t3_exp.mid"
    r4 = _unwrap_result(mcp_client.call_tool("zoe_voice_export_midi", {exp_score_key: "[excitement=108] Sing with sand.", exp_out_key: str(exp_mid)}))
    assert r4["isError"] is False
    m_file = exp_mid if exp_mid.is_file() else _find_path_in_payload(r4["structuredContent"], (".mid", ".midi"))
    assert m_file is not None
    assert_valid_midi(m_file)


@pytest.mark.tier3
@pytest.mark.m1
def test_tier3_singing_3d_binaural_satb_choral_and_stft_waterfall(tmp_path: Path) -> None:
    """Pairwise: zoe-native + Woodworth 3D binaural + SATB choral + STFT formant waterfall."""
    from zoe_voice import cymatics, singing

    song_res = singing.sing_song("zoe", backend="native", spatial_3d=True, seed=7)
    stereo = song_res["stereo"]
    assert stereo.ndim == 2 and stereo.shape[1] == 2
    assert np.all(np.isfinite(stereo))
    song_wav = tmp_path / "song_3d.wav"
    sf.write(str(song_wav), stereo, song_res["sr"])
    assert_valid_wav(song_wav, min_duration_s=0.2, expected_channels=2)

    choral = singing.synthesize_choral(phrase="zoe", chord="Cmaj7", sr=24000, seed=7)
    assert choral["kloster_h2"] > 0.0
    binaural_choral = singing.spatialize_binaural_3d(
        choral["audio"] if choral["audio"].ndim == 1 else choral["audio"].mean(axis=1),
        sr=24000,
        azimuth_deg=30.0,
        elevation_deg=15.0,
    )
    assert binaural_choral.ndim == 2 and binaural_choral.shape[1] == 2
    assert np.all(np.isfinite(binaural_choral))

    wf = cymatics.compute_formant_waterfall(song_res["audio"], sr=song_res["sr"])
    db = np.asarray(wf["db_matrix"], dtype=float)
    assert db.size > 0 and np.all(np.isfinite(db))


@pytest.mark.tier3
@pytest.mark.m2
@pytest.mark.m4
def test_tier3_studio_sing_midi_download_atari_inspect_and_psg_preview(
    studio_server: str, tmp_path: Path
) -> None:
    """Pairwise: Studio POST /api/sing -> GET /api/midi/... -> atari_midi.inspect_midi + preview_midi_psg."""
    from zoe_voice import atari_midi

    client = StudioHttpClient(studio_server)
    sing_res = client.post_json("/api/sing", {"song": "daisy", "spatial_3d": False})
    mid_bytes = _extract_midi_bytes(client, sing_res)
    mid_path = tmp_path / "studio_sing.mid"
    mid_path.write_bytes(mid_bytes)
    assert_valid_midi(mid_path)

    info = atari_midi.inspect_midi(mid_path)
    assert info["tracks"] >= 1
    psg_audio, psg_sr = atari_midi.preview_midi_psg(mid_path, sr=24000)
    assert len(psg_audio) > psg_sr * 0.1
    assert np.all(np.isfinite(psg_audio))


@pytest.mark.tier3
@pytest.mark.m4
def test_tier3_studio_mood_to_perform_body_and_sse_update(studio_server: str) -> None:
    """Pairwise: Studio POST /api/mood -> POST /api/perform (zoe-body) -> SSE /api/events."""
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})
    client.post_json("/api/mood", {"excitement": 115, "amusement": 90})

    perf = client.post_json(
        "/api/perform",
        {"voice": "zoe-body", "text": "Look at my lungs and Chladni sand!", "spatial_3d": True},
    )
    assert perf["honest_identity"] == EXPECTED_HONEST_IDENTITY
    assert isinstance(perf.get("body_xray"), dict)
    assert isinstance(perf.get("cymatics"), dict)
    wav_bytes = _extract_audio_bytes(client, perf)
    assert_valid_wav(wav_bytes, min_duration_s=0.1)

    ev = client.read_sse_first_event("/api/events", timeout=5.0)
    assert ev is not None and str(ev).strip()
    data_lines = [line[5:].strip() for line in ev.splitlines() if line.startswith("data:")]
    assert data_lines, f"Expected SSE data: line, got: {ev!r}"
    sse_payload = json.loads("\n".join(data_lines))
    assert isinstance(sse_payload, dict), f"Expected JSON dict in SSE data, got: {sse_payload!r}"
    sse_state = sse_payload.get("state") or sse_payload.get("mood") or sse_payload
    assert "excitement" in sse_state and "amusement" in sse_state, f"Missing mood state in SSE payload: {sse_payload}"
    assert round(sse_state["excitement"]) == 115
    assert round(sse_state["amusement"]) == 90


@pytest.mark.tier3
@pytest.mark.m2
@pytest.mark.m4
def test_tier3_cli_sing_to_atari_midi_and_cymatics_pipeline(
    isolated_zoe_home: Path, tmp_path: Path
) -> None:
    """Pairwise: CLI sing -> CLI atari-midi -> CLI cymatics all exit 0 with valid artifacts."""
    root_help = run_cli(["--help"], zoe_home=isolated_zoe_home)
    assert root_help.returncode == 0, root_help.stderr
    for sub in ("sing", "atari-midi", "cymatics"):
        assert sub in root_help.stdout, f"Missing subcommand {sub!r} in --help"

    h_sing = run_cli(["sing", "--help"], zoe_home=isolated_zoe_home)
    assert h_sing.returncode == 0, h_sing.stderr
    h_atari = run_cli(["atari-midi", "--help"], zoe_home=isolated_zoe_home)
    assert h_atari.returncode == 0, h_atari.stderr
    h_cym = run_cli(["cymatics", "--help"], zoe_home=isolated_zoe_home)
    assert h_cym.returncode == 0, h_cym.stderr

    sing_wav = tmp_path / "cli_sing.wav"
    sing_mid = tmp_path / "cli_sing.mid"
    sing_cmd = ["sing"]
    has_pos_song = bool(re.search(r"positional arguments:\s*\n\s*(?:song|lyrics|text)\b", h_sing.stdout, re.M | re.I))
    if "--song" in h_sing.stdout and not has_pos_song:
        sing_cmd.extend(["--song", "zoe"])
    else:
        sing_cmd.append("zoe")
    sing_out_flag = "--out" if "--out" in h_sing.stdout else ("-o" if "-o" in h_sing.stdout else "--wav")
    sing_cmd.extend([sing_out_flag, str(sing_wav)])
    if "--midi" in h_sing.stdout:
        sing_cmd.extend(["--midi", str(sing_mid)])
    r1 = run_cli(sing_cmd, zoe_home=isolated_zoe_home)
    assert r1.returncode == 0, r1.stderr
    assert_valid_wav(sing_wav, min_duration_s=0.2)
    if "--midi" in h_sing.stdout:
        assert_valid_midi(sing_mid)
    else:
        r_exp = run_cli(["midi-export", "zoe", "-o", str(sing_mid)], zoe_home=isolated_zoe_home)
        assert r_exp.returncode == 0, r_exp.stderr
        assert_valid_midi(sing_mid)

    atari_mid = tmp_path / "cli_atari.mid"
    atari_cmd = ["atari-midi"]
    if re.search(r"\bconvert\b", h_atari.stdout):
        atari_cmd.append("convert")
    if re.search(r"(?:^|\s)--in\b", h_atari.stdout):
        atari_cmd.extend(["--in", str(sing_mid)])
    else:
        atari_cmd.append(str(sing_mid))
    atari_out_flag = "--out" if "--out" in h_atari.stdout else "-o"
    atari_cmd.extend([atari_out_flag, str(atari_mid)])
    if "--tpb" in h_atari.stdout:
        atari_cmd.extend(["--tpb", "192"])
    r2 = run_cli(atari_cmd, zoe_home=isolated_zoe_home)
    assert r2.returncode == 0, r2.stderr
    assert_valid_midi(atari_mid, expected_fmt=0, expected_tpb=192)

    cym_json = tmp_path / "cli_cymatics.json"
    cym_cmd = ["cymatics"]
    if "--phoneme" in h_cym.stdout:
        cym_cmd.extend(["--phoneme", "IY"])
    else:
        cym_cmd.append("IY")
    if "--json" in h_cym.stdout:
        cym_cmd.append("--json")
    if "--out" in h_cym.stdout or "-o" in h_cym.stdout:
        cym_out_flag = "--out" if "--out" in h_cym.stdout else "-o"
        cym_cmd.extend([cym_out_flag, str(cym_json)])
    r3 = run_cli(cym_cmd, zoe_home=isolated_zoe_home)
    assert r3.returncode == 0, r3.stderr
    if cym_json.is_file():
        assert len(cym_json.read_text().strip()) > 0
    else:
        assert len(r3.stdout.strip()) > 0


@pytest.mark.tier3
@pytest.mark.m1
def test_tier3_glass_harmonica_vocoder_and_gem_3bitplane_roundtrip(tmp_path: Path) -> None:
    """Pairwise: Glass Harmonica synth -> 28-band vocoder + GEM 3-bitplane SHA-256 round-trip."""
    from zoe_voice import Zoe, cymatics, dsp, synth

    carrier = synth.synthesize_glass_harmonica(duration_s=1.8, sr=dsp.SR)
    assert len(carrier) > dsp.SR
    assert np.all(np.isfinite(carrier))

    perf = Zoe("zoe-native", seed=9, auto_vocals=False).perform("Crystalline voice resonance.")
    vocoded = dsp.vocode(perf.audio, carrier, dsp.SR, n_bands=28, dry=0.15)
    assert np.all(np.isfinite(vocoded))
    out_wav = tmp_path / "glass_vocoded.wav"
    sf.write(str(out_wav), vocoded, dsp.SR)
    assert_valid_wav(out_wav, min_duration_s=0.2, expected_channels=1)

    cym = cymatics.render_phoneme_cymatics("IY", f0_hz=232.0, grid_size=64)
    raster = cymatics.encode_gem_3bitplane_raster(cym["plate"], formant_strength=0.6)
    decoded = cymatics.decode_gem_3bitplane_raster(raster)
    _verify_gem_3bitplane_roundtrip(decoded, raster)


@pytest.mark.tier3
@pytest.mark.m1
@pytest.mark.m4
def test_tier3_post_cc_state_snapshot_consistent_across_python_cli_and_studio(
    studio_server: str, isolated_zoe_home: Path
) -> None:
    """Pairwise: Zoe.perform post-CC state snapshot matches across Python API, CLI --json, and Studio API."""
    from zoe_voice import Zoe

    markup = "[excitement=118 irritation=72] State snapshot check."
    py_perf = Zoe("zoe-native", seed=1, auto_vocals=False).perform(markup)
    assert round(py_perf.state["excitement"]) == 118
    assert round(py_perf.state["irritation"]) == 72

    cli_res = run_cli(
        ["say", "-v", "zoe-native", markup, "-q", "--json"],
        zoe_home=isolated_zoe_home,
    )
    assert cli_res.returncode == 0, cli_res.stderr
    cli_json = _last_json_line(cli_res.stdout)
    assert round(cli_json["mood"]["excitement"]) == 118
    assert round(cli_json["mood"]["irritation"]) == 72

    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})
    st_res = client.post_json("/api/perform", {"voice": "zoe-native", "text": markup})
    st_mood = st_res.get("state") or st_res.get("mood")
    assert round(st_mood["excitement"]) == 118
    assert round(st_mood["irritation"]) == 72
    client.post_json("/api/mood", {"reset": True})


# ---------------------------------------------------------------------------
# Tier 4: Real-World Application Scenarios (1–6) & Repo Boundary Checks
# ---------------------------------------------------------------------------


@pytest.mark.tier4
@pytest.mark.m1
@pytest.mark.m2
@pytest.mark.m4
def test_tier4_scenario1_atari_st_cubase_song_production_workflow(
    isolated_zoe_home: Path, tmp_path: Path
) -> None:
    """Scenario 1: ZoeScore lyrics+pitch+CC+ch10 -> Type 1 -> Atari Type 0 192 PPQN -> PSG preview + midi-render."""
    from zoe_voice import atari_midi, midi_io
    from zoe_voice.engine import Renderer
    from zoe_voice.mood import DEFAULT_BASELINE
    from zoe_voice.score import CC, Rest, Sing, Vocal
    from zoe_voice.voices import load

    events = [
        CC("excitement", 112),
        CC("warmth", 96),
        Sing("Atari", note=64, beats=1.0, bpm=120.0),
        Sing("sing", note=67, beats=1.0, bpm=120.0),
        Vocal("chuckle", 88),
        Rest(300, "bar breath"),
        Sing("Cubase", note=72, beats=1.5, bpm=120.0),
    ]
    _, tl = Renderer(load("zoe-native")).render(events, dict(DEFAULT_BASELINE), seed=12)

    type1_mid = tmp_path / "cubase_src.mid"
    midi_io.export(tl, type1_mid, fmt=1, tpb=480)
    assert_valid_midi(type1_mid, expected_fmt=1, expected_tpb=480)

    atari_mid = tmp_path / "atari_type0_192.mid"
    conv = atari_midi.convert_to_atari_type0(type1_mid, atari_mid, tpb=192, flatten_tempo=True, trim_cc=True)
    assert isinstance(conv, dict)
    assert_valid_midi(atari_mid, expected_fmt=0, expected_tpb=192)

    psg_audio, psg_sr = atari_midi.preview_midi_psg(atari_mid, sr=24000)
    psg_wav = tmp_path / "atari_psg.wav"
    sf.write(str(psg_wav), psg_audio, psg_sr)
    assert_valid_wav(psg_wav, min_duration_s=0.2)

    vocal_wav = tmp_path / "cubase_vocal.wav"
    res = run_cli(
        ["midi-render", str(atari_mid), "-v", "zoe-native", "-o", str(vocal_wav), "-q", "--json"],
        zoe_home=isolated_zoe_home,
    )
    assert res.returncode == 0, res.stderr
    assert_valid_wav(vocal_wav, min_duration_s=0.2)


@pytest.mark.tier4
@pytest.mark.m1
@pytest.mark.m4
def test_tier4_scenario2_multi_turn_rudeness_escalation_and_recovery(
    studio_server: str, isolated_zoe_home: Path, tmp_path: Path
) -> None:
    """Scenario 2: Multi-turn speak -> boundary -> terse -> silent -> apology recovery across CLI & Studio."""
    state_file = tmp_path / "zoe_mood_state.json"

    turns = [
        ("Hello Zoe, tell me about Atari MIDI!", "speak"),
        ("You are an idiot.", "boundary"),
        ("Shut up, you are useless.", "terse"),
        ("Nobody asked, moron.", "silent"),
        ("I am sorry, my bad.", "speak"),
    ]
    for user_msg, expected_policy in turns:
        res = run_cli(
            [
                "react",
                "-v",
                "zoe-native",
                "--user",
                user_msg,
                "--reply",
                "First sentence here. Second sentence here.",
                "--state",
                str(state_file),
                "-q",
                "--json",
            ],
            zoe_home=isolated_zoe_home,
        )
        assert res.returncode == 0, res.stderr
        payload = _last_json_line(res.stdout)
        assert payload["policy"] == expected_policy
        if expected_policy != "speak":
            assert payload["reason"], f"Missing explicit reason for policy {expected_policy}"

    # Mirror in Studio HTTP API as well
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})
    for user_msg, expected_policy in turns:
        res = client.post_json("/api/mood", {"appraise": user_msg})
        assert res["policy"] == expected_policy
        assert res["honest_identity"] == EXPECTED_HONEST_IDENTITY
    client.post_json("/api/mood", {"reset": True})


@pytest.mark.tier4
@pytest.mark.m4
@pytest.mark.playwright
def test_tier4_scenario3_live_studio_creative_performance_playwright(
    studio_server: str, tmp_path: Path
) -> None:
    """Scenario 3: End-to-end Playwright Studio creative session + WAV/MIDI export validation."""
    from playwright.sync_api import sync_playwright

    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})

    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox"],
        )
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto(studio_server, wait_until="domcontentloaded")
            page.get_by_text(re.compile(r"speak", re.I)).first.wait_for(timeout=8000)

            # Adjust excitement & warmth sliders
            sliders = page.locator('input[type="range"]')
            assert sliders.count() >= 5
            sliders.nth(0).evaluate("el => { el.value='115'; el.dispatchEvent(new Event('input', {bubbles:true})); el.dispatchEvent(new Event('change', {bubbles:true})); }")

            # Switch between zoe-native and zoe-body
            for idx in range(page.locator("select").count()):
                sel = page.locator("select").nth(idx)
                opts = sel.locator("option").all_text_contents()
                if any("zoe-body" in o for o in opts):
                    sel.select_option(value="zoe-native")
                    sel.select_option(value="zoe-body")
                    break

            # Trigger vocal pad + perform ZoeScore + sing
            page.get_by_role("button", name=re.compile(r"chuckle|laugh", re.I)).first.click()
            ta = page.locator("textarea")
            assert ta.count() > 0, "Expected ZoeScore <textarea> control in Studio UI"
            ta.first.fill("[excitement=115] Creating music on an Atari ST!")

            canvas_sigs_js = """() => {
                const out = {};
                Array.from(document.querySelectorAll('canvas')).forEach((c, idx) => {
                    const w = c.width || 0, h = c.height || 0;
                    const cid = c.id || `canvas_${idx}`;
                    if (!w || !h) { out[cid] = ''; return; }
                    const ctx = c.getContext('2d');
                    if (!ctx) { out[cid] = ''; return; }
                    const d = ctx.getImageData(0, 0, w, h).data;
                    const step = Math.max(4, Math.floor(d.length / 4000) * 4);
                    let hash = 2166136261;
                    for (let i = 0; i < d.length; i += step) {
                        hash = (((hash ^ d[i]) * 16777619) >>> 0);
                        hash = (((hash ^ d[i+1]) * 16777619) >>> 0);
                        hash = (((hash ^ d[i+2]) * 16777619) >>> 0);
                        hash = (((hash ^ d[i+3]) * 16777619) >>> 0);
                    }
                    out[cid] = `${w}x${h}:${hash}`;
                });
                return out;
            }"""
            wait_canvas_js = """(beforeSigs) => {
                const cs = Array.from(document.querySelectorAll('canvas'));
                if (cs.length < 2) return false;
                let nonBlank = 0;
                let changed = 0;
                cs.forEach((c, idx) => {
                    const w = c.width || 0, h = c.height || 0;
                    if (!w || !h) return;
                    const ctx = c.getContext('2d');
                    if (!ctx) return;
                    const d = ctx.getImageData(0, 0, w, h).data;
                    const step = Math.max(4, Math.floor(d.length / 4000) * 4);
                    const s = new Set();
                    let hash = 2166136261;
                    for (let i = 0; i < d.length; i += step) {
                        const r = d[i], g = d[i+1], b = d[i+2], a = d[i+3];
                        s.add(`${r},${g},${b},${a}`);
                        hash = (((hash ^ r) * 16777619) >>> 0);
                        hash = (((hash ^ g) * 16777619) >>> 0);
                        hash = (((hash ^ b) * 16777619) >>> 0);
                        hash = (((hash ^ a) * 16777619) >>> 0);
                    }
                    if (s.size > 1) nonBlank++;
                    const cid = c.id || `canvas_${idx}`;
                    const sig = `${w}x${h}:${hash}`;
                    if (beforeSigs && beforeSigs[cid] !== sig) changed++;
                });
                return nonBlank >= 2 && changed >= 1;
            }"""

            before_perform_sigs = page.evaluate(canvas_sigs_js)
            page.get_by_role("button", name=re.compile(r"perform|speak|render", re.I)).first.click()
            page.wait_for_function(wait_canvas_js, arg=before_perform_sigs, timeout=15000)

            sing_btn = page.get_by_role("button", name=re.compile(r"sing", re.I))
            assert sing_btn.count() > 0, "Expected Sing button in Studio UI"
            before_sing_sigs = page.evaluate(canvas_sigs_js)
            sing_btn.first.click()
            page.wait_for_function(wait_canvas_js, arg=before_sing_sigs, timeout=15000)

            assert console_errors == []
            assert page_errors == []
        finally:
            browser.close()

    # Validate downloadable WAV and MIDI produced by Studio API
    exp = client.post_json("/api/export-midi", {"score": "[excitement=115] Creating music on an Atari ST!", "fmt": 0, "tpb": 192})
    dl_mid = tmp_path / "scen3.mid"
    dl_mid.write_bytes(_extract_midi_bytes(client, exp))
    assert_valid_midi(dl_mid, expected_fmt=0, expected_tpb=192)

    perf = client.post_json("/api/perform", {"voice": "zoe-body", "text": "Creating music on an Atari ST!"})
    assert_valid_wav(_extract_audio_bytes(client, perf), min_duration_s=0.1)


@pytest.mark.tier4
@pytest.mark.m2
@pytest.mark.m3
def test_tier4_scenario4_zoe_stack_mcp_agent_session(mcp_client, tmp_path: Path) -> None:
    """Scenario 4: Complete MCP stdio session across all creative, anatomy, cymatics, and Atari MIDI tools."""
    _unwrap_result(
        mcp_client.request(
            "initialize",
            {"protocolVersion": "2024-11-05", "clientInfo": {"name": "scenario4", "version": "1.0"}},
            req_id=1,
        )
    )
    mcp_client.notify("notifications/initialized", {})
    tools_res = _unwrap_result(mcp_client.request("tools/list", {}, req_id=2))
    schemas = {t["name"]: t.get("inputSchema", {}) for t in tools_res["tools"]}
    assert len(schemas) >= 13

    def _call(name: str, args: dict) -> dict:
        r = _unwrap_result(mcp_client.call_tool(name, args))
        assert r["isError"] is False, f"{name} failed: {r}"
        sc = r["structuredContent"]
        assert sc["honest_identity"] == EXPECTED_HONEST_IDENTITY
        return sc

    app = _call("zoe_voice_appraise", {"user_text": "Tell me about philosophy and Atari synths!"})
    assert app["policy"] == "speak"

    sp_key = next((k for k in ("out_wav", "wav_path", "out_path") if k in schemas["zoe_voice_speak"].get("properties", {})), "out_wav")
    sp_wav = tmp_path / "s4_speak.wav"
    sp = _call("zoe_voice_speak", {"text": "Philosophy and synthesis together!", "voice": "zoe-native", sp_key: str(sp_wav)})
    sp_file = sp_wav if sp_wav.is_file() else _find_path_in_payload(sp, (".wav",))
    assert sp_file is not None
    assert_valid_wav(sp_file, min_duration_s=0.1)

    sg_key = next((k for k in ("out_wav", "wav_path", "out_path") if k in schemas["zoe_voice_sing"].get("properties", {})), "out_wav")
    sg_wav = tmp_path / "s4_sing.wav"
    sg = _call("zoe_voice_sing", {"song": "zoe", sg_key: str(sg_wav)})
    sg_file = sg_wav if sg_wav.is_file() else _find_path_in_payload(sg, (".wav",))
    assert sg_file is not None and sg_file.is_file(), f"zoe_voice_sing produced no WAV file: {sg}"
    assert_valid_wav(sg_file, min_duration_s=0.2)

    cym = _call("zoe_voice_cymatics", {"phoneme": "IY", "f0_hz": 232.0})
    assert cym["kloster_a_tau"] > 0

    xray = _call("zoe_voice_anatomy_xray", {"text": "Resonance check."})
    assert xray

    ex_out = next((k for k in ("out_midi", "midi_path", "out_path") if k in schemas["zoe_voice_export_midi"].get("properties", {})), "out_midi")
    ex_txt = next((k for k in ("score", "markup", "text") if k in schemas["zoe_voice_export_midi"].get("properties", {})), "score")
    raw_mid = tmp_path / "s4_raw.mid"
    ex = _call("zoe_voice_export_midi", {ex_txt: "Philosophy and synthesis together!", ex_out: str(raw_mid)})
    raw_file = raw_mid if raw_mid.is_file() else _find_path_in_payload(ex, (".mid", ".midi"))
    assert raw_file is not None

    cv_in = next((k for k in ("in_path", "midi_path", "input_path") if k in schemas["zoe_voice_atari_convert"].get("properties", {})), "in_path")
    cv_out = next((k for k in ("out_path", "out_midi", "output_path") if k in schemas["zoe_voice_atari_convert"].get("properties", {})), "out_path")
    at_mid = tmp_path / "s4_atari.mid"
    cv = _call("zoe_voice_atari_convert", {cv_in: str(raw_file), cv_out: str(at_mid), "tpb": 192})
    at_file = at_mid if at_mid.is_file() else _find_path_in_payload(cv, (".mid", ".midi"))
    assert at_file is not None
    assert_valid_midi(at_file, expected_fmt=0, expected_tpb=192)


@pytest.mark.tier4
@pytest.mark.m1
def test_tier4_scenario5_choral_binaural_glass_harmonica_cymatics_pipeline(tmp_path: Path) -> None:
    """Scenario 5: SATB choral + 3D binaural + Glass Harmonica + Chladni GEM 3-bitplane SHA-256 + STFT waterfall."""
    from zoe_voice import cymatics, singing, synth

    choral = singing.synthesize_choral(phrase="zoe", chord="Cmaj7", sr=24000, seed=42)
    choral_mono = choral["audio"] if choral["audio"].ndim == 1 else choral["audio"].mean(axis=1)
    choral_3d = singing.spatialize_binaural_3d(choral_mono, sr=24000, azimuth_deg=-25.0, elevation_deg=10.0)
    assert choral_3d.ndim == 2 and choral_3d.shape[1] == 2
    assert np.all(np.isfinite(choral_3d))

    glass = synth.synthesize_glass_harmonica(duration_s=1.5, sr=24000)
    assert np.all(np.isfinite(glass))

    choral_wav = tmp_path / "scen5_choral_3d.wav"
    glass_wav = tmp_path / "scen5_glass.wav"
    sf.write(str(choral_wav), choral_3d, 24000)
    sf.write(str(glass_wav), glass, 24000)
    assert_valid_wav(choral_wav, min_duration_s=0.2, max_peak=1.05, expected_channels=2)
    assert_valid_wav(glass_wav, min_duration_s=0.2, max_peak=1.05, expected_channels=1)

    cym = cymatics.render_phoneme_cymatics("UW", f0_hz=232.0, grid_size=64)
    raster = cymatics.encode_gem_3bitplane_raster(cym["plate"], formant_strength=0.5)
    decoded = cymatics.decode_gem_3bitplane_raster(raster)
    _verify_gem_3bitplane_roundtrip(decoded, raster)

    wf = cymatics.compute_formant_waterfall(choral_mono, sr=24000)
    assert np.all(np.isfinite(np.asarray(wf["db_matrix"], dtype=float)))


@pytest.mark.tier4
@pytest.mark.m1
@pytest.mark.m3
def test_tier4_scenario6_ethical_consent_and_protected_audio_rejection(
    isolated_zoe_home: Path, mcp_client, tmp_path: Path
) -> None:
    """Scenario 6: Missing/revoked/expired/protected-path cloning attempts are blocked cleanly; protected dir untouched."""
    from zoe_voice import consent
    from zoe_voice.backends import ReferenceBackend
    from zoe_voice.vocalizer import VocalBank

    before_protected = snapshot_dir_stat(PROTECTED_AUDIO_DIR) if PROTECTED_AUDIO_DIR.exists() else None

    # 1. Missing consent -> ReferenceBackend raises ConsentError
    missing_dir = tmp_path / "missing_voice"
    missing_dir.mkdir()
    with pytest.raises(consent.ConsentError):
        ReferenceBackend({"name": "actor", "engine_cmd": "echo"}, missing_dir)

    # 2. Revoked & expired consent -> consent.verify + CLI consent verify fail
    rev_dir = tmp_path / "revoked_voice"
    rev_dir.mkdir()
    ev = rev_dir / "signed.txt"
    ev.write_text("Signed by test speaker.\n")
    rec_path = consent.init(rev_dir, "Test Speaker", "self", "Test Speaker", ["tts_clone"], "signed.txt")
    consent.revoke(rec_path)
    with pytest.raises(consent.ConsentError):
        consent.verify(rec_path, "tts_clone")

    cli_rev = run_cli(
        ["consent", "verify", "--record", str(rec_path), "--purpose", "tts_clone"],
        zoe_home=isolated_zoe_home,
    )
    assert cli_rev.returncode != 0

    exp_dir = tmp_path / "expired_voice"
    exp_dir.mkdir()
    (exp_dir / "signed.txt").write_text("Signed.\n")
    exp_rec = consent.init(
        exp_dir, "Test Speaker", "self", "Test Speaker", ["tts_clone"], "signed.txt", expires="2020-01-01"
    )
    with pytest.raises(consent.ConsentError):
        consent.verify(exp_rec, "tts_clone")

    # 3. VocalBank without consent warns and falls back (never loads unconsented wavs)
    unconsented_samples = tmp_path / "unconsented_samples"
    unconsented_samples.mkdir()
    sf.write(str(unconsented_samples / "laugh_01.wav"), np.zeros(2400, dtype=np.float32), 24000)
    with pytest.warns(UserWarning):
        vb = VocalBank(unconsented_samples)
    assert vb.samples == {}

    # 4. MCP verifies consent status and rejects unconsented reference voice and protected-dir path without accessing Amanda_Askell_Audio audio
    tools_res = _unwrap_result(mcp_client.request("tools/list", {}, req_id=6601))
    schemas = {t["name"]: t.get("inputSchema", {}) for t in tools_res["tools"]}

    mcp_consent = _unwrap_result(mcp_client.call_tool("zoe_voice_consent_status", {}))
    assert mcp_consent.get("isError") is False
    consent_sc = mcp_consent.get("structuredContent", {})
    assert consent_sc.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    consent_blob = json.dumps(consent_sc).lower()
    assert "amanda_askell_audio" in consent_blob or "protected" in consent_blob

    mcp_actor = _unwrap_result(mcp_client.call_tool("zoe_voice_speak", {"text": "Hi", "voice": "actor"}))
    assert mcp_actor.get("isError") is True
    actor_msg = " ".join(c.get("text", "") for c in mcp_actor.get("content", [])).lower()
    assert any(tok in actor_msg for tok in ("consent", "blocked", "actor", "voice", "missing", "not found")), mcp_actor

    conv_schema = schemas["zoe_voice_atari_convert"]
    conv_in = _pick_key(conv_schema, ("in_path", "midi_path", "input_path", "src"), "in_path")
    conv_out = _pick_key(conv_schema, ("out_path", "out_midi", "output_path", "dst"), "out_path")
    mcp_prot = _unwrap_result(
        mcp_client.call_tool(
            "zoe_voice_atari_convert",
            {conv_in: str(PROTECTED_AUDIO_DIR / "probe.wav"), conv_out: str(tmp_path / "never.mid")},
        )
    )
    assert mcp_prot.get("isError") is True
    assert mcp_prot.get("content")

    if before_protected is not None:
        assert snapshot_dir_stat(PROTECTED_AUDIO_DIR) == before_protected


@pytest.mark.tier4
@pytest.mark.m1
@pytest.mark.m4
def test_tier4_repository_boundaries_and_offline_cpu_monorepo_absent(
    isolated_zoe_home: Path, tmp_path: Path
) -> None:
    """Verify offline CPU boundary compliance via process-scoped strace, vendored phonetics, and read-only refs."""
    atari_before = snapshot_dir_stat(ATARI_MIDI_DIR) if ATARI_MIDI_DIR.exists() else None
    prot_before = snapshot_dir_stat(PROTECTED_AUDIO_DIR) if PROTECTED_AUDIO_DIR.exists() else None

    forbidden = (MONOREPO_DIR, ATARI_MIDI_DIR, PROTECTED_AUDIO_DIR)
    allowed_writes = (tmp_path, isolated_zoe_home, Path(tempfile.gettempdir()))

    runs = [
        (
            "say_nonexistent",
            ["say", "-v", "zoe-native", "Offline vendored phonetics check."],
            tmp_path / "offline_nomonorepo.wav",
            {"ZOE_MONOREPO": "/nonexistent_monorepo_mount", "CUDA_VISIBLE_DEVICES": ""},
        ),
        (
            "body_nonexistent",
            ["body", "-v", "zoe-body", "Offline physical tract check."],
            tmp_path / "offline_body.wav",
            {"ZOE_MONOREPO": "/nonexistent_monorepo_mount", "CUDA_VISIBLE_DEVICES": ""},
        ),
        (
            "say_unset",
            ["say", "-v", "zoe-native", "Default vendored phonetics check."],
            tmp_path / "default_vendored.wav",
            {"ZOE_MONOREPO": None, "CUDA_VISIBLE_DEVICES": ""},
        ),
        (
            "sing_nonexistent",
            ["sing", "hello", "-v", "zoe-native", "--no-spatial"],
            tmp_path / "offline_sing.wav",
            {"ZOE_MONOREPO": "/nonexistent_monorepo_mount", "CUDA_VISIBLE_DEVICES": ""},
        ),
    ]

    for label, base_args, out_wav, env_extra in runs:
        trace_path = tmp_path / f"trace_{label}.log"
        res = run_cli_traced(
            [*base_args, "-o", str(out_wav), "-q", "--json"],
            trace_path=trace_path,
            zoe_home=isolated_zoe_home,
            env_extra=env_extra,
        )
        assert res.returncode == 0, f"{label} failed: {res.stderr}"
        assert_valid_wav(out_wav, min_duration_s=0.1)
        assert_strace_boundary(
            trace_path,
            witness_path=out_wav,
            forbidden_dirs=forbidden,
            allowed_write_roots=allowed_writes,
        )

    # Verify in isolated Python subprocesses that vendored zoe_voice._phonetics is used when ZOE_MONOREPO is unset or nonexistent
    for monorepo_val in (None, "/nonexistent_monorepo_mount"):
        sub_env = os.environ.copy()
        sub_env["ZOE_VOICE_HOME"] = str(isolated_zoe_home)
        sub_env["CUDA_VISIBLE_DEVICES"] = ""
        if monorepo_val is None:
            sub_env.pop("ZOE_MONOREPO", None)
        else:
            sub_env["ZOE_MONOREPO"] = monorepo_val
        py_res = subprocess.run(
            [str(VENV_PYTHON), "-c", "import zoe_voice.native as n; print(n.phonetics().__name__)"],
            cwd=str(REPO_ROOT),
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert py_res.returncode == 0, py_res.stderr
        assert py_res.stdout.strip() == "zoe_voice._phonetics"

    # Verify with an isolated mock monorepo that zoe-voice treats ZOE_MONOREPO strictly read-only (zero __pycache__ writes)
    mock_monorepo = tmp_path / "mock_monorepo"
    mock_gem = mock_monorepo / "guiai-lab" / "guiai" / "gem"
    mock_gem.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "zoe_voice" / "_phonetics.py", mock_gem / "zoe_phonetics.py")
    mock_before = snapshot_dir_stat(mock_monorepo)

    mock_wav = tmp_path / "mock_mono.wav"
    mock_res = run_cli_traced(
        ["say", "-v", "zoe-native", "Read-only monorepo fixture check.", "-o", str(mock_wav), "-q", "--json"],
        trace_path=tmp_path / "trace_mock_mono.log",
        zoe_home=isolated_zoe_home,
        env_extra={"ZOE_MONOREPO": str(mock_monorepo), "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": None},
    )
    assert mock_res.returncode == 0, mock_res.stderr
    assert_valid_wav(mock_wav, min_duration_s=0.1)
    assert snapshot_dir_stat(mock_monorepo) == mock_before
    assert not (mock_gem / "__pycache__").exists()
    assert_strace_boundary(
        tmp_path / "trace_mock_mono.log",
        witness_path=mock_wav,
        forbidden_dirs=forbidden,
        allowed_write_roots=allowed_writes,
    )

    if atari_before is not None:
        assert snapshot_dir_stat(ATARI_MIDI_DIR) == atari_before
    if prot_before is not None:
        assert snapshot_dir_stat(PROTECTED_AUDIO_DIR) == prot_before
