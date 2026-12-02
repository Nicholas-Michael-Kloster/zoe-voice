"""Tier 5 white-box adversarial regression tests covering T5-GAP-1..16, T5-R4-GAP-1..6, T5-R5-GAP-1..5, T5-R6-GAP-1..5, T5-R7-GAP-1..5, T5-R8-GAP-1..3, T5-R9-GAP-1..3, T5-R10-GAP-1..3, T5-R11-GAP-1..3, T5-R12-GAP-1..3, and T5-R13-GAP-1..3."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from urllib.parse import urlparse

import mido
import numpy as np
import pytest
import soundfile as sf

from zoe_voice import anatomy, atari_midi, backends, consent, cymatics, dsp, engine, mcp_server, midi_io, mood, native, paths, score, singing, synth, vocalizer, voices
from zoe_voice.dsp import SR
from zoe_voice.engine import Zoe
from zoe_voice.studio import HONEST_IDENTITY, create_studio_server
from zoe_voice.vocalizer import VocalBank

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
VENV_CLI = REPO_ROOT / ".venv" / "bin" / "zoe-voice"


def _http_req(
    url: str,
    method: str = "GET",
    payload: dict | bytes | None = None,
    timeout: float = 20.0,
) -> tuple[int, str, bytes]:
    headers: dict[str, str] = {}
    data: bytes | None = None
    if isinstance(payload, dict):
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif isinstance(payload, (bytes, bytearray)):
        data = bytes(payload)
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", "") if exc.headers else "", exc.read()


@pytest.fixture
def studio(tmp_path: Path):
    home = tmp_path / "studio_t5_home"
    (home / "voices").mkdir(parents=True)
    (home / "samples").mkdir(parents=True)
    srv = create_studio_server(host="127.0.0.1", port=0, state_dir=home)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        yield base, home
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_t5_gap1_cli_sing_forwards_animal_and_custom_genomes_and_rejects_bad_voices(tmp_path: Path) -> None:
    home = tmp_path / "cli_sing_home"
    voices_dir = home / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    (voices_dir / "custom_high_native.json").write_text(
        json.dumps({"name": "custom_high_native", "backend": "native", "genome": {"pitch_hz": 360.0, "tract": 0.85}}),
        encoding="utf-8",
    )
    (voices_dir / "custom_low_body.json").write_text(
        json.dumps({"name": "custom_low_body", "backend": "anatomy", "genome": {"fold_pitch_hz": 125.0, "tract_length_cm": 21.0}}),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(home)

    def _run_sing(voice: str, out_wav: Path) -> subprocess.CompletedProcess:
        cmd = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
        cmd += ["sing", "hello", "-v", voice, "--no-spatial", "-o", str(out_wav), "--json"]
        return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60)

    def _read(p: Path) -> np.ndarray:
        arr, _ = sf.read(str(p), dtype="float32")
        return arr

    w_nat = tmp_path / "nat.wav"
    w_cat = tmp_path / "cat.wav"
    w_cust_nat = tmp_path / "cust_nat.wav"
    w_body = tmp_path / "body.wav"
    w_bcat = tmp_path / "bcat.wav"
    w_cust_body = tmp_path / "cust_body.wav"

    assert _run_sing("zoe-native", w_nat).returncode == 0
    assert _run_sing("animal:cat", w_cat).returncode == 0
    assert _run_sing("custom_high_native", w_cust_nat).returncode == 0
    assert _run_sing("zoe-body", w_body).returncode == 0
    assert _run_sing("body-animal:cat", w_bcat).returncode == 0
    assert _run_sing("custom_low_body", w_cust_body).returncode == 0

    for alias in ("native", "anatomy", "body"):
        w_al = tmp_path / f"alias_{alias}.wav"
        r_al = _run_sing(alias, w_al)
        assert r_al.returncode == 0, r_al.stderr

    a_nat, a_cat, a_cnat = _read(w_nat), _read(w_cat), _read(w_cust_nat)
    n1 = min(len(a_nat), len(a_cat))
    assert float(np.max(np.abs(a_nat[:n1] - a_cat[:n1]))) > 1e-3
    n2 = min(len(a_nat), len(a_cnat))
    assert float(np.max(np.abs(a_nat[:n2] - a_cnat[:n2]))) > 1e-3

    a_body, a_bcat, a_cbody = _read(w_body), _read(w_bcat), _read(w_cust_body)
    n3 = min(len(a_body), len(a_bcat))
    assert float(np.max(np.abs(a_body[:n3] - a_bcat[:n3]))) > 1e-3
    n4 = min(len(a_body), len(a_cbody))
    assert float(np.max(np.abs(a_body[:n4] - a_cbody[:n4]))) > 1e-3

    for bad_voice in ("nonexistent_voice_xyz", "synth:atari-psg"):
        r_bad = _run_sing(bad_voice, tmp_path / "bad.wav")
        assert r_bad.returncode != 0
        assert "Traceback" not in (r_bad.stdout + r_bad.stderr)


def test_t5_gap2_playwright_gene_slider_sync_and_preset_preservation(studio) -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    base, home = studio

    (home / "voices" / "my_custom_whale.json").write_text(
        json.dumps({"name": "my_custom_whale", "backend": "anatomy", "genome": {"fold_pitch_hz": 162.0}}),
        encoding="utf-8",
    )

    code, _, raw = _http_req(f"{base}/api/status")
    assert code == 200
    st = json.loads(raw)
    by_name = {v["name"]: v for v in st["voices"]}
    assert by_name["animal:cat"]["genome"]["pitch_hz"] == pytest.approx(272.0, abs=0.01)
    assert by_name["body-animal:whale"]["genome"]["fold_pitch_hz"] == pytest.approx(148.0, abs=0.01)
    assert by_name["my_custom_whale"]["genome"]["fold_pitch_hz"] == pytest.approx(162.0, abs=0.01)

    console_errors: list[str] = []
    page_errors: list[str] = []

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox"],
        )
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto(base, wait_until="domcontentloaded")
            page.locator('#voice-select option[value="animal:cat"]').wait_for(state="attached", timeout=8000)

            # 1. Select animal:cat -> slider reflects 272.00; Perform does NOT send genes override
            page.locator("#voice-select").select_option(value="animal:cat")
            assert float(page.locator("#gene-pitch_hz").input_value()) == pytest.approx(272.0, abs=0.05)
            assert page.locator("#gval-pitch_hz").inner_text() == "272.00"

            with page.expect_response(lambda r: r.url.endswith("/api/perform") and r.request.method == "POST") as resp_cat:
                page.get_by_role("button", name="Perform").click()
            req_cat = resp_cat.value.request.post_data_json
            assert not req_cat.get("genes")

            # 2. Select body-animal:whale -> slider reflects 148.00
            page.locator("#voice-select").select_option(value="body-animal:whale")
            assert float(page.locator("#gene-fold_pitch_hz").input_value()) == pytest.approx(148.0, abs=0.05)
            assert page.locator("#gval-fold_pitch_hz").inner_text() == "148.00"

            # 3. Select custom saved anatomy voice -> slider reflects 162.00
            page.locator("#voice-select").select_option(value="my_custom_whale")
            assert float(page.locator("#gene-fold_pitch_hz").input_value()) == pytest.approx(162.0, abs=0.05)
            assert page.locator("#gval-fold_pitch_hz").inner_text() == "162.00"

            # 4. Switch back to zoe-native -> slider reflects 232.00 and Perform persists human genes
            page.locator("#voice-select").select_option(value="zoe-native")
            assert float(page.locator("#gene-pitch_hz").input_value()) == pytest.approx(232.0, abs=0.05)
            assert page.locator("#gval-pitch_hz").inner_text() == "232.00"
            with page.expect_response(lambda r: r.url.endswith("/api/perform") and r.request.method == "POST") as resp_nat:
                page.get_by_role("button", name="Perform").click()
            req_nat = resp_nat.value.request.post_data_json
            assert req_nat["genes"]["pitch_hz"] == pytest.approx(232.0, abs=0.05)

            assert console_errors == []
            assert page_errors == []
        finally:
            browser.close()


def test_t5_gap3_mcp_consent_status_dynamic_protected_dirs(monkeypatch, tmp_path: Path) -> None:
    sess = mcp_server.ZoeMcpSession()

    monkeypatch.setattr(paths, "PROTECTED_DIRS", [])
    consent._protected_hashes.cache_clear()
    res_empty = mcp_server.tool_zoe_voice_consent_status(sess, {})
    assert res_empty["protected_audio_blocked"] is False
    assert res_empty["protected_dirs"] == []

    prot_dir = tmp_path / "prot_audio"
    prot_dir.mkdir()
    (prot_dir / "sample.wav").write_bytes(b"RIFF0000WAVEfmt ")
    monkeypatch.setattr(paths, "PROTECTED_DIRS", [prot_dir])
    consent._protected_hashes.cache_clear()
    res_pop = mcp_server.tool_zoe_voice_consent_status(sess, {})
    assert res_pop["protected_audio_blocked"] is True
    assert len(res_pop["protected_dirs"]) == 1


def test_t5_gap4_studio_strict_seed_and_bool_flag_validation(studio) -> None:
    base, _ = studio

    for bad_seed in (True, False, 1.5, -1, "0", None):
        for ep, base_body in (
            ("/api/perform", {"text": "hi", "voice": "zoe-native"}),
            ("/api/vocal", {"vocal": "laugh", "voice": "zoe-native"}),
            ("/api/sing", {"song": "vowels", "voice": "zoe-native"}),
        ):
            c, _, raw = _http_req(f"{base}{ep}", "POST", {**base_body, "seed": bad_seed})
            assert c == 400, f"expected 400 for {ep} seed={bad_seed!r}, got {c}: {raw!r}"
            d = json.loads(raw)
            assert d["honest_identity"] == HONEST_IDENTITY
            assert "policy" in d

    for ep, flag_body in (
        ("/api/perform", {"text": "hi", "spatial_3d": "false"}),
        ("/api/perform", {"text": "hi", "spatial_3d": 1}),
        ("/api/perform", {"text": "hi", "respond": "false"}),
        ("/api/sing", {"song": "vowels", "spatial_3d": "true"}),
        ("/api/sing", {"song": "vowels", "harmony": "false"}),
        ("/api/export-midi", {"score": "hi", "atari_clean": "false"}),
    ):
        c, _, raw = _http_req(f"{base}{ep}", "POST", flag_body)
        assert c == 400, f"expected 400 for {ep} {flag_body!r}, got {c}: {raw!r}"
        d = json.loads(raw)
        assert d["honest_identity"] == HONEST_IDENTITY
        assert "policy" in d


def test_t5_gap5_studio_slowloris_oversized_post_deadline(studio) -> None:
    base, _ = studio
    parsed = urlparse(base)
    assert parsed.hostname and parsed.port

    t0 = time.monotonic()
    sock = socket.create_connection((parsed.hostname, parsed.port), timeout=5.0)
    try:
        hdr = (
            f"POST /api/perform HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{parsed.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 5000000\r\n"
            f"\r\n"
        ).encode("ascii")
        sock.sendall(hdr)
        sock.settimeout(0.5)
        for _ in range(40):
            try:
                sock.sendall(b"x")
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
            time.sleep(0.05)
        chunks = []
        while True:
            try:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
            except (TimeoutError, OSError):
                break
        elapsed = time.monotonic() - t0
        raw_resp = b"".join(chunks)
        assert elapsed <= 3.0, f"Slowloris oversized POST took {elapsed:.2f}s"
        assert b"413" in raw_resp or raw_resp == b""
    finally:
        sock.close()

    # Server remains healthy afterward
    code, _, raw = _http_req(f"{base}/api/status")
    assert code == 200
    assert json.loads(raw)["honest_identity"] == HONEST_IDENTITY


def test_t5_gap6_studio_missing_kokoro_returns_503(studio, monkeypatch, tmp_path: Path) -> None:
    base, _ = studio
    monkeypatch.setattr(backends, "KOKORO_MODEL", tmp_path / "missing_kokoro.onnx")
    monkeypatch.setattr(backends, "_KOKORO", None)

    code, _, raw = _http_req(f"{base}/api/perform", "POST", {"text": "hi", "voice": "zoe"})
    assert code == 503, f"expected 503, got {code}: {raw!r}"
    d = json.loads(raw)
    assert "kokoro model missing" in d["error"].lower()
    assert d["honest_identity"] == HONEST_IDENTITY
    assert "policy" in d and "state" in d


def test_t5_gap7_extreme_bpm_duration_bounds() -> None:
    parts = singing.partition_note_phonemes(["S", "IY"], 0.05)
    assert abs(sum(d for _, d, _ in parts) - 0.05) < 1e-6

    # Built-in song "zoe" is 21.0 beats -> 2.10s at 600 BPM + 0.19s SIL = 2.29s
    for backend in ("native", "anatomy"):
        res = singing.sing_song("zoe", backend=backend, bpm=600.0, spatial_3d=False, seed=0)
        dur = len(res["audio"]) / float(res["sr"])
        assert np.all(np.isfinite(res["audio"]))
        assert abs(dur - 2.29) <= 0.15 * 2.29, f"{backend} 600 BPM drift: dur={dur:.4f}s (expected ~2.29s)"


def test_t5_gap8_score_sing_nonfinite_literal_text_roundtrip() -> None:
    for w in ("infinity", "nan", "inf", "-inf", "+5", "1e5"):
        markup = score.to_markup([score.Sing(text=w)])
        parsed = score.parse(markup)
        assert parsed == [score.Sing(text=w)], f"round-trip failed for {w!r}: {markup!r} -> {parsed!r}"

    assert score.parse("[sing infinity]") == [score.Sing(text="infinity")]
    assert score.parse("[sing nan]") == [score.Sing(text="nan")]
    assert score.parse("[sing inf]") == [score.Sing(text="inf")]
    assert score.parse("[sing 1e5]") == [score.Sing(text="1e5")]

    for bad in ("[sing note=inf]", "[sing beats=nan]", "[sing bpm=inf]", "[sing 64 inf hello]"):
        with pytest.raises(ValueError):
            score.parse(bad)


def test_t5_gap10_vocalbank_blocks_unlisted_protected_files_and_symlinks(monkeypatch, tmp_path: Path) -> None:
    prot_dir = tmp_path / "prot_dir"
    prot_dir.mkdir()
    prot_wav = prot_dir / "prot.wav"
    t = np.linspace(0.0, 0.2, int(SR * 0.2), endpoint=False, dtype=np.float32)
    sf.write(str(prot_wav), 0.2 * np.sin(2.0 * np.pi * 330.0 * t), SR)

    monkeypatch.setattr(paths, "PROTECTED_DIRS", [prot_dir])
    consent._protected_hashes.cache_clear()

    bank_dir = tmp_path / "sample_bank"
    bank_dir.mkdir()
    (bank_dir / "evidence.txt").write_text("Self consent.", encoding="utf-8")
    consent.init(
        bank_dir,
        speaker="Self",
        relationship="self",
        granted_by="Self",
        scope=["vocal_samples"],
        evidence="evidence.txt",
        refs=[],
        expires="2099-12-31",
    )
    # Unlisted byte-identical copy and symlink
    (bank_dir / "laugh_01.wav").write_bytes(prot_wav.read_bytes())
    (bank_dir / "sigh_01.wav").symlink_to(prot_wav)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vb = VocalBank(bank_dir)

    assert vb.samples == {}
    assert any("protected" in str(w.message).lower() for w in caught)


def test_t5_gap11_mcp_and_voices_reject_voice_path_traversal(monkeypatch, tmp_path: Path) -> None:
    voices_dir = tmp_path / "isolated_voices"
    voices_dir.mkdir()
    evil_json = tmp_path / "evil.json"
    evil_json.write_text(json.dumps({"backend": "synth", "preset": "atari-psg"}), encoding="utf-8")

    monkeypatch.setattr(voices, "VOICES_DIR", voices_dir)
    monkeypatch.setattr(mcp_server, "VOICES_DIR", voices_dir)

    rel_evil = os.path.relpath(tmp_path / "evil", start=voices_dir)
    bad_voices = [rel_evil, "../evil", str(tmp_path / "evil"), "a\\b", "evil\x00name"]

    for bv in bad_voices:
        with pytest.raises(ValueError):
            voices.load(bv)

    sess = mcp_server.ZoeMcpSession()
    tool_cases = [
        ("zoe_voice_speak", {"text": "hi"}),
        ("zoe_voice_trigger_vocal", {"vocal": "laugh"}),
        ("zoe_voice_anatomy_xray", {"text": "hi"}),
        ("zoe_voice_export_midi", {"score": "hi"}),
        ("zoe_voice_consent_status", {}),
    ]
    for bv in bad_voices:
        for tname, base_args in tool_cases:
            resp = mcp_server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tname, "arguments": {**base_args, "voice": bv}},
                },
                sess,
            )
            assert resp is not None
            assert resp["result"]["isError"] is True, f"Expected isError=True for {tname} voice={bv!r}"


def test_t5_gap12_studio_sing_resolves_custom_saved_native_and_anatomy_voices(studio) -> None:
    base, home = studio

    (home / "voices" / "my_custom_native.json").write_text(
        json.dumps({"name": "my_custom_native", "backend": "native", "genome": {"pitch_hz": 360.0, "tract": 0.85}}),
        encoding="utf-8",
    )
    (home / "voices" / "my_custom_body.json").write_text(
        json.dumps({"name": "my_custom_body", "backend": "anatomy", "genome": {"fold_pitch_hz": 145.0, "tract_length_cm": 20.5}}),
        encoding="utf-8",
    )

    c_def_n, _, b_def_n = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "zoe-native", "spatial_3d": False, "seed": 0})
    c_cus_n, _, b_cus_n = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "my_custom_native", "spatial_3d": False, "seed": 0})
    assert c_def_n == 200 and c_cus_n == 200, (b_def_n, b_cus_n)
    w_def_n, _ = sf.read(io.BytesIO(base64.b64decode(json.loads(b_def_n)["audio_b64"])), dtype="float32")
    w_cus_n, _ = sf.read(io.BytesIO(base64.b64decode(json.loads(b_cus_n)["audio_b64"])), dtype="float32")
    assert float(np.max(np.abs(w_def_n[: min(len(w_def_n), len(w_cus_n))] - w_cus_n[: min(len(w_def_n), len(w_cus_n))]))) > 1e-3

    c_def_b, _, b_def_b = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "zoe-body", "spatial_3d": False, "seed": 0})
    c_cus_b, _, b_cus_b = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "my_custom_body", "spatial_3d": False, "seed": 0})
    assert c_def_b == 200 and c_cus_b == 200, (b_def_b, b_cus_b)
    d_cus_b = json.loads(b_cus_b)
    assert d_cus_b["backend"] == "anatomy"
    w_def_b, _ = sf.read(io.BytesIO(base64.b64decode(json.loads(b_def_b)["audio_b64"])), dtype="float32")
    w_cus_b, _ = sf.read(io.BytesIO(base64.b64decode(d_cus_b["audio_b64"])), dtype="float32")
    assert float(np.max(np.abs(w_def_b[: min(len(w_def_b), len(w_cus_b))] - w_cus_b[: min(len(w_def_b), len(w_cus_b))]))) > 1e-3

    # Unsupported backend voice still returns clean 400
    c_bad, _, _ = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "zoe"})
    assert c_bad == 400


def test_t5_gap13_midi_import_ignores_nonfinite_sing_markers(tmp_path: Path) -> None:
    for marker in ("SING note=64 beats=1 bpm=inf", "SING note=64 beats=nan bpm=100"):
        mid_p = tmp_path / "nonfinite_sing.mid"
        mid = mido.MidiFile(type=0, ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        tr.append(mido.MetaMessage("marker", text=marker, time=0))
        tr.append(mido.MetaMessage("lyrics", text="hello", time=0))
        tr.append(mido.Message("note_on", channel=0, note=64, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
        mid.save(str(mid_p))

        events = midi_io.import_midi(mid_p)
        assert any(isinstance(ev, score.Say) and ev.text == "hello" for ev in events)


def test_t5_gap14_anatomy_rejects_nonfinite_pitch_contour() -> None:
    with pytest.raises(ValueError, match="finite"):
        anatomy.synthesize("hi", pitch_contour_hz=np.array([200.0, float("nan"), 220.0]))
    with pytest.raises(ValueError, match="finite"):
        anatomy.synthesize("hi", pitch_contour_hz=lambda _t: float("inf"))


def test_t5_gap15_mcp_tpb_bounds_blend_zero_weights_and_low_sr_binaural(tmp_path: Path) -> None:
    # 1. MCP tpb <= 32767
    sess = mcp_server.ZoeMcpSession()
    r_exp = mcp_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "zoe_voice_export_midi", "arguments": {"score": "hello", "tpb": 40000}},
        },
        sess,
    )
    assert r_exp["result"]["isError"] is True
    assert "32767" in r_exp["result"]["structuredContent"]["error"]

    dummy_mid = tmp_path / "in.mid"
    midi_io.export([], dummy_mid)
    r_conv = mcp_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "zoe_voice_atari_convert", "arguments": {"in_path": str(dummy_mid), "tpb": 40000}},
        },
        sess,
    )
    assert r_conv["result"]["isError"] is True
    assert "32767" in r_conv["result"]["structuredContent"]["error"]

    # 2. Zero-sum / negative blend weights fail cleanly without ZeroDivisionError
    with pytest.raises(ValueError, match="> 0"):
        voices.blend({"bf_emma": 0.0, "af_heart": 0.0})
    with pytest.raises(ValueError, match=">= 0"):
        voices.blend({"bf_emma": -1.0, "af_heart": 2.0})
    with pytest.raises(ValueError, match="> 0"):
        backends.KokoroBackend({"bf_emma": 0.0})

    cmd = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "blend_home")
    r_cli = subprocess.run(
        cmd + ["blend", "bf_emma:0", "af_heart:0"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_cli.returncode != 0
    assert "Traceback" not in (r_cli.stdout + r_cli.stderr)
    assert "ZeroDivisionError" not in (r_cli.stdout + r_cli.stderr)

    # 3. spatialize_binaural_3d handles low sample rates cleanly without scipy butter ValueError
    st_low = singing.spatialize_binaural_3d(np.zeros(500, dtype=np.float32), sr=2000, azimuth_deg=30.0)
    assert st_low.shape == (500, 2)
    assert np.all(np.isfinite(st_low))
    with pytest.raises(ValueError):
        singing.spatialize_binaural_3d(np.zeros(500, dtype=np.float32), sr=0)


def test_t5_gap16_native_phonetics_does_not_write_bytecode_to_zoe_monorepo(tmp_path: Path) -> None:
    """Loading phonetics from a writable $ZOE_MONOREPO must never emit __pycache__/*.pyc files."""
    mock_mono = tmp_path / "mock_monorepo"
    gem_dir = mock_mono / "guiai-lab" / "guiai" / "gem"
    gem_dir.mkdir(parents=True, exist_ok=True)
    src_phon = gem_dir / "zoe_phonetics.py"
    shutil.copy2(REPO_ROOT / "zoe_voice" / "_phonetics.py", src_phon)

    before_entries = sorted(str(p.relative_to(mock_mono)) for p in mock_mono.rglob("*"))
    before_stat = (src_phon.stat().st_mtime_ns, src_phon.stat().st_size)

    env = os.environ.copy()
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env["ZOE_MONOREPO"] = str(mock_mono)
    env["CUDA_VISIBLE_DEVICES"] = ""

    script = (
        "import sys; "
        "assert not sys.dont_write_bytecode; "
        "from zoe_voice import native; "
        "mod = native.phonetics(); "
        "assert mod.__name__ == 'zoe_phonetics_native'; "
        "assert not sys.dont_write_bytecode; "
        "wav = native.synthesize('hello'); "
        "assert len(wav) > 0; "
        "print('OK')"
    )
    res = subprocess.run(
        [str(VENV_PYTHON), "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"

    after_entries = sorted(str(p.relative_to(mock_mono)) for p in mock_mono.rglob("*"))
    after_stat = (src_phon.stat().st_mtime_ns, src_phon.stat().st_size)
    assert after_entries == before_entries, f"Unexpected entries created in mock_monorepo: {after_entries}"
    assert after_stat == before_stat
    assert not (gem_dir / "__pycache__").exists()
    assert not list(mock_mono.rglob("*.pyc"))


def test_t5_r4_gap1_anatomy_rejects_nonfinite_and_nonpositive_inputs() -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", pitch_hz=bad)
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", rate=bad)
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", smile=bad)
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", g={"fold_pitch_hz": bad})
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", g={"fold_adduction": bad})
        with pytest.raises(ValueError):
            anatomy.synth_vocal("laugh", 90, bad)
        with pytest.raises(ValueError):
            anatomy.synth_vocal("laugh", bad, 220.0)

    for non_pos in (0.0, -10.0):
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", pitch_hz=non_pos)
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", rate=non_pos)
        with pytest.raises(ValueError):
            anatomy.synthesize("hi", g={"tract_length_cm": non_pos})
        with pytest.raises(ValueError):
            anatomy.synth_vocal("laugh", 90, non_pos)

    # Negative fold_adduction and smile remain valid when finite
    wav = anatomy.synthesize("hi", smile=-0.2, g={"fold_adduction": -0.10})
    assert len(wav) > 0 and np.all(np.isfinite(wav))


def test_t5_r4_gap2_custom_voice_dir_and_samples_containment(studio, monkeypatch, tmp_path: Path) -> None:
    base, home = studio

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    t = np.linspace(0.0, 0.2, int(SR * 0.2), endpoint=False, dtype=np.float32)
    sf.write(str(outside_dir / "laugh_01.wav"), 0.2 * np.sin(2.0 * np.pi * 440.0 * t), SR)
    (outside_dir / "evidence.txt").write_text("Outside evidence.", encoding="utf-8")
    consent.init(
        outside_dir,
        speaker="Out",
        relationship="self",
        granted_by="Out",
        scope=["tts_clone", "vocal_samples"],
        evidence="evidence.txt",
        refs=[],
        expires="2099-12-31",
    )

    voices_dir = tmp_path / "iso_voices"
    samples_dir = tmp_path / "iso_samples"
    voices_dir.mkdir()
    samples_dir.mkdir()
    monkeypatch.setattr(voices, "VOICES_DIR", voices_dir)
    monkeypatch.setattr(voices, "SAMPLES_DIR", samples_dir)
    monkeypatch.setattr(engine, "SAMPLES_DIR", samples_dir)

    bad_targets = [
        str(outside_dir),
        "../../outside_dir",
        "../outside_dir",
        "bad\\path",
        "bad\x00path",
        ".",
        "~/outside_dir",
    ]
    # Also test symlink escape from inside voices_dir / samples_dir
    (voices_dir / "sym_dir").symlink_to(outside_dir)
    (samples_dir / "sym_samples").symlink_to(outside_dir)
    (home / "voices" / "sym_dir").symlink_to(outside_dir)
    (home / "samples" / "sym_samples").symlink_to(outside_dir)

    for idx, bad_dir in enumerate(bad_targets + ["sym_dir"]):
        vname = f"escape_ref_{idx}"
        spec = {
            "name": vname,
            "backend": "reference",
            "dir": bad_dir,
            "engine_cmd": "echo nope",
        }
        (voices_dir / f"{vname}.json").write_text(json.dumps(spec), encoding="utf-8")
        (home / "voices" / f"{vname}.json").write_text(json.dumps(spec), encoding="utf-8")

        with pytest.raises(ValueError):
            voices.load(vname)
        c, _, _ = _http_req(f"{base}/api/perform", "POST", {"voice": vname, "text": "hi"})
        assert c == 400, f"expected 400 for dir={bad_dir!r}, got {c}"

    for idx, bad_samp in enumerate(bad_targets + ["sym_samples"]):
        vname = f"escape_samp_{idx}"
        spec = {
            "name": vname,
            "backend": "native",
            "samples": bad_samp,
        }
        (voices_dir / f"{vname}.json").write_text(json.dumps(spec), encoding="utf-8")
        (home / "voices" / f"{vname}.json").write_text(json.dumps(spec), encoding="utf-8")

        with pytest.raises(ValueError):
            voices.load(vname)
        with pytest.raises(ValueError):
            engine.Renderer(spec)
        c1, _, _ = _http_req(f"{base}/api/perform", "POST", {"voice": vname, "text": "hi"})
        assert c1 == 400, f"expected 400 for /api/perform samples={bad_samp!r}, got {c1}"
        c2, _, _ = _http_req(f"{base}/api/vocal", "POST", {"voice": vname, "vocal": "laugh"})
        assert c2 == 400, f"expected 400 for /api/vocal samples={bad_samp!r}, got {c2}"

    # Valid relative subfolder inside samples_dir/voices_dir continues to work
    valid_sub = home / "samples" / "nested" / "custom"
    valid_sub.mkdir(parents=True)
    (home / "voices" / "valid_nested.json").write_text(
        json.dumps({"name": "valid_nested", "backend": "native", "samples": "nested/custom"}),
        encoding="utf-8",
    )
    c_ok, _, _ = _http_req(f"{base}/api/vocal", "POST", {"voice": "valid_nested", "vocal": "laugh"})
    assert c_ok == 200


def test_t5_r4_gap3_consent_verify_blocks_protected_evidence_and_symlinks(monkeypatch, tmp_path: Path) -> None:
    prot_dir = tmp_path / "prot_audio"
    prot_dir.mkdir()
    prot_ev = prot_dir / "clip.opus"
    prot_ev.write_bytes(b"OggS_fake_opus_payload")

    monkeypatch.setattr(paths, "PROTECTED_DIRS", [prot_dir])
    consent._protected_hashes.cache_clear()

    slot_dir = tmp_path / "slot"
    slot_dir.mkdir()
    cpath = slot_dir / "consent.json"

    for ev_val in (
        str(prot_ev),
        os.path.relpath(prot_ev, start=slot_dir),
    ):
        cpath.write_text(
            json.dumps(
                {
                    "speaker": "Test",
                    "relationship": "self",
                    "granted_by": "Test",
                    "date": "2026-01-01",
                    "scope": ["tts_clone"],
                    "evidence": ev_val,
                    "reference_audio": [],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(consent.ConsentError, match="protected"):
            consent.verify(cpath, "tts_clone")

    sym_ev = slot_dir / "sym_ev.txt"
    sym_ev.symlink_to(prot_ev)
    cpath.write_text(
        json.dumps(
            {
                "speaker": "Test",
                "relationship": "self",
                "granted_by": "Test",
                "date": "2026-01-01",
                "scope": ["tts_clone"],
                "evidence": "sym_ev.txt",
                "reference_audio": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(consent.ConsentError, match="protected"):
        consent.verify(cpath, "tts_clone")

    # Verify lexical check catches protected evidence even if file does not exist (before stat/is_file)
    cpath.write_text(
        json.dumps(
            {
                "speaker": "Test",
                "relationship": "self",
                "granted_by": "Test",
                "date": "2026-01-01",
                "scope": ["tts_clone"],
                "evidence": str(prot_dir / "nonexistent_evidence.txt"),
                "reference_audio": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(consent.ConsentError, match="protected"):
        consent.verify(cpath, "tts_clone")


def test_t5_r4_gap4_score_preserves_commas_in_sing_and_rest() -> None:
    events = [
        score.Sing(text="one,two", note=64, beats=1.0, bpm=104.0),
        score.Sing(text="alpha, beta, gamma", note=67, beats=2.0, bpm=120.0),
        score.Rest(ms=500, reason="hello, world"),
        score.Rest(ms=250, reason="500, breath, pause"),
    ]
    markup = score.to_markup(events)
    assert score.parse(markup) == events
    assert score.parse("[rest 500, hello, world]") == [score.Rest(ms=500, reason="hello, world")]


def test_t5_r4_gap5_midi_export_and_atari_convert_reject_tpb_and_tempo_overflow(tmp_path: Path) -> None:
    out_mid = tmp_path / "nonexistent_subdir" / "out.mid"
    with pytest.raises(ValueError, match="32767"):
        midi_io.export([], out_mid, tpb=40000)
    assert not out_mid.exists()
    assert not out_mid.parent.exists()

    with pytest.raises(ValueError, match="16777215"):
        midi_io.export([], out_mid, tempo_us=20_000_000)
    assert not out_mid.exists()
    assert not out_mid.parent.exists()

    in_mid = tmp_path / "valid.mid"
    midi_io.export([], in_mid, fmt=1, tpb=480)
    with pytest.raises(ValueError, match="32767"):
        atari_midi.convert_to_atari_type0(in_mid, out_mid, tpb=40000)
    assert not out_mid.exists()


def test_t5_r4_gap6_dsp_singing_cymatics_and_studio_velocity_boundaries(studio) -> None:
    base, _ = studio

    # 1. singing.synthesize_expressive_voice_note at sr=1500 with consonant onset
    for onset in ("S", "SH", "F", "T", "K", "P"):
        note = singing.synthesize_expressive_voice_note(60, 0.2, "AA", sr=1500, consonant_onset=onset)
        assert len(note) > 0 and np.all(np.isfinite(note))
    with pytest.raises(ValueError):
        singing.synthesize_expressive_voice_note(60, 0.2, "AA", sr=0, consonant_onset="S")

    # 2. cymatics.compute_formant_waterfall validation
    for bad_kwargs in (
        {"sr": 0},
        {"sr": -100},
        {"n_fft": 0},
        {"hop": 0},
        {"max_frames": 0},
        {"max_hz": 0.0},
    ):
        with pytest.raises(ValueError):
            cymatics.compute_formant_waterfall(np.zeros(2048), **bad_kwargs)

    # 3. dsp.vocode empty carrier / empty modulator
    with pytest.raises(ValueError):
        dsp.vocode(np.ones(2048), np.zeros(0))
    empty_out = dsp.vocode(np.zeros(0), np.ones(2048))
    assert len(empty_out) == 0 and empty_out.dtype == np.float32

    # 4. Studio /api/vocal rejects non-integer velocity (1.5, bool, string, negative)
    for bad_vel in (1.5, True, False, -1, "90", None):
        c, _, raw = _http_req(f"{base}/api/vocal", "POST", {"vocal": "laugh", "velocity": bad_vel})
        assert c == 400, f"expected 400 for velocity={bad_vel!r}, got {c}: {raw!r}"
        assert json.loads(raw)["honest_identity"] == HONEST_IDENTITY


def test_t5_r5_gap1_consent_strict_schema_blocks_string_scope_and_malformed_fields(monkeypatch, tmp_path: Path) -> None:
    prot_dir = tmp_path / "prot_audio"
    prot_dir.mkdir()
    prot_clip = prot_dir / "clip.opus"
    prot_clip.write_bytes(b"OggS_protected_opus_test_payload")

    monkeypatch.setattr(paths, "PROTECTED_DIRS", [prot_dir])
    consent._protected_hashes.cache_clear()

    base_dir = tmp_path / "consent_slot"
    base_dir.mkdir()
    ev = base_dir / "ev.txt"
    ev.write_text("Synthetic written consent.", encoding="utf-8")
    cpath = base_dir / "consent.json"

    def _base_rec(**overrides) -> dict:
        rec = {
            "speaker": "Test",
            "relationship": "self",
            "granted_by": "Test",
            "date": "2026-01-01",
            "scope": ["tts_clone"],
            "evidence": "ev.txt",
            "reference_audio": [],
            "expires": "2099-12-31",
        }
        rec.update(overrides)
        return rec

    # 1. String-substring scope bypasses and non-list/non-string scopes must raise ConsentError
    for bad_scope in (
        "not_tts_clone",
        "tts_clone_never_use_existing_public_recordings",
        "vocal_samples_never_use_existing_public_recordings",
        [123, "tts_clone"],
        [""],
    ):
        cpath.write_text(json.dumps(_base_rec(scope=bad_scope)), encoding="utf-8")
        with pytest.raises(consent.ConsentError):
            consent.verify(cpath, "tts_clone")

    # 2. Malformed root type, reference_audio, expires, and evidence raise ConsentError (never TypeError/ValueError)
    cpath.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    with pytest.raises(consent.ConsentError):
        consent.verify(cpath, "tts_clone")

    for bad_fields in (
        {"reference_audio": None},
        {"reference_audio": "clip.opus"},
        {"reference_audio": ["clip.opus"]},
        {"reference_audio": [{"path": ""}]},
        {"reference_audio": [{"path": None}]},
        {"expires": 20991231},
        {"expires": ""},
        {"expires": "not-a-date"},
        {"evidence": 123},
        {"evidence": "   "},
    ):
        cpath.write_text(json.dumps(_base_rec(**bad_fields)), encoding="utf-8")
        with pytest.raises(consent.ConsentError):
            consent.verify(cpath, "tts_clone")

    # 3. ReferenceBackend and VocalBank block string-scope PROTECTED_DIRS bypass attempts
    cpath.write_text(
        json.dumps(
            _base_rec(
                scope="tts_clone_never_use_existing_public_recordings",
                reference_audio=[
                    {
                        "path": str(prot_clip),
                        "transcript": "clip",
                        "sha256": consent.sha256(prot_clip),
                    }
                ],
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(consent.ConsentError):
        backends.ReferenceBackend({"engine_cmd": "echo {text}"}, base_dir)

    bank_dir = tmp_path / "bank_voice"
    bank_dir.mkdir()
    (bank_dir / "ev.txt").write_text("Synthetic written consent.", encoding="utf-8")
    (bank_dir / "laugh_01.wav").write_bytes(prot_clip.read_bytes())
    (bank_dir / "consent.json").write_text(
        json.dumps(
            _base_rec(
                scope="vocal_samples_never_use_existing_public_recordings",
            )
        ),
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        vb = VocalBank(bank_dir)
    assert vb.samples == {}


def test_t5_r5_gap2_native_rejects_nonfinite_and_invalid_genes_and_low_sr() -> None:
    pos_genes = (
        "pitch_hz", "rate", "tract", "f1", "f2", "f3", "f45",
        "bandwidth", "open_quotient", "speed_ratio", "nasal_hz",
        "purr_hz", "syrinx_ratio", "vibrato_hz",
    )
    nonneg_genes = (
        "breath", "jitter", "nasal", "brightness", "fricative", "melody",
        "purr", "syrinx", "whistle", "subharmonic", "vibrato",
    )

    for bad in (float("nan"), float("inf"), float("-inf"), True, False, "1.0"):
        with pytest.raises(ValueError):
            native.synthesize("hi", pitch_hz=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            native.synthesize("hi", rate=bad)  # type: ignore[arg-type]
        for gk in ("tract", "f1", "breath", "brightness", "vibrato"):
            with pytest.raises(ValueError):
                native.synthesize("hi", g={gk: bad})
            with pytest.raises(ValueError):
                backends.NativeBackend({gk: bad})

    for gk in pos_genes:
        for non_pos in (0.0, -0.5, float("nan")):
            with pytest.raises(ValueError):
                native.complete({gk: non_pos})

    for gk in nonneg_genes:
        with pytest.raises(ValueError):
            native.complete({gk: -0.1})
        with pytest.raises(ValueError):
            native.complete({gk: float("nan")})

    with pytest.raises(ValueError):
        native.complete({"rhotic": "false"})

    for bad_sr in (0, -100, True, False, 24000.5):
        with pytest.raises(ValueError):
            native.synthesize("hi", sr=bad_sr)  # type: ignore[arg-type]
    for bad_seed in (True, False, 1.5, "0"):
        with pytest.raises(ValueError):
            native.synthesize("hi", seed=bad_seed)  # type: ignore[arg-type]

    # Zero non-negative genes & low sample rates produce finite audio cleanly
    wav_zero = native.synthesize("hi", g={"breath": 0.0, "purr": 0.0, "melody": 0.0})
    assert len(wav_zero) > 0 and np.all(np.isfinite(wav_zero))
    for low_sr in (100, 1500):
        wav_low = native.synthesize("hi", sr=low_sr)
        assert len(wav_low) > 0 and np.all(np.isfinite(wav_low))


def test_t5_r5_gap3_cymatics_rejects_nonfinite_and_invalid_inputs() -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -0.2, True, False):
        with pytest.raises(ValueError):
            cymatics.chladni_sand_plate(2, 5, 2, 6, grid_size=16, sigma=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cymatics.phoneme_to_chladni_modes("IY", f0_hz=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cymatics.render_phoneme_cymatics("IY", f0_hz=bad, grid_size=16)  # type: ignore[arg-type]

    for bad_grid in (0, -16, True, False, 16.5, float("nan")):
        with pytest.raises(ValueError):
            cymatics.chladni_sand_plate(2, 5, 2, 6, grid_size=bad_grid)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            cymatics.render_phoneme_cymatics("IY", grid_size=bad_grid)  # type: ignore[arg-type]

    for bad_mode in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            cymatics.chladni_sand_plate(bad_mode, 5, 2, 6, grid_size=16)  # type: ignore[arg-type]


def test_t5_r5_gap4_vocalizer_synth_singing_dsp_boundary_guards() -> None:
    rng = np.random.default_rng(0)

    # 1. vocalizer.synth guards
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True):
        with pytest.raises(ValueError):
            vocalizer.synth("laugh", 90, 220.0, rng, fscale=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            vocalizer.synth("laugh", 90, bad, rng)  # type: ignore[arg-type]
    for bad_inten in (float("nan"), float("inf"), -5, True):
        with pytest.raises(ValueError):
            vocalizer.synth("laugh", bad_inten, 220.0, rng)  # type: ignore[arg-type]

    # 2. synth.synthesize_glass_harmonica & synth.synthesize_atari_psg guards
    for bad_dur in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True):
        with pytest.raises(ValueError):
            synth.synthesize_glass_harmonica(duration_s=bad_dur)  # type: ignore[arg-type]
    for bad_sr in (0, -10, True, False, 24000.5):
        with pytest.raises(ValueError):
            synth.synthesize_glass_harmonica(sr=bad_sr)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            synth.synthesize_atari_psg([], sr=bad_sr)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            synth.synthesize_atari_psg([(69, 0.5)], sr=bad_sr)  # type: ignore[arg-type]
    for bad_bpm in (0.0, -20.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            synth.synthesize_atari_psg([(69, 0.5)], bpm=bad_bpm)  # type: ignore[arg-type]

    # 3. singing.sing_song & singing.synthesize_choral sr guards + low-sr safety
    for bad_sr in (0, -10, True, False, 24000.5):
        with pytest.raises(ValueError):
            singing.sing_song("vowels", sr=bad_sr, spatial_3d=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            singing.synthesize_choral("zoe", sr=bad_sr)  # type: ignore[arg-type]

    low_sing = singing.sing_song("vowels", sr=1500, spatial_3d=True, seed=0)
    assert len(low_sing["audio"]) > 0 and np.all(np.isfinite(low_sing["audio"]))
    assert np.all(np.isfinite(low_sing["stereo"]))

    # 4. dsp.bandpass_noise low-sr clamp & validation
    bp = dsp.bandpass_noise(100, 500, 1000, rng, sr=200)
    assert bp.shape == (100,) and bp.dtype == np.float32 and np.all(np.isfinite(bp))
    for bad_args in (
        (100, 500, 1000, rng, 0),
        (100, 500, 1000, rng, True),
        (100, 0.0, 1000, rng, 24000),
        (100, 1000, 500, rng, 24000),
        (100, float("nan"), 1000, rng, 24000),
        (100, 500, float("inf"), rng, 24000),
        (-1, 500, 1000, rng, 24000),
    ):
        with pytest.raises(ValueError):
            dsp.bandpass_noise(*bad_args)


def test_t5_r5_gap5_studio_sing_bpm_bounds_and_strict_genes_bool_flags(studio) -> None:
    base, _ = studio

    # 1. /api/sing enforces 20.0 <= bpm <= 1000.0
    for bad_bpm in (0.1, 19.9, 1000.1, 10001.0):
        c, _, raw = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "bpm": bad_bpm})
        assert c == 400, f"expected 400 for bpm={bad_bpm!r}, got {c}: {raw!r}"
        d = json.loads(raw)
        assert d["honest_identity"] == HONEST_IDENTITY
        assert "bpm" in d["error"].lower()

    # Valid boundary BPMs succeed cleanly
    c_lo, _, b_lo = _http_req(f"{base}/api/sing", "POST", {"lyrics": "hi", "bpm": 20.0, "spatial_3d": False})
    assert c_lo == 200, b_lo
    c_hi, _, b_hi = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "bpm": 600.0, "spatial_3d": False})
    assert c_hi == 200, b_hi

    # 2. /api/perform rejects non-boolean strings/ints in dialect FLAGS / BODY_FLAGS
    for voice_name in ("zoe-native", "zoe-body"):
        for flag_payload in (
            {"rhotic": "false"},
            {"cot_caught_merger": "true"},
            {"rhotic": 0},
            {"cot_caught_merger": 1},
        ):
            c, _, raw = _http_req(
                f"{base}/api/perform",
                "POST",
                {"text": "car caught", "voice": voice_name, "genes": flag_payload},
            )
            assert c == 400, f"expected 400 for {voice_name} genes={flag_payload!r}, got {c}: {raw!r}"
            assert json.loads(raw)["honest_identity"] == HONEST_IDENTITY

        c_ok, _, b_ok = _http_req(
            f"{base}/api/perform",
            "POST",
            {"text": "car caught", "voice": voice_name, "genes": {"rhotic": False, "cot_caught_merger": True}},
        )
        assert c_ok == 200, b_ok


def test_t5_r6_gap1_singing_expressive_note_and_formant_cascade_validation() -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, "1.0"):
        with pytest.raises(ValueError):
            singing.synthesize_expressive_voice_note(bad, 0.2)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            singing.synthesize_expressive_voice_note(60, 0.2, tract_scale=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            singing.synthesize_expressive_voice_note(60, 0.2, vibrato_hz=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            singing.synthesize_expressive_voice_note(60, 0.2, vibrato_depth_cents=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            singing.synthesize_expressive_voice_note(60, 0.2, breath_amount=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            singing._apply_formant_cascade(np.ones(128), [(700.0, 90.0)], tract_scale=bad)  # type: ignore[arg-type]

    for non_pos in (0.0, -1.0):
        with pytest.raises(ValueError):
            singing.synthesize_expressive_voice_note(60, 0.2, tract_scale=non_pos)
        with pytest.raises(ValueError):
            singing._apply_formant_cascade(np.ones(128), [(700.0, 90.0)], tract_scale=non_pos)

    with pytest.raises(ValueError):
        singing.synthesize_expressive_voice_note(60, 0.2, vibrato_hz=-1.0)
    with pytest.raises(ValueError):
        singing.synthesize_expressive_voice_note(60, 0.2, vibrato_depth_cents=-1.0)
    with pytest.raises(ValueError):
        singing.synthesize_expressive_voice_note(60, 0.2, breath_amount=-0.1)
    with pytest.raises(ValueError):
        singing._apply_formant_cascade(np.array([1.0, float("nan")]), [(700.0, 90.0)], tract_scale=1.0)

    # Zero vibrato/breath remain valid when finite and >= 0
    note = singing.synthesize_expressive_voice_note(60, 0.15, vibrato_hz=0.0, vibrato_depth_cents=0.0, breath_amount=0.0)
    assert len(note) > 0 and np.all(np.isfinite(note)) and float(np.max(np.abs(note))) > 0.1


def test_t5_r6_gap2_dsp_vocode_and_synth_render_creative_preset_validation() -> None:
    t = np.linspace(0.0, 0.2, 2048, endpoint=False, dtype=np.float64)
    mod = np.sin(2.0 * np.pi * 12.0 * t)
    car = np.sin(2.0 * np.pi * 18.0 * t) + 0.5 * np.sin(2.0 * np.pi * 27.0 * t)

    for bad_dry in (float("nan"), float("inf"), float("-inf"), -0.1, True, False, "0.1"):
        with pytest.raises(ValueError):
            dsp.vocode(mod, car, dry=bad_dry)  # type: ignore[arg-type]

    bad_mod = mod.copy()
    bad_mod[10] = float("nan")
    with pytest.raises(ValueError):
        dsp.vocode(bad_mod, car)

    bad_car = car.copy()
    bad_car[5] = float("inf")
    with pytest.raises(ValueError):
        dsp.vocode(mod, bad_car)

    # Low sample rate (sr <= 168 Hz) still yields strictly ascending bands and non-zero finite output when dry=0.0
    low_out = dsp.vocode(mod, car, sr=100, n_bands=8, nfft=256, dry=0.0)
    assert len(low_out) == len(mod)
    assert np.all(np.isfinite(low_out))
    assert float(np.max(np.abs(low_out))) > 0.1

    # synth.render_creative_preset preserves bool / NaN rejection without float() masking
    for bad_dry in (float("nan"), float("inf"), True, False, -0.2):
        with pytest.raises(ValueError):
            synth.render_creative_preset("vocoder-choir", "hello", dry=bad_dry)
    for bad_ratio in (float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            synth.render_creative_preset("hybrid-creature", "hello", ratio=bad_ratio)


def test_t5_r6_gap3_cymatics_renyi_alpha_and_gem_raster_finite_validation() -> None:
    p = np.array([0.5, 0.5], dtype=np.float64)
    for bad_alpha in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0, True, False, "2.0"):
        with pytest.raises(ValueError):
            cymatics.kloster_renyi_entropy(p, alpha=bad_alpha)  # type: ignore[arg-type]

    plate = cymatics.chladni_sand_plate(3, 8, 2, 8, grid_size=16)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_plate = plate.copy()
        bad_plate[0, 0] = bad_val
        with pytest.raises(ValueError):
            cymatics.encode_gem_3bitplane_raster(bad_plate, formant_strength=0.65)
        with pytest.raises(ValueError):
            cymatics.encode_gem_3bitplane_raster(plate, formant_strength=bad_val)

    for bad_fs in (True, False, "0.5"):
        with pytest.raises(ValueError):
            cymatics.encode_gem_3bitplane_raster(plate, formant_strength=bad_fs)  # type: ignore[arg-type]

    enc = cymatics.encode_gem_3bitplane_raster(plate, formant_strength=0.65)
    no_sha_bad_w = {k: v for k, v in enc.items() if k != "raster_sha256"}
    no_sha_bad_w["width"] = True
    with pytest.raises(ValueError):
        cymatics.decode_gem_3bitplane_raster(no_sha_bad_w)


def test_t5_r6_gap4_anatomy_native_and_voices_breed_strict_validation() -> None:
    # 1. anatomy.complete rejects non-bool BODY_FLAGS
    for flag in ("rhotic", "cot_caught_merger"):
        for bad_val in ("false", "true", 0, 1, None):
            with pytest.raises(ValueError):
                anatomy.complete({flag: bad_val})
        assert anatomy.complete({flag: False})[flag] is False

    # 2. anatomy.randomize & native.randomize reject invalid amount and non-int/bool seed
    for bad_amt in (float("nan"), float("inf"), float("-inf"), -0.1, True, False, "0.5"):
        with pytest.raises(ValueError):
            anatomy.randomize(0, amount=bad_amt)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            native.randomize(0, amount=bad_amt)  # type: ignore[arg-type]

    for bad_seed in (True, False, 1.5, "0"):
        with pytest.raises(ValueError):
            anatomy.randomize(bad_seed)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            native.randomize(bad_seed)  # type: ignore[arg-type]

    # 3. voices.breed rejects invalid mutate and non-int/bool seed
    for bad_mut in (float("nan"), float("inf"), float("-inf"), -0.05, True, False, "0.1"):
        with pytest.raises(ValueError):
            voices.breed(seed=0, mutate=bad_mut)  # type: ignore[arg-type]
    for bad_seed in (True, False, 1.5, "0"):
        with pytest.raises(ValueError):
            voices.breed(seed=bad_seed)  # type: ignore[arg-type]

    b_ok = voices.breed(seed=7, mutate=0.05)
    assert b_ok["mutate"] == {"seed": 7, "amount": 0.05}


def test_t5_r6_gap5_midi_import_and_psg_preview_reject_nonpositive_set_tempo(studio, tmp_path: Path) -> None:
    base, _ = studio

    mid_p = tmp_path / "zero_tempo.mid"
    mid = mido.MidiFile(type=0, ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=0, time=0))
    tr.append(mido.MetaMessage("lyrics", text="Hello", time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=240))
    tr.append(mido.MetaMessage("lyrics", text="World", time=480))
    tr.append(mido.Message("note_on", channel=0, note=64, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=240))
    mid.save(str(mid_p))

    with pytest.raises(ValueError, match="set_tempo"):
        midi_io.import_midi(mid_p)
    with pytest.raises(ValueError, match="set_tempo"):
        atari_midi.preview_midi_psg(mid_p)

    mid_b64 = base64.b64encode(mid_p.read_bytes()).decode("ascii")
    code, _, raw = _http_req(f"{base}/api/import-midi", "POST", {"midi_b64": mid_b64})
    assert code == 400, f"expected 400 for zero set_tempo MIDI, got {code}: {raw!r}"
    resp = json.loads(raw)
    assert resp["honest_identity"] == HONEST_IDENTITY
    assert "set_tempo" in resp["error"]


def test_t5_r7_gap1_dsp_short_vocode_and_numeric_guards() -> None:
    t = np.linspace(0.0, 0.2, 240, endpoint=False, dtype=np.float64)
    mod = np.sin(2.0 * np.pi * 12.0 * t)
    car = np.cos(2.0 * np.pi * 18.0 * t)

    # 1. Short modulator (< nfft, including < 4 samples) succeeds cleanly in vocode & vocoder-choir
    for mod_len in (1, 2, 3, 80):
        out = dsp.vocode(mod[:mod_len], car, sr=24000, nfft=1024)
        assert len(out) == mod_len
        assert np.all(np.isfinite(out))

    choir_low = synth.render_creative_preset("vocoder-choir", "hi", sr=100)
    assert len(choir_low["audio"]) > 0
    assert np.all(np.isfinite(choir_low["audio"]))

    # 2. dsp.eq clamps center frequencies below Nyquist at ultra-low sr and rejects bad args
    eq_low = dsp.eq(mod, sr=100, low_db=6.0, presence_db=4.0, high_db=-3.0)
    assert len(eq_low) == len(mod)
    assert np.all(np.isfinite(eq_low))

    for bad_sr in (0, -100, True, False):
        with pytest.raises(ValueError):
            dsp.eq(mod, sr=bad_sr, low_db=6.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.resample(mod, bad_sr, 24000)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.resample(mod, 24000, bad_sr)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.sample_hold(mod, bad_sr, 8000)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.sample_hold(mod, 24000, bad_sr)  # type: ignore[arg-type]

    for bad_num in (float("nan"), float("inf"), float("-inf"), True, False, "1.0"):
        with pytest.raises(ValueError):
            dsp.eq(mod, low_db=bad_num)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.eq(mod, presence_db=bad_num)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.eq(mod, high_db=bad_num)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.gain(mod, bad_num)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.squeeze(mod, bad_num)  # type: ignore[arg-type]

    for non_pos in (0.0, -1.5):
        with pytest.raises(ValueError):
            dsp.squeeze(mod, non_pos)

    for bad_bits in (0, -2, True, False, float("nan"), 4.5):
        with pytest.raises(ValueError):
            dsp.bitcrush(mod, bad_bits)  # type: ignore[arg-type]

    bad_arr = mod.copy()
    bad_arr[0] = float("nan")
    for fn in (
        lambda a: dsp.eq(a),
        lambda a: dsp.gain(a, 0.0),
        lambda a: dsp.squeeze(a, 1.2),
        lambda a: dsp.resample(a, 24000, 16000),
        lambda a: dsp.sample_hold(a, 24000, 8000),
        lambda a: dsp.bitcrush(a, 6),
    ):
        with pytest.raises(ValueError):
            fn(bad_arr)


def test_t5_r7_gap2_anatomy_c_boundary_and_tract_shape_validation() -> None:
    # Exact 44-element finite non-negative array required for C tract_impulse_response
    with pytest.raises(ValueError):
        anatomy.measure_formants(np.ones(10))
    with pytest.raises(ValueError):
        anatomy.measure_formants(np.ones(45))
    with pytest.raises(ValueError):
        anatomy.measure_formants(np.ones((2, 22)))
    with pytest.raises(ValueError):
        anatomy.measure_formants(np.full(44, np.nan))
    with pytest.raises(ValueError):
        anatomy.measure_formants(np.full(44, -0.5))
    with pytest.raises(ValueError):
        anatomy.measure_formants(np.ones(44), velum=float("nan"))
    with pytest.raises(ValueError):
        anatomy.measure_formants(np.ones(44), velum=-0.1)

    # tract_shape rejects NaN/Inf/bool/negative/non-positive widths
    with pytest.raises(ValueError):
        anatomy.tract_shape(tongue_pos=float("nan"))
    with pytest.raises(ValueError):
        anatomy.tract_shape(pharynx_w=0.0)
    with pytest.raises(ValueError):
        anatomy.tract_shape(mouth_w=-1.0)
    with pytest.raises(ValueError):
        anatomy.tract_shape(lip_diam=True)  # type: ignore[arg-type]

    # synth_vocal rejects negative intensity (aligned with vocalizer.synth)
    with pytest.raises(ValueError):
        anatomy.synth_vocal("sigh", -5, 220.0)

    # Valid measurement remains accurate and finite
    fm = anatomy.measure_formants(anatomy.tract_shape(*anatomy.VOWEL_POSTURES["AA"]))
    assert len(fm) >= 3 and all(np.isfinite(x) for x in fm)


def test_t5_r7_gap3_mood_decay_and_tolerance_validation() -> None:
    for bad_decay in (2.0, -0.1, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            mood.Mood(decay=bad_decay)  # type: ignore[arg-type]
    for bad_tol in (0, -2, True, False, 1.5, "3"):
        with pytest.raises(ValueError):
            mood.Mood(tolerance=bad_tol)  # type: ignore[arg-type]

    m = mood.Mood(decay=0.3, tolerance=3)
    for bad_steps in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            m.decay(bad_steps)  # type: ignore[arg-type]

    m.strikes = 2
    m.set("irritation", 80.0)
    m.decay(0.5)
    pol, _ = m.policy()
    assert pol in ("speak", "boundary", "terse", "silent")
    json.dumps(m.to_dict(), allow_nan=False)


def test_t5_r7_gap4_sing_bounds_sing_song_wet_and_choral_parts_validation() -> None:
    # 1. Sing note/beats/bpm bounds and midi_to_hz overflow safety
    for bad_note in (20000, -20000, 128, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            score.Sing("la", note=bad_note)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            singing.midi_to_hz(bad_note)  # type: ignore[arg-type]

    for bad_pos in (0.0, -1.0):
        with pytest.raises(ValueError):
            score.Sing("la", beats=bad_pos)
        with pytest.raises(ValueError):
            score.Sing("la", bpm=bad_pos)

    # 2. sing_song validates song_or_lyrics is str and wet unconditionally even when spatial_3d=False
    with pytest.raises(ValueError):
        singing.sing_song(123)  # type: ignore[arg-type]
    for bad_wet in (float("nan"), float("inf"), -0.1, True, False):
        with pytest.raises(ValueError):
            singing.sing_song("vowels", spatial_3d=False, wet=bad_wet)  # type: ignore[arg-type]

    # 3. synthesize_choral rejects str/bytes/empty/unknown parts
    for bad_parts in ("soprano", b"soprano", (), [], ["kazoo"]):
        with pytest.raises(ValueError):
            singing.synthesize_choral("zoe", parts=bad_parts)  # type: ignore[arg-type]

    ch = singing.synthesize_choral("zoe", parts=("soprano",), sr=24000, seed=0)
    assert ch["parts"] == ("soprano",)
    assert np.all(np.isfinite(ch["audio"]))
    assert float(np.max(np.abs(ch["audio"]))) > 0.05


def test_t5_r7_gap5_non_dict_voice_json_rejected_cleanly(studio, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base, home = studio

    # 1. Direct voices.load rejects non-dict custom JSON and non-dict BUILTIN override
    vdir = tmp_path / "voices_unit"
    (vdir / "zoe-native").mkdir(parents=True)
    (vdir / "bad_list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (vdir / "zoe-native" / "voice.json").write_text('["not", "a", "dict"]', encoding="utf-8")
    monkeypatch.setattr(voices, "VOICES_DIR", vdir)

    with pytest.raises(ValueError, match="JSON object"):
        voices.load("bad_list")
    with pytest.raises(ValueError, match="JSON object"):
        voices.load("zoe-native")

    # 2. Studio /api/perform returns HTTP 400 (not 500) on non-dict custom or override voice JSON
    (home / "voices" / "bad_studio_voice.json").write_text("[1, 2, 3]", encoding="utf-8")
    (home / "voices" / "zoe-native").mkdir(parents=True, exist_ok=True)
    (home / "voices" / "zoe-native" / "voice.json").write_text("12345", encoding="utf-8")

    for bad_voice in ("bad_studio_voice", "zoe-native"):
        code, _, raw = _http_req(f"{base}/api/perform", "POST", {"text": "hello", "voice": bad_voice})
        assert code == 400, f"expected HTTP 400 for non-dict voice {bad_voice!r}, got {code}: {raw!r}"
        resp = json.loads(raw)
        assert resp["honest_identity"] == HONEST_IDENTITY
        assert "JSON object" in resp["error"]


def test_t5_r8_gap1_spatialize_binaural_ultra_low_sr() -> None:
    mono = np.sin(np.linspace(0.0, 2.0 * np.pi, 100, dtype=np.float32))
    for low_sr in (1, 10, 50, 90):
        st = singing.spatialize_binaural_3d(mono, sr=low_sr, azimuth_deg=25.0, elevation_deg=10.0)
        assert st.shape == (len(mono), 2)
        assert st.dtype == np.float32
        assert np.all(np.isfinite(st))

    for bk in ("native", "anatomy"):
        out = singing.sing_song("vowels", backend=bk, sr=50, spatial_3d=True, seed=0)
        assert out["stereo"].ndim == 2 and out["stereo"].shape[1] == 2
        assert out["stereo"].shape[0] == len(out["audio"])
        assert np.all(np.isfinite(out["audio"]))
        assert np.all(np.isfinite(out["stereo"]))


def test_t5_r8_gap2_bounded_rest_and_sing_durations(studio) -> None:
    base, _ = studio

    # 1. Rest rejects negative, excessive (> 600_000 ms), bool, and float
    for bad_rest in (-1, 600_001, 9_999_999_999, True, False, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            score.Rest(bad_rest)  # type: ignore[arg-type]

    for bad_rest_markup in ("[rest -1]", "[rest 600001]", "[rest 9999999999]", "[rest 1e20]"):
        with pytest.raises(ValueError):
            score.parse(bad_rest_markup)

    # Boundary Rest(0) and Rest(600000) remain valid
    assert score.parse("[rest 0]") == [score.Rest(0, "")]
    assert score.parse("[rest 600000]") == [score.Rest(600_000, "")]

    # 2. dsp.silence rejects negative, non-finite, bool, and > 600_000 ms
    for bad_ms in (-1, 600_001, 1e9, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            dsp.silence(bad_ms)  # type: ignore[arg-type]

    # 3. Sing rejects beats > 1000.0 and total event duration > 600.0s
    with pytest.raises(ValueError):
        score.Sing("la", beats=1000.1, bpm=120.0)
    with pytest.raises(ValueError):
        score.Sing("la", beats=500.0, bpm=20.0)  # 1500s > 600s
    with pytest.raises(ValueError):
        score.Sing("la", beats=1.0, bpm=0.01)  # 6000s > 600s

    for bad_sing_markup in (
        "[sing beats=1e9 la]",
        "[sing beats=1001 la]",
        "[sing beats=0 la]",
        "[sing beats=-2 la]",
        "[sing beats=500 bpm=20 la]",
        "[sing 64 1e9 la]",
    ):
        with pytest.raises(ValueError):
            score.parse(bad_sing_markup)

    # synthesize_sing_event enforces bounds even on duck-typed events bypassing Sing.__post_init__
    class _FakeSing:
        text = "la"
        note = 64
        beats = 1e9
        bpm = 104.0

    with pytest.raises(ValueError):
        singing.synthesize_sing_event(_FakeSing(), backends.NativeBackend())

    # 4. Studio /api/perform returns HTTP 400 (never 500) with honest_identity
    for payload in (
        {"text": "[rest 9999999999]", "voice": "zoe-native"},
        {"text": "[sing beats=1e9 la]", "voice": "zoe-native"},
        {"text": "[sing beats=500 bpm=20 la]", "voice": "zoe-body"},
    ):
        c, _, raw = _http_req(f"{base}/api/perform", "POST", payload)
        assert c == 400, f"expected HTTP 400 for {payload!r}, got {c}: {raw!r}"
        resp = json.loads(raw)
        assert resp["honest_identity"] == HONEST_IDENTITY
        assert "error" in resp


def test_t5_r8_gap3_dsp_finite_studio_sing_str_and_cli_breed_guards(studio, tmp_path: Path) -> None:
    base, _ = studio

    # 1. dsp.normalize & dsp.limit reject NaN/Inf arrays and invalid target/ceiling
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        arr = np.array([1.0, bad_val], dtype=np.float32)
        with pytest.raises(ValueError):
            dsp.normalize(arr)
        with pytest.raises(ValueError):
            dsp.limit(arr)

    for bad_param in (0.0, -0.5, float("nan"), float("inf"), True, False, "0.9"):
        with pytest.raises(ValueError):
            dsp.normalize(np.ones(8, dtype=np.float32), target=bad_param)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.limit(np.ones(8, dtype=np.float32), ceiling=bad_param)  # type: ignore[arg-type]

    # 2. Studio /api/sing rejects non-string song/lyrics (returns 400), allows default/empty -> "zoe"
    for bad_payload in (
        {"song": True},
        {"song": 123},
        {"song": ["vowels"]},
        {"lyrics": True},
        {"lyrics": 456},
        {"song": "", "lyrics": 789},
        {"song": "   "},
    ):
        c, _, raw = _http_req(f"{base}/api/sing", "POST", bad_payload)
        assert c == 400, f"expected HTTP 400 for {bad_payload!r}, got {c}: {raw!r}"
        resp = json.loads(raw)
        assert resp["honest_identity"] == HONEST_IDENTITY
        assert "error" in resp

    c_def, _, b_def = _http_req(f"{base}/api/sing", "POST", {"song": "", "spatial_3d": False})
    assert c_def == 200, b_def
    assert json.loads(b_def)["song_id"] == "zoe"

    # 3. voices.breed validates k >= 1 (non-bool int) and gender in ("f", "m")
    for bad_k in (0, -1, True, False, 1.5, "3"):
        with pytest.raises(ValueError):
            voices.breed(k=bad_k)  # type: ignore[arg-type]
    for bad_gender in ("x", "female", "", 1, None):
        with pytest.raises(ValueError):
            voices.breed(gender=bad_gender)  # type: ignore[arg-type]

    # 4. CLI breed & design exit non-zero cleanly with "error:" and no Python Traceback
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_breed_home")

    for cli_args in (
        ["breed", "-k", "0"],
        ["breed", "--mutate", "nan"],
        ["breed", "--name", "../bad_name", "--save"],
        ["design", "warm voice", "--name", "../bad_name", "--save"],
    ):
        r = subprocess.run(
            cmd_base + cli_args,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = r.stdout + r.stderr
        assert r.returncode != 0, f"expected non-zero exit for {cli_args}: {combined}"
        assert "Traceback" not in combined, f"unexpected Traceback for {cli_args}: {combined}"
        assert "error:" in combined.lower(), f"expected clean error message for {cli_args}: {combined}"


def test_t5_r9_gap1_bounded_bpm_and_duration_prevent_memory_dos(tmp_path: Path) -> None:
    # 1. singing.sing_song rejects out-of-range BPM and excessive planned durations before allocating arrays
    for bad_bpm in (1e-6, 0.001, 19.9, 1000.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            singing.sing_song("vowels", bpm=bad_bpm, spatial_3d=False)

    # Very long custom lyrics exceeding 600s at 20 BPM raise ValueError cleanly
    long_lyrics = " ".join(["hello"] * 300)
    with pytest.raises(ValueError, match="600"):
        singing.sing_song(long_lyrics, bpm=20.0, spatial_3d=False)

    # synthesize_expressive_voice_note and synthesize_choral also enforce 600s duration cap
    with pytest.raises(ValueError, match="600"):
        singing.synthesize_expressive_voice_note(60, 1e9)
    with pytest.raises(ValueError, match="600"):
        singing.synthesize_choral(" ".join(["hello"] * 600))

    # 2. synth.synthesize_glass_harmonica, render_creative_preset, and synthesize_atari_psg bound durations & samples
    with pytest.raises(ValueError):
        synth.synthesize_glass_harmonica(duration_s=1e9)
    with pytest.raises(ValueError):
        synth.render_creative_preset("glass-harmonica", "hi", duration_s=1e9)
    for bad_psg in (
        [(60, 0.0, 1e9)],
        [(60, 1e9, 0.5)],
        [(60, 1e9)],
        [{"midi_note": 60, "start_sec": 0.0, "duration_sec": 1e9}],
        [(60, -0.5, 0.5)],
        [(60, 0.0, 0.0)],
    ):
        with pytest.raises(ValueError):
            synth.synthesize_atari_psg(bad_psg)

    # 3. CLI sing --bpm out-of-range exits cleanly with "error:" and no Python Traceback
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_sing_dos_home")
    for bad_bpm_str in ("0.001", "1001"):
        r = subprocess.run(
            cmd_base + ["sing", "vowels", "--bpm", bad_bpm_str, "-o", str(tmp_path / "out.wav")],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = r.stdout + r.stderr
        assert r.returncode != 0
        assert "Traceback" not in combined
        assert "error:" in combined.lower()


def test_t5_r9_gap2_mcp_mid_session_consent_revocation_and_studio_override_symlink(
    studio,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base, home = studio

    # 1. MCP ZoeMcpSession re-verifies consent on every reference voice call (no stale cache bypass)
    vdir = tmp_path / "mcp_voices"
    sdir = tmp_path / "mcp_samples"
    ref_dir = vdir / "test_rev_ref"
    ref_dir.mkdir(parents=True)
    sdir.mkdir(parents=True)

    monkeypatch.setattr(paths, "VOICES_DIR", vdir)
    monkeypatch.setattr(voices, "VOICES_DIR", vdir)
    monkeypatch.setattr(mcp_server, "VOICES_DIR", vdir)
    monkeypatch.setattr(paths, "SAMPLES_DIR", sdir)
    monkeypatch.setattr(voices, "SAMPLES_DIR", sdir)
    monkeypatch.setattr(engine, "SAMPLES_DIR", sdir)

    t = np.linspace(0.0, 0.15, int(SR * 0.15), endpoint=False, dtype=np.float32)
    ref_wav = ref_dir / "ref.wav"
    sf.write(str(ref_wav), 0.25 * np.sin(2.0 * np.pi * 220.0 * t), SR)
    (ref_dir / "evidence.txt").write_text("Synthetic explicit consent for revocation test.", encoding="utf-8")
    consent_path = consent.init(
        ref_dir,
        speaker="RevTester",
        relationship="self",
        granted_by="RevTester",
        scope=["tts_clone"],
        evidence="evidence.txt",
        refs=[("ref.wav", "hello")],
        expires="2099-12-31",
    )
    (vdir / "test_rev_ref.json").write_text(
        json.dumps({
            "name": "test_rev_ref",
            "backend": "reference",
            "dir": "test_rev_ref",
            "engine_cmd": "cp {ref_audio} {out}",
        }),
        encoding="utf-8",
    )

    test_mid = tmp_path / "say.mid"
    midi_io.export(
        [{"kind": "say", "t0": 0.0, "t1": 0.3, "text": "hello", "pitch": 0.0, "state": dict(mood.DEFAULT_BASELINE)}],
        test_mid,
    )

    sess = mcp_server.ZoeMcpSession()
    r_ok = mcp_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "zoe_voice_speak", "arguments": {"text": "hello", "voice": "test_rev_ref"}},
        },
        sess,
    )
    assert r_ok is not None and r_ok["result"]["isError"] is False, r_ok

    r_mid_ok = mcp_server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "zoe_voice_render_midi", "arguments": {"midi_path": str(test_mid), "voice": "test_rev_ref"}},
        },
        sess,
    )
    assert r_mid_ok is not None and r_mid_ok["result"]["isError"] is False, r_mid_ok

    # Revoke consent mid-session and ensure ALL reference-voice tool calls immediately fail with isError=True
    consent.revoke(consent_path)

    for req_id, (tname, targs) in enumerate(
        [
            ("zoe_voice_speak", {"text": "hello again", "voice": "test_rev_ref"}),
            ("zoe_voice_speak", {"text": "hello via active_voice"}),
            ("zoe_voice_trigger_vocal", {"vocal": "laugh", "voice": "test_rev_ref"}),
            ("zoe_voice_export_midi", {"score": "hello", "voice": "test_rev_ref"}),
            ("zoe_voice_render_midi", {"midi_path": str(test_mid), "voice": "test_rev_ref"}),
        ],
        start=10,
    ):
        r_rev = mcp_server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tname, "arguments": targs},
            },
            sess,
        )
        assert r_rev is not None
        assert r_rev["result"]["isError"] is True, f"Expected isError=True after revoke for {tname}: {r_rev}"
        err_msg = r_rev["result"]["structuredContent"]["error"].lower()
        assert "revoked" in err_msg or "consent" in err_msg

    # 2. Studio _load_voice_spec blocks voice.json symlink escaping state_dir/voices
    outside_override = tmp_path / "outside_override.json"
    outside_override.write_text(json.dumps({"backend": "synth", "preset": "atari-psg"}), encoding="utf-8")
    (home / "voices" / "zoe-native").mkdir(parents=True, exist_ok=True)
    (home / "voices" / "zoe-native" / "voice.json").symlink_to(outside_override)

    (home / "voices" / "zoe-body").mkdir(parents=True, exist_ok=True)
    (home / "voices" / "zoe-body" / "voice.json").symlink_to(tmp_path / "nonexistent_outside.json")

    for escaped_voice in ("zoe-native", "zoe-body"):
        code, _, raw = _http_req(f"{base}/api/perform", "POST", {"voice": escaped_voice, "text": "hello"})
        assert code == 400, f"expected HTTP 400 for symlinked voice.json on {escaped_voice}, got {code}: {raw!r}"
        resp = json.loads(raw)
        assert resp["honest_identity"] == HONEST_IDENTITY
        assert "invalid voice" in resp["error"].lower()


def test_t5_r9_gap3_studio_type_guards_xray_max_snaps_and_clean_cli_errors(studio, tmp_path: Path) -> None:
    base, _ = studio

    # 1. Studio rejects non-string appraise/user_text/voice/vocal with HTTP 400 + honest_identity
    for endpoint, payload in (
        ("/api/mood", {"appraise": ["not", "a", "string"]}),
        ("/api/mood", {"appraise": True}),
        ("/api/mood", {"appraise": 123}),
        ("/api/mood", {"user_text": ["bad"]}),
        ("/api/mood", {"user_text": False}),
        ("/api/perform", {"text": "hi", "voice": 123}),
        ("/api/perform", {"text": "hi", "voice": True}),
        ("/api/perform", {"text": "hi", "voice": ["zoe-native"]}),
        ("/api/vocal", {"vocal": "laugh", "voice": 123}),
        ("/api/vocal", {"vocal": ["laugh"]}),
        ("/api/vocal", {"vocal": True}),
        ("/api/export-midi", {"score": "hi", "voice": 123}),
        ("/api/export-midi", {"score": "hi", "voice": False}),
    ):
        c, _, raw = _http_req(f"{base}{endpoint}", "POST", payload)
        assert c == 400, f"expected HTTP 400 for {endpoint} {payload!r}, got {c}: {raw!r}"
        d = json.loads(raw)
        assert d["honest_identity"] == HONEST_IDENTITY
        assert "error" in d

    # 2. anatomy.render_xray rejects max_snaps < 1 and bool (no ZeroDivisionError)
    _, tel = anatomy.synthesize("hello", return_telemetry=True)
    for bad_snaps in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError):
            anatomy.render_xray(tel, max_snaps=bad_snaps)  # type: ignore[arg-type]
    ok_xray = anatomy.render_xray(tel, max_snaps=1)
    assert "ZOE PHYSICAL ANATOMY" in ok_xray

    # 3. CLI handlers exit cleanly without raw Traceback on domain/IO errors, preserving ConsentError BLOCKED
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    cli_home = tmp_path / "cli_r9_errors_home"
    cli_home.mkdir(parents=True, exist_ok=True)
    env["ZOE_VOICE_HOME"] = str(cli_home)

    error_cases = [
        ["say", "[badtag]", "-v", "zoe-native"],
        ["say", "hi", "-v", "nonexistent_v"],
        ["react", "--user", "hi", "--reply", "[badtag]", "-v", "zoe-native"],
        ["midi-export", "[badtag]", "-o", str(tmp_path / "out.mid")],
        ["midi-render", str(tmp_path / "missing.mid")],
        ["consent", "revoke", "--record", str(tmp_path / "missing_consent.json")],
        ["vocode", "hi", "--carrier", str(tmp_path / "missing.wav"), "-o", str(tmp_path / "voc.wav")],
        ["body", "hi", "-v", "nonexistent_v"],
    ]
    for argv in error_cases:
        r = subprocess.run(
            cmd_base + argv,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = r.stdout + r.stderr
        assert r.returncode != 0, f"expected non-zero exit for {argv}: {combined}"
        assert "Traceback" not in combined, f"unexpected Traceback for {argv}:\n{combined}"
        assert "error:" in combined.lower(), f"expected clean error message for {argv}:\n{combined}"

    # ConsentError still propagates to main()'s BLOCKED (consent): handler
    r_con = subprocess.run(
        cmd_base + ["say", "hi", "-v", "actor"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined_con = r_con.stdout + r_con.stderr
    assert r_con.returncode != 0
    assert "Traceback" not in combined_con
    assert "BLOCKED (consent):" in combined_con


def test_t5_r10_gap1_bounded_cymatics_singing_anatomy_and_cli_cymatics(tmp_path: Path) -> None:
    # 1. cymatics grid_size bounds prevent MemoryError DoS
    for bad_gs in (1025, 100_000, 10_000_000):
        with pytest.raises(ValueError, match="grid_size"):
            cymatics.chladni_sand_plate(2, 5, 2, 6, grid_size=bad_gs)
        with pytest.raises(ValueError, match="grid_size"):
            cymatics.render_phoneme_cymatics("IY", grid_size=bad_gs)
        with pytest.raises(ValueError, match="grid_size"):
            cymatics.gem_woven_diamond_mask(grid_size=bad_gs)
    with pytest.raises(ValueError):
        cymatics.decode_gem_3bitplane_raster(
            {"width": 100000, "height": 100000, "words_per_row": 6250, "planes": [[], [], []]}
        )

    # Valid grid sizes still succeed
    ok_plate = cymatics.chladni_sand_plate(2, 5, 2, 6, grid_size=128)
    assert ok_plate.shape == (128, 128) and np.all(np.isfinite(ok_plate))

    # 2. singing sr and sample-count bounds prevent MemoryError DoS
    for bad_sr in (384_001, 10_000_000_000):
        with pytest.raises(ValueError):
            singing.sing_song("vowels", sr=bad_sr, spatial_3d=False)
        with pytest.raises(ValueError):
            singing.sing_song("vowels", backend="anatomy", sr=bad_sr, spatial_3d=False)
        with pytest.raises(ValueError):
            singing.synthesize_choral("zoe", sr=bad_sr)
        with pytest.raises(ValueError):
            singing.synthesize_expressive_voice_note(60, 0.5, "AA", sr=bad_sr)
        with pytest.raises(ValueError):
            singing.spatialize_binaural_3d(np.zeros(64, dtype=np.float32), sr=bad_sr)

    # Sample count > MAX_SONG_SAMPLES even at valid sr<=384000 is rejected
    with pytest.raises(ValueError):
        singing.synthesize_expressive_voice_note(60, 200.0, "AA", sr=384_000)

    # Valid low/standard sr still succeeds
    ok_low = singing.sing_song("vowels", sr=50, spatial_3d=False, seed=0)
    assert len(ok_low["audio"]) > 0 and np.all(np.isfinite(ok_low["audio"]))

    # 3. anatomy target_duration_s and sr/sample-count bounds prevent MemoryError DoS
    with pytest.raises(ValueError):
        anatomy.synthesize("hi", target_duration_s=1e9)
    with pytest.raises(ValueError):
        anatomy.synthesize("hi", target_duration_s=600.1)
    with pytest.raises(ValueError):
        anatomy.synthesize("hi", sr=10_000_000_000)
    with pytest.raises(ValueError):
        anatomy.synthesize("hi", sr=384_000, target_duration_s=200.0)
    with pytest.raises(ValueError):
        anatomy.synth_vocal("sigh", 80, 220.0, sr=10_000_000_000)

    # 4. CLI `cymatics IY --grid-size 100000` exits cleanly with error: and no Traceback
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_cym_home")
    r = subprocess.run(
        cmd_base + ["cymatics", "IY", "--grid-size", "100000"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = r.stdout + r.stderr
    assert r.returncode != 0
    assert "Traceback" not in combined
    assert "error:" in combined.lower()


def test_t5_r10_gap2_consent_verify_and_revoke_pre_open_protected_dirs_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Isolated PROTECTED_DIRS test with binary .opus payload + symlink + non-existent path
    prot_dir = tmp_path / "prot_audio"
    prot_dir.mkdir()
    prot_opus = prot_dir / "sample.opus"
    raw_bytes = b"OggS\x00\x02\xe5\xff\xfeinvalid_utf8_bytes"
    prot_opus.write_bytes(raw_bytes)
    prot_json = prot_dir / "consent.json"
    prot_json.write_text('{"revoked": false}', encoding="utf-8")

    sym_opus = tmp_path / "sym_to_opus"
    sym_opus.symlink_to(prot_opus)
    sym_json = tmp_path / "sym_to_json"
    sym_json.symlink_to(prot_json)
    sym_dir_target = tmp_path / "sym_to_nonexistent"
    sym_dir_target.symlink_to(prot_dir / "missing.json")

    monkeypatch.setattr(paths, "PROTECTED_DIRS", [prot_dir])
    consent._protected_hashes.cache_clear()

    for bad_rec in (prot_opus, prot_json, sym_opus, sym_json, sym_dir_target, prot_dir / "missing.json"):
        with pytest.raises(consent.ConsentError, match="protected"):
            consent.verify(bad_rec, "tts_clone")
        with pytest.raises(consent.ConsentError, match="protected"):
            consent.revoke(bad_rec)

    with pytest.raises(consent.ConsentError, match="protected"):
        consent.init(prot_dir / "new_slot", "Test", "self", "Test", ["tts_clone"], "ev.txt")
    assert not (prot_dir / "new_slot").exists()
    assert prot_opus.read_bytes() == raw_bytes
    assert json.loads(prot_json.read_text(encoding="utf-8"))["revoked"] is False

    # 2. Real Amanda_Askell_Audio check via CLI & Python API (strictly read-only, zero writes)
    monkeypatch.undo()
    consent._protected_hashes.cache_clear()
    real_prot = paths.PROTECTED_DIRS[0]
    if real_prot.exists():
        opus_files = sorted(real_prot.rglob("*.opus"))
        if opus_files:
            target_opus = opus_files[0]
            sym_real = tmp_path / "sym_real_prot"
            sym_real.symlink_to(target_opus)
            for p in (target_opus, sym_real):
                with pytest.raises(consent.ConsentError, match="protected"):
                    consent.verify(p, "tts_clone")
                with pytest.raises(consent.ConsentError, match="protected"):
                    consent.revoke(p)

            cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
            env = os.environ.copy()
            env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_con_home")
            for sub in ("verify", "revoke"):
                r = subprocess.run(
                    cmd_base + ["consent", sub, "--record", str(sym_real)],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                combined = r.stdout + r.stderr
                assert r.returncode != 0
                assert "Traceback" not in combined
                assert "UnicodeDecodeError" not in combined
                assert "blocked" in combined.lower()


def test_t5_r10_gap3_clean_cli_audition_errors_and_midi_export_finite_checks(tmp_path: Path) -> None:
    # 1. CLI audition errors exit cleanly with "error:" and no Traceback
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    aud_home = tmp_path / "cli_aud_home"
    aud_home.mkdir(parents=True, exist_ok=True)
    env["ZOE_VOICE_HOME"] = str(aud_home)

    # Create a real minimal audition session in isolated home
    r_new = subprocess.run(
        cmd_base + ["audition", "new", "-n", "1", "--line", "hi"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r_new.returncode == 0, r_new.stdout + r_new.stderr

    bad_audition_cmds = [
        ["audition", "new", "--zoo", "nonexistent_animal"],
        ["audition", "evolve", "--pick", "999"],
        ["audition", "evolve", "--pick", "not_a_number"],
        ["audition", "keep", "--pick", "999", "--name", "bad"],
        ["audition", "keep", "--pick", "0", "--name", "../bad"],
    ]
    for argv in bad_audition_cmds:
        r = subprocess.run(
            cmd_base + argv,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = r.stdout + r.stderr
        assert r.returncode != 0, f"expected non-zero for {argv}: {combined}"
        assert "Traceback" not in combined, f"unexpected Traceback for {argv}:\n{combined}"
        assert "error:" in combined.lower(), f"expected clean error: for {argv}:\n{combined}"

    # 2. midi_io.export rejects NaN/Inf/overflow/bool with ValueError (never OverflowError)
    out_mid = tmp_path / "bad.mid"
    for bad_val in (float("nan"), float("inf"), float("-inf"), 1e308, True, False):
        bad_timelines = [
            [{"kind": "say", "t0": bad_val, "t1": 0.5, "text": "hi", "pitch": 0.0}],
            [{"kind": "say", "t0": 0.0, "t1": bad_val, "text": "hi", "pitch": 0.0}],
            [{"kind": "say", "t0": 0.0, "t1": 0.5, "text": "hi", "pitch": bad_val}],
            [{"kind": "sing", "t0": 0.0, "t1": 0.5, "text": "hi", "note": bad_val}],
            [{"kind": "sing", "t0": 0.0, "t1": 0.5, "text": "hi", "note": 64, "beats": bad_val}],
            [{"kind": "sing", "t0": 0.0, "t1": 0.5, "text": "hi", "note": 64, "bpm": bad_val}],
            [{"kind": "cc", "t0": 0.0, "t1": 0.0, "name": "warmth", "value": bad_val}],
            [{"kind": "vocal", "t0": 0.0, "t1": 0.2, "name": "laugh", "intensity": bad_val}],
        ]
        for tl in bad_timelines:
            if bad_val == 1e308 and tl[0]["kind"] in ("say", "sing", "cc", "vocal") and "t0" in tl[0] and tl[0]["t0"] == 0.0 and tl[0].get("t1", 0.0) in (0.0, 0.2, 0.5):
                # 1e308 is finite for _clamp_midi/beats/bpm; only t0/t1 overflow MIDI ticks
                continue
            with pytest.raises(ValueError):
                midi_io.export(tl, out_mid)
    assert not out_mid.exists()


def test_t5_r11_gap1_bounded_native_synth_cymatics_waterfall_and_dsp() -> None:
    rng = np.random.default_rng(0)

    # 1. native.synthesize enforces sr <= 384_000 and duration/sample caps before allocating
    for bad_sr in (384_001, 10_000_000_000):
        with pytest.raises(ValueError):
            native.synthesize("hello", sr=bad_sr)
    with pytest.raises(ValueError):
        native.synthesize("hello " * 3000, sr=24000)
    with pytest.raises(ValueError):
        native.synthesize("hello " * 400, sr=384_000)
    ok_nat = native.synthesize("hi", sr=50)
    assert len(ok_nat) > 0 and np.all(np.isfinite(ok_nat))

    # 2. synth.render_creative_preset rejects out-of-range sr across all 4 presets
    for preset in synth.SYNTH_PRESETS:
        for bad_sr in (384_001, 10_000_000_000):
            with pytest.raises(ValueError):
                synth.render_creative_preset(preset, "hello", sr=bad_sr)

    # 3. cymatics.compute_formant_waterfall bounds n_fft, sr, hop, max_frames
    for bad_kw in (
        {"n_fft": 65_537},
        {"n_fft": 10_000_000_000},
        {"sr": 384_001},
        {"sr": 10_000_000_000},
        {"hop": 1_000_001},
        {"max_frames": 65_537},
    ):
        with pytest.raises(ValueError):
            cymatics.compute_formant_waterfall(np.zeros(64), **bad_kw)
    ok_wf = cymatics.compute_formant_waterfall(np.zeros(64), sr=24000, n_fft=512)
    assert ok_wf["db_matrix"].size > 0 and np.all(np.isfinite(ok_wf["db_matrix"]))

    # 4. dsp.bandpass_noise and dsp.resample bound sample counts and sample rates
    for bad_n in (120_000_001, 10_000_000_000):
        with pytest.raises(ValueError):
            dsp.bandpass_noise(bad_n, 500, 1000, rng)
    with pytest.raises(ValueError):
        dsp.bandpass_noise(100, 500, 1000, rng, sr=384_001)
    with pytest.raises(ValueError):
        dsp.resample(np.ones(64, dtype=np.float32), 1, 10_000_000_000)
    with pytest.raises(ValueError):
        dsp.resample(np.ones(64, dtype=np.float32), 1, 384_001)
    with pytest.raises(ValueError):
        dsp.resample(np.ones(64, dtype=np.float32), 384_001, 24000)
    with pytest.raises(ValueError):
        dsp.resample(np.ones(500, dtype=np.float32), 1, 384_000)


def test_t5_r11_gap2_consent_init_protected_dirs_and_revoke_json_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prot_dir = tmp_path / "prot_audio"
    prot_dir.mkdir()
    prot_opus = prot_dir / "clip.opus"
    prot_opus.write_bytes(b"OggS_protected_opus_bytes")
    prot_ev = prot_dir / "ev.txt"
    prot_ev.write_text("protected evidence", encoding="utf-8")

    monkeypatch.setattr(paths, "PROTECTED_DIRS", [prot_dir])
    consent._protected_hashes.cache_clear()

    # 1. consent.init rejects evidence inside PROTECTED_DIRS (lexical path or symlink)
    slot_ev = tmp_path / "slot_ev"
    with pytest.raises(consent.ConsentError, match="protected"):
        consent.init(slot_ev, "Test", "self", "Test", ["tts_clone"], str(prot_ev))
    assert not (slot_ev / "consent.json").exists()

    slot_sym_ev = tmp_path / "slot_sym_ev"
    slot_sym_ev.mkdir()
    (slot_sym_ev / "sym_ev.txt").symlink_to(prot_ev)
    with pytest.raises(consent.ConsentError, match="protected"):
        consent.init(slot_sym_ev, "Test", "self", "Test", ["tts_clone"], "sym_ev.txt")
    assert not (slot_sym_ev / "consent.json").exists()

    # 2. consent.init rejects refs inside PROTECTED_DIRS (lexical path or symlink) when public scope absent
    slot_ref = tmp_path / "slot_ref"
    with pytest.raises(consent.ConsentError, match="protected"):
        consent.init(slot_ref, "Test", "self", "Test", ["tts_clone"], "signed consent pdf", refs=[(str(prot_opus), "hi")])
    assert not (slot_ref / "consent.json").exists()

    slot_sym_ref = tmp_path / "slot_sym_ref"
    slot_sym_ref.mkdir()
    (slot_sym_ref / "sym_ref.opus").symlink_to(prot_opus)
    with pytest.raises(consent.ConsentError, match="protected"):
        consent.init(slot_sym_ref, "Test", "self", "Test", ["tts_clone"], "signed consent pdf", refs=[("sym_ref.opus", "hi")])
    assert not (slot_sym_ref / "consent.json").exists()

    # Descriptive string evidence in non-protected folder works cleanly
    slot_ok = tmp_path / "slot_ok"
    rec_ok = consent.init(slot_ok, "Test", "self", "Test", ["tts_clone"], "signed consent pdf")
    assert rec_ok.is_file()

    # Real Amanda_Askell_Audio check (read-only)
    monkeypatch.undo()
    consent._protected_hashes.cache_clear()
    real_prot = paths.PROTECTED_DIRS[0]
    if real_prot.exists():
        opus_files = sorted(real_prot.rglob("*.opus"))
        if opus_files:
            slot_real = tmp_path / "slot_real"
            with pytest.raises(consent.ConsentError, match="protected"):
                consent.init(
                    slot_real,
                    "Test",
                    "self",
                    "Test",
                    ["tts_clone"],
                    "signed consent pdf",
                    refs=[(str(opus_files[0]), "hi")],
                )
            assert not (slot_real / "consent.json").exists()

    # 3. consent.revoke raises ConsentError cleanly on missing, corrupt, and non-dict JSON
    with pytest.raises(consent.ConsentError):
        consent.revoke(tmp_path / "missing_consent.json")
    corrupt_json = tmp_path / "corrupt_consent.json"
    corrupt_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(consent.ConsentError):
        consent.revoke(corrupt_json)
    list_json = tmp_path / "list_consent.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(consent.ConsentError):
        consent.revoke(list_json)

    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_rev_home")
    r = subprocess.run(
        cmd_base + ["consent", "revoke", "--record", str(list_json)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = r.stdout + r.stderr
    assert r.returncode != 0
    assert "Traceback" not in combined
    assert "error:" in combined.lower()


def test_t5_r11_gap3_studio_port_bounds_and_mood_react_state_validation(tmp_path: Path) -> None:
    # 1. studio.create_studio_server rejects out-of-range / non-int / bool port
    for bad_port in (-1, 65536, 99999, True, False, "8765", 8765.5):
        with pytest.raises(ValueError, match="port"):
            create_studio_server(port=bad_port, state_dir=tmp_path / "st")  # type: ignore[arg-type]

    # 2. Mood.load_dict validates dict structure and field types cleanly
    m = mood.Mood()
    for bad_payload in (
        [1, 2, 3],
        "not a dict",
        {"state": [1, 2]},
        {"state": {"excitement": float("nan")}},
        {"strikes": True},
        {"strikes": -1},
        {"boundary_i": True},
        {"boundary_i": -1},
        {"history": "bad"},
        {"history": [123]},
    ):
        with pytest.raises(ValueError):
            m.load_dict(bad_payload)  # type: ignore[arg-type]

    # 3. CLI studio --port out-of-range and react --state malformed JSON exit cleanly without Traceback
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_r11_home")

    bad_list_state = tmp_path / "bad_state.json"
    bad_list_state.write_text("[1, 2, 3]", encoding="utf-8")
    corrupt_state = tmp_path / "corrupt_state.json"
    corrupt_state.write_text("{bad json", encoding="utf-8")

    for argv in (
        ["studio", "--port", "-1", "--no-browser"],
        ["studio", "--port", "99999", "--no-browser"],
        ["react", "--user", "hi", "--reply", "hello", "-v", "zoe-native", "--state", str(bad_list_state)],
        ["react", "--user", "hi", "--reply", "hello", "-v", "zoe-native", "--state", str(corrupt_state)],
    ):
        r = subprocess.run(
            cmd_base + argv,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        combined = r.stdout + r.stderr
        assert r.returncode != 0, f"expected non-zero for {argv}: {combined}"
        assert "Traceback" not in combined, f"unexpected Traceback for {argv}:\n{combined}"
        assert "error:" in combined.lower(), f"expected error: for {argv}:\n{combined}"

    # ConsentError in react still propagates cleanly to BLOCKED (consent):
    r_con = subprocess.run(
        cmd_base + ["react", "--user", "hi", "--reply", "hello", "-v", "actor"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined_con = r_con.stdout + r_con.stderr
    assert r_con.returncode != 0
    assert "Traceback" not in combined_con
    assert "BLOCKED (consent):" in combined_con


def test_t5_r12_gap1_bounded_dsp_squeeze_vocode_fade_and_cli_vocode(tmp_path: Path) -> None:
    x64 = np.ones(64, dtype=np.float32)

    # 1. dsp.squeeze enforces MAX_DSP_SAMPLES on estimated output before resample_poly
    for bad_ratio in (1e-10, 1e-12):
        with pytest.raises(ValueError):
            dsp.squeeze(x64, ratio=bad_ratio)
    sq_ok = dsp.squeeze(x64, ratio=1.25)
    assert len(sq_ok) > 0 and np.all(np.isfinite(sq_ok))

    # 2. dsp.vocode enforces upper bounds on sr, n_bands, nfft (and nfft >= 2)
    for bad_kw in (
        {"n_bands": 4097},
        {"n_bands": 10_000_000_000},
        {"sr": 384_001},
        {"sr": 10_000_000_000},
        {"nfft": 1},
        {"nfft": 65_537},
        {"nfft": 10_000_000_000},
    ):
        with pytest.raises(ValueError):
            dsp.vocode(x64, x64, **bad_kw)

    t = np.linspace(0.0, 0.05, 512, endpoint=False, dtype=np.float32)
    mod = np.sin(2.0 * np.pi * 220.0 * t)
    car = np.cos(2.0 * np.pi * 330.0 * t)
    voc_ok = dsp.vocode(mod, car, sr=24000, n_bands=16, nfft=64, dry=0.1)
    assert len(voc_ok) == len(mod) and np.all(np.isfinite(voc_ok))

    # 3. dsp.fade validates sr and finite non-negative ms_in / ms_out (no OverflowError)
    for bad_sr in (0, -1, True, False, 384_001):
        with pytest.raises(ValueError):
            dsp.fade(x64, sr=bad_sr)  # type: ignore[arg-type]
    for bad_ms in (float("inf"), float("-inf"), float("nan"), -1.0, True, False, "5"):
        with pytest.raises(ValueError):
            dsp.fade(x64, ms_in=bad_ms)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dsp.fade(x64, ms_out=bad_ms)  # type: ignore[arg-type]

    # Huge finite ms_in clamps cleanly to len(y) without OverflowError
    faded_huge = dsp.fade(x64, ms_in=1e308, ms_out=0, sr=24000)
    assert len(faded_huge) == len(x64) and np.all(np.isfinite(faded_huge))
    assert faded_huge[0] == 0.0 and faded_huge[-1] == pytest.approx(1.0)

    # 4. synth.render_creative_preset("vocoder-choir", ..., n_bands=...) rejects unbounded n_bands
    with pytest.raises(ValueError):
        synth.render_creative_preset("vocoder-choir", "hi", n_bands=10_000_000_000)

    # 5. CLI `zoe-voice vocode ... --bands 10000000000` fails cleanly with error: and no allocation/Traceback
    carrier_wav = tmp_path / "carrier.wav"
    sf.write(str(carrier_wav), 0.25 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.2, 4800)), SR)
    out_wav = tmp_path / "vocoded.wav"
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_voc_home")
    r = subprocess.run(
        cmd_base + ["vocode", "hi", "--carrier", str(carrier_wav), "--bands", "10000000000", "-o", str(out_wav)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = r.stdout + r.stderr
    assert r.returncode != 0
    assert "Traceback" not in combined
    assert "allocate" not in combined.lower()
    assert "error:" in combined.lower()
    assert not out_wav.exists()


def test_t5_r12_gap2_studio_ipv6_loopback_and_ipv4_compat(tmp_path: Path) -> None:
    # Verify IPv4 loopback still works identically
    srv4 = create_studio_server(host="127.0.0.1", port=0, state_dir=tmp_path / "st4")
    th4 = threading.Thread(target=srv4.serve_forever, daemon=True)
    th4.start()
    try:
        c4, _, b4 = _http_req(f"http://127.0.0.1:{srv4.server_address[1]}/api/status")
        assert c4 == 200
        assert json.loads(b4)["honest_identity"] == HONEST_IDENTITY
    finally:
        srv4.shutdown()
        srv4.server_close()
        th4.join(timeout=3.0)

    # Probe host IPv6 loopback availability; if supported, verify Studio server binds & serves http://[::1]:port/api/status
    ipv6_ok = False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
            ipv6_ok = True
    except OSError:
        ipv6_ok = False

    if not ipv6_ok:
        pytest.skip("IPv6 loopback ::1 not available on host")

    srv6 = create_studio_server(host="::1", port=0, state_dir=tmp_path / "st6")
    th6 = threading.Thread(target=srv6.serve_forever, daemon=True)
    th6.start()
    try:
        port6 = srv6.server_address[1]
        c6, _, b6 = _http_req(f"http://[::1]:{port6}/api/status")
        assert c6 == 200, b6
        payload6 = json.loads(b6)
        assert payload6["honest_identity"] == HONEST_IDENTITY
    finally:
        srv6.shutdown()
        srv6.server_close()
        th6.join(timeout=3.0)

    # Verify CLI `zoe-voice studio --host ::1 --port 0 --no-browser` binds and serves IPv6
    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_v6_home")
    proc = subprocess.Popen(
        cmd_base + ["studio", "--host", "::1", "--port", "0", "--state-dir", str(tmp_path / "cli_st6"), "--no-browser"],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        m = re.search(r"http://\[::1\]:(\d+)/", line)
        assert m is not None, f"Expected http://[::1]:<port>/ banner, got: {line!r}"
        cli_port6 = int(m.group(1))
        c_cli, _, b_cli = _http_req(f"http://[::1]:{cli_port6}/api/status")
        assert c_cli == 200, b_cli
        assert json.loads(b_cli)["honest_identity"] == HONEST_IDENTITY
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_t5_r12_gap3_blend_weight_sum_finite_overflow_guard() -> None:
    with pytest.raises(ValueError, match="overflow"):
        voices.blend({"bf_emma": 1e308, "bf_isabella": 1e308})
    with pytest.raises(ValueError, match="overflow"):
        backends.KokoroBackend({"bf_emma": 1e308, "af_heart": 1e308})

    # Normal finite blends preserve expected language classification
    uk_spec = voices.blend({"bf_emma": 0.6, "bf_isabella": 0.4})
    assert uk_spec["lang"] == "en-gb"


def test_t5_r13_gap1_inspect_midi_zero_and_smpte_tpb(tmp_path: Path) -> None:
    def _write_raw_division_midi(out_path: Path, fmt: int, div_bytes: bytes) -> None:
        mid = mido.MidiFile(type=fmt, ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
        tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=192))
        mid.save(str(out_path))
        raw = bytearray(out_path.read_bytes())
        assert len(raw) >= 14 and raw[:4] == b"MThd"
        raw[12:14] = div_bytes
        out_path.write_bytes(bytes(raw))

    cmd_base = [str(VENV_CLI)] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli"]
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_r13_midi_home")

    for fmt in (0, 1):
        p_tpb0 = tmp_path / f"t{fmt}_tpb0.mid"
        _write_raw_division_midi(p_tpb0, fmt, b"\x00\x00")
        info0 = atari_midi.inspect_midi(p_tpb0)
        assert info0["tpb"] == 0
        assert info0["duration_s"] == 0.0
        assert any("SMPTE timecode division" in w for w in info0["warnings"])

        p_smpte = tmp_path / f"t{fmt}_smpte.mid"
        _write_raw_division_midi(p_smpte, fmt, b"\xe8\x28")  # -6104 signed 16-bit SMPTE division
        info_s = atari_midi.inspect_midi(p_smpte)
        assert info_s["tpb"] == -6104
        assert info_s["duration_s"] == 0.0
        assert any("SMPTE timecode division" in w for w in info_s["warnings"])

        for p_bad in (p_tpb0, p_smpte):
            r = subprocess.run(
                cmd_base + ["atari-midi", "inspect", str(p_bad)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert r.returncode == 0, r.stdout + r.stderr
            assert "Traceback" not in (r.stdout + r.stderr)
            cli_info = json.loads(r.stdout)
            assert cli_info["duration_s"] >= 0.0
            assert any("SMPTE timecode division" in w for w in cli_info["warnings"])

    # Standard PPQN MIDI still reports positive duration
    p_ok = tmp_path / "t0_ok.mid"
    _write_raw_division_midi(p_ok, 0, (192).to_bytes(2, "big"))
    info_ok = atari_midi.inspect_midi(p_ok)
    assert info_ok["tpb"] == 192
    assert info_ok["duration_s"] > 0.0


def test_t5_r13_gap2_dsp_float32_overflow_raises_value_error() -> None:
    huge = np.array([1e39, -1e39], dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            dsp.f32(huge)
        with pytest.raises(ValueError):
            dsp.normalize(np.ones(4, dtype=np.float32), target=1e39)
        with pytest.raises(ValueError):
            dsp.normalize(np.array([1e-300], dtype=np.float64), target=1e200)
        with pytest.raises(ValueError):
            dsp.normalize(np.array([1e-300, 0.0], dtype=np.float64), target=1e200)
        with pytest.raises(ValueError):
            dsp.limit(huge, ceiling=1e39)
        with pytest.raises(ValueError):
            dsp.limit(np.array([1e40, -1e40], dtype=np.float64), ceiling=1e39)
        with pytest.raises(ValueError):
            dsp.fade(huge)
        with pytest.raises(ValueError):
            dsp.resample(huge, 24000, 16000)
        with pytest.raises(ValueError):
            dsp.squeeze(huge, 1.2)
        with pytest.raises(ValueError):
            dsp.sample_hold(huge, 24000, 8000)
        with pytest.raises(ValueError):
            dsp.gain(np.array([1e30, -1e30], dtype=np.float64), 200.0)

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"

    # Extreme finite float64 inputs scaled into valid float32 range succeed cleanly
    sub_norm = dsp.normalize(np.array([1e-310, 0.0], dtype=np.float64), target=0.9)
    assert sub_norm.dtype == np.float32 and np.all(np.isfinite(sub_norm))
    assert float(np.max(np.abs(sub_norm))) == pytest.approx(0.9, abs=1e-5)

    huge_lim = dsp.limit(np.array([1e308, -1e308], dtype=np.float64), ceiling=0.95)
    assert huge_lim.dtype == np.float32 and np.all(np.isfinite(huge_lim))
    assert float(np.max(np.abs(huge_lim))) == pytest.approx(0.95, abs=1e-5)


def test_t5_r13_gap3_kokoro_mutate_validation_and_finite_style() -> None:
    for bad_mutate in ("bad", [], 0, 1e39, True):
        with pytest.raises(ValueError):
            backends.KokoroBackend({"bf_emma": 1.0}, mutate=bad_mutate)  # type: ignore[arg-type]

    for bad_seed in (True, False, 1.5, -1, "0"):
        with pytest.raises(ValueError):
            backends.KokoroBackend({"bf_emma": 1.0}, mutate={"seed": bad_seed, "amount": 0.05})  # type: ignore[dict-item]

    for bad_amt in (float("nan"), float("inf"), float("-inf"), -0.1, True, False, "0.1", 1e39, 1e308):
        with pytest.raises(ValueError):
            backends.KokoroBackend({"bf_emma": 1.0}, mutate={"seed": 0, "amount": bad_amt})  # type: ignore[dict-item]

    # Breeding with huge mutate fails cleanly with ValueError when instantiating KokoroBackend
    bred_huge = voices.breed(seed=0, mutate=1e39)
    with pytest.raises(ValueError):
        voices.make_backend(bred_huge)

    # Valid finite mutate produces finite style and valid audio synthesis
    kb_empty = backends.KokoroBackend({"bf_emma": 1.0}, mutate={})
    assert np.all(np.isfinite(kb_empty.style))

    kb_ok = backends.KokoroBackend({"bf_emma": 1.0}, mutate={"seed": 7, "amount": 0.05})
    assert kb_ok.style.dtype == np.float32
    assert np.all(np.isfinite(kb_ok.style))
    audio = kb_ok.synth("hello")
    assert len(audio) > 0 and audio.dtype == np.float32 and np.all(np.isfinite(audio))







