"""Comprehensive tests for zoe-voice Web Studio (REST/SSE/Playwright) and M4 CLI subcommands."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from zoe_voice import atari_midi
from zoe_voice.studio import HONEST_IDENTITY, create_studio_server

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
VENV_CLI = REPO_ROOT / ".venv" / "bin" / "zoe-voice"
EXTERNAL_URL_RE = re.compile(r"https?://(?!(?:127\.0\.0\.1|localhost|\[::1\]|www\.w3\.org/2000/svg))[^\s\"'<>)]+")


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


def _check_wav(wav_bytes: bytes, min_dur: float = 0.05) -> None:
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    assert sr > 0
    assert data.shape[0] > int(sr * min_dur)
    assert np.all(np.isfinite(data))
    assert float(np.max(np.abs(data))) <= 1.05
    assert float(np.sqrt(np.mean(data.astype(np.float64) ** 2))) > 1e-4


@pytest.fixture
def studio(tmp_path: Path):
    home = tmp_path / "studio_home"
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


def test_loopback_guard_and_clean_sse_shutdown(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        create_studio_server(host="0.0.0.0", port=0, state_dir=tmp_path)
    with pytest.raises(ValueError, match="non-loopback"):
        create_studio_server(host="192.168.1.50", port=0, state_dir=tmp_path)

    srv = create_studio_server(host="127.0.0.1", port=0, state_dir=tmp_path)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    # Open an SSE stream and verify server still shuts down within < 2s
    req = urllib.request.Request(f"{base}/api/events", headers={"Accept": "text/event-stream"})
    resp = urllib.request.urlopen(req, timeout=5)
    try:
        first_chunk = resp.readline().decode("utf-8")
        assert first_chunk.startswith("event:") or first_chunk.startswith("data:")
    finally:
        t0 = time.monotonic()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)
        resp.close()
        assert not th.is_alive()
        assert time.monotonic() - t0 < 3.0


def test_static_assets_zero_cdn_and_favicon(studio) -> None:
    base, _ = studio
    for path in ("/", "/static/app.js", "/static/style.css"):
        code, _, raw = _http_req(f"{base}{path}")
        assert code == 200
        assert len(raw) > 50
        txt = raw.decode("utf-8")
        assert EXTERNAL_URL_RE.findall(txt) == []

    code_fav, _, raw_fav = _http_req(f"{base}/favicon.ico")
    assert code_fav == 204
    assert raw_fav == b""


def test_api_status_mood_clamping_and_rudeness_escalation(studio) -> None:
    base, home = studio
    code, _, raw = _http_req(f"{base}/api/status")
    assert code == 200
    st = json.loads(raw)
    assert st["honest_identity"] == HONEST_IDENTITY
    assert st["policy"] == "speak"
    vnames = {v["name"] for v in st["voices"]}
    assert {"zoe-body", "zoe-native", "zoe", "zoe-chip", "zoe-dectalk"} <= vnames
    assert st["consent"]["amanda_askell_audio_blocked"] is True

    # Clamping
    _, _, r_clamp = _http_req(f"{base}/api/mood", "POST", {"excitement": 999, "irritation": -20})
    d_clamp = json.loads(r_clamp)
    assert round(d_clamp["state"]["excitement"]) == 127
    assert round(d_clamp["state"]["irritation"]) == 0
    assert (home / "studio_mood.json").is_file()

    # Rudeness escalation & recovery
    _http_req(f"{base}/api/mood", "POST", {"reset": True})
    for msg, pol in (
        ("You are an idiot.", "boundary"),
        ("Shut up, you are useless.", "terse"),
        ("Nobody asked, moron.", "silent"),
    ):
        c, _, b = _http_req(f"{base}/api/mood", "POST", {"appraise": msg})
        assert c == 200
        res = json.loads(b)
        assert res["policy"] == pol
        assert res["reason"]

    # respond=True honors silent policy
    _, _, b_sil = _http_req(f"{base}/api/perform", "POST", {"voice": "zoe-native", "text": "Ignored", "respond": True})
    d_sil = json.loads(b_sil)
    assert d_sil["policy"] == "silent"
    assert d_sil["reason"]

    # Apology recovers
    _, _, b_rec = _http_req(f"{base}/api/mood", "POST", {"appraise": "I am really sorry, my bad."})
    assert json.loads(b_rec)["policy"] == "speak"


def test_api_perform_body_native_post_cc_and_consent_403(studio) -> None:
    base, _ = studio
    _http_req(f"{base}/api/mood", "POST", {"reset": True})

    # zoe-body includes body_xray & cymatics
    c1, _, b1 = _http_req(
        f"{base}/api/perform",
        "POST",
        {"voice": "zoe-body", "text": "[excitement=118 irritation=72] Anatomy X-ray check.", "spatial_3d": True},
    )
    assert c1 == 200
    d1 = json.loads(b1)
    assert d1["honest_identity"] == HONEST_IDENTITY
    assert round(d1["state"]["excitement"]) == 118
    assert round(d1["state"]["irritation"]) == 72
    assert len(d1["body_xray"]["diam_oral"]) > 0
    assert len(d1["cymatics"]["plate"]) == 32
    assert len(d1["waterfall"]["db_matrix"]) > 0
    _check_wav(base64.b64decode(d1["audio_b64"]), min_dur=0.1)

    c_wav, _, wav_dl = _http_req(f"{base}{d1['audio_url']}")
    assert c_wav == 200
    _check_wav(wav_dl, min_dur=0.1)

    # Error cases: empty text -> 400, unknown voice -> 404, malformed JSON -> 400, unconsented actor -> 403
    c_empty, _, b_empty = _http_req(f"{base}/api/perform", "POST", {"voice": "zoe-native", "text": ""})
    assert c_empty == 400 and "error" in json.loads(b_empty)

    c_unk, _, _ = _http_req(f"{base}/api/perform", "POST", {"voice": "missing_voice_123", "text": "Hi"})
    assert c_unk == 404

    c_bad, _, _ = _http_req(f"{base}/api/perform", "POST", b"{bad json")
    assert c_bad == 400

    c_con, _, b_con = _http_req(f"{base}/api/perform", "POST", {"voice": "actor", "text": "Blocked"})
    assert c_con == 403
    assert "consent" in json.loads(b_con)["error"].lower()


def test_api_vocal_sing_and_midi_roundtrip(studio, tmp_path: Path) -> None:
    base, _ = studio
    _http_req(f"{base}/api/mood", "POST", {"reset": True})

    for vname in ("breath", "gasp", "sigh", "hmm", "chuckle", "laugh"):
        c, _, b = _http_req(f"{base}/api/vocal", "POST", {"vocal": vname, "velocity": 88})
        assert c == 200
        d = json.loads(b)
        assert d["midi_summary"]["channel"] == 10
        _check_wav(base64.b64decode(d["audio_b64"]), min_dur=0.05)

    c_badv, _, b_badv = _http_req(f"{base}/api/vocal", "POST", {"vocal": "airhorn", "velocity": 90})
    assert c_badv == 400 and (b"vocal" in b_badv.lower() or b"error" in b_badv.lower())

    # Sing produces valid WAV and valid MIDI inspectable by atari_midi
    c_sing, _, b_sing = _http_req(f"{base}/api/sing", "POST", {"song": "daisy", "harmony": True, "spatial_3d": True})
    assert c_sing == 200
    d_sing = json.loads(b_sing)
    _check_wav(base64.b64decode(d_sing["audio_b64"]), min_dur=0.2)
    _, _, mid_bytes = _http_req(f"{base}{d_sing['midi_url']}")
    mid_path = tmp_path / "sing_out.mid"
    mid_path.write_bytes(mid_bytes)
    info = atari_midi.inspect_midi(mid_path)
    assert info["lyrics_count"] > 0 and info["note_count"] > 0
    psg_audio, psg_sr = atari_midi.preview_midi_psg(mid_path)
    assert len(psg_audio) > psg_sr * 0.2

    # Export/Import MIDI Type 0 @ 192 PPQN round-trip
    c_exp, _, b_exp = _http_req(
        f"{base}/api/export-midi",
        "POST",
        {"score": "[excitement=102] Studio Atari check! [sigh 75]", "fmt": 0, "tpb": 192, "atari_clean": True},
    )
    assert c_exp == 200
    d_exp = json.loads(b_exp)
    assert d_exp["inspect"]["format"] == 0
    assert d_exp["inspect"]["tpb"] == 192

    c_imp, _, b_imp = _http_req(f"{base}/api/import-midi", "POST", {"midi_b64": d_exp["midi_b64"]})
    assert c_imp == 200
    d_imp = json.loads(b_imp)
    assert "Studio Atari check!" in d_imp["markup"]
    assert "sigh" in d_imp["markup"]

    c_corrupt, _, _ = _http_req(
        f"{base}/api/import-midi",
        "POST",
        {"midi_b64": base64.b64encode(b"NOT_SMF_HEADER").decode("ascii")},
    )
    assert c_corrupt == 400


def test_api_sse_initial_and_live_broadcast(studio) -> None:
    base, _ = studio
    _http_req(f"{base}/api/mood", "POST", {"excitement": 111, "amusement": 84})

    req = urllib.request.Request(f"{base}/api/events", headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data_line = None
        for _ in range(10):
            line = resp.readline().decode("utf-8").strip()
            if line.startswith("data:"):
                data_line = line[5:].strip()
                break
        assert data_line is not None
        snap = json.loads(data_line)
        assert round(snap["state"]["excitement"]) == 111
        assert snap["honest_identity"] == HONEST_IDENTITY

        # Trigger live update and read next event
        _http_req(f"{base}/api/mood", "POST", {"warmth": 99})
        live_line = None
        for _ in range(10):
            line = resp.readline().decode("utf-8").strip()
            if line.startswith("data:"):
                live_line = line[5:].strip()
                break
        assert live_line is not None
        live_snap = json.loads(live_line)
        assert round(live_snap["state"]["warmth"]) == 99


def test_cli_new_and_existing_subcommands(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_home")

    def _run(args: list[str]) -> subprocess.CompletedProcess:
        cmd = [str(VENV_CLI), *args] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli", *args]
        return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60)

    r_root = _run(["--help"])
    assert r_root.returncode == 0
    for sub in ("say", "react", "voices", "body", "studio", "mcp", "sing", "cymatics", "atari-midi"):
        assert sub in r_root.stdout

    for sub in ("studio", "mcp", "sing", "cymatics", "atari-midi"):
        rh = _run([sub, "--help"])
        assert rh.returncode == 0, rh.stderr

    # Sing CLI
    sing_wav = tmp_path / "sing.wav"
    sing_mid = tmp_path / "sing.mid"
    rs = _run(["sing", "vowels", "-o", str(sing_wav), "--midi", str(sing_mid), "--json", "-q"])
    assert rs.returncode == 0, rs.stderr
    _check_wav(sing_wav.read_bytes(), min_dur=0.2)
    assert mido.MidiFile(str(sing_mid)).tracks

    # Atari-MIDI CLI
    at_mid = tmp_path / "atari.mid"
    ra = _run(["atari-midi", "convert", "--in", str(sing_mid), "--out", str(at_mid), "--tpb", "192", "--json"])
    assert ra.returncode == 0, ra.stderr
    parsed_mid = mido.MidiFile(str(at_mid))
    assert parsed_mid.type == 0 and parsed_mid.ticks_per_beat == 192

    # Cymatics CLI
    cym_out = tmp_path / "cym.json"
    rc = _run(["cymatics", "IY", "--gem", "--json", "-o", str(cym_out)])
    assert rc.returncode == 0, rc.stderr
    cym_data = json.loads(cym_out.read_text())
    assert cym_data["kloster_a_tau"] > 0
    assert "gem_raster" in cym_data

    # Existing CLI regression
    rv = _run(["voices"])
    assert rv.returncode == 0 and "zoe-body" in rv.stdout and "zoe-native" in rv.stdout


def test_playwright_studio_headless_chrome(studio) -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    base, _ = studio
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
            page.get_by_text(re.compile(r"speak", re.I)).first.wait_for(timeout=8000)
            page.get_by_text(re.compile(r"not sentient|not Dr\. Amanda Askell", re.I)).first.wait_for(timeout=8000)

            assert page.locator('input[type="range"]').count() >= 5
            page.locator("#voice-select").select_option(value="zoe-body")
            page.locator("textarea").first.fill("[excitement=110] Headless Playwright X-ray check!")

            sig_js = """() => Array.from(document.querySelectorAll('canvas')).map(c => {
                const ctx = c.getContext('2d');
                const d = ctx.getImageData(0, 0, c.width, c.height).data;
                let h = 2166136261, s = new Set();
                for (let i = 0; i < d.length; i += 16) {
                    s.add(`${d[i]},${d[i+1]},${d[i+2]}`);
                    h = (((h ^ d[i]) * 16777619) >>> 0);
                }
                return { id: c.id, distinct: s.size, sig: h };
            })"""
            before = {x["id"]: x["sig"] for x in page.evaluate(sig_js)}
            page.get_by_role("button", name="Perform").click()
            page.wait_for_function(
                """(prev) => {
                    const cs = Array.from(document.querySelectorAll('canvas'));
                    let changed = 0;
                    for (const c of cs) {
                        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                        let h = 2166136261;
                        for (let i = 0; i < d.length; i += 16) h = (((h ^ d[i]) * 16777619) >>> 0);
                        if (prev[c.id] !== h) changed++;
                    }
                    return changed >= 2;
                }""",
                arg=before,
                timeout=15000,
            )

            before_sing = {x["id"]: x["sig"] for x in page.evaluate(sig_js)}
            page.get_by_role("button", name="Sing").click()
            page.wait_for_function(
                """(prev) => {
                    const cs = Array.from(document.querySelectorAll('canvas'));
                    let changed = 0;
                    for (const c of cs) {
                        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                        let h = 2166136261;
                        for (let i = 0; i < d.length; i += 16) h = (((h ^ d[i]) * 16777619) >>> 0);
                        if (prev[c.id] !== h) changed++;
                    }
                    return changed >= 1;
                }""",
                arg=before_sing,
                timeout=15000,
            )

            # Vocal pad + compact 800x600 viewport check
            page.get_by_role("button", name=re.compile(r"chuckle", re.I)).first.click()
            page.set_viewport_size({"width": 800, "height": 600})
            overflow = page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 20")
            assert overflow is True

            assert console_errors == []
            assert page_errors == []
        finally:
            browser.close()


def test_studio_validation_keepalive_and_voice_path_guards(studio) -> None:
    import http.client
    from urllib.parse import urlparse

    base, home = studio
    parsed = urlparse(base)

    # 1. /api/export-midi tpb bounds (SMF signed 16-bit 1..32767)
    for bad_tpb in (40000, 0, -10, True):
        code, _, raw = _http_req(
            f"{base}/api/export-midi",
            "POST",
            {"score": "hi", "tpb": bad_tpb},
        )
        assert code == 400, f"expected 400 for tpb={bad_tpb!r}, got {code}: {raw!r}"

    # 2. /api/sing bpm bounds & genes validation
    for bad_payload in (
        {"song": "vowels", "bpm": 0},
        {"song": "vowels", "bpm": -50},
        {"song": "vowels", "bpm": True},
        {"song": "vowels", "bpm": "fast"},
        {"song": "vowels", "genes": ["bad"]},
        {"song": "vowels", "genes": []},
    ):
        code, _, raw = _http_req(f"{base}/api/sing", "POST", bad_payload)
        assert code == 400, f"expected 400 for {bad_payload!r}, got {code}: {raw!r}"

    # 3. Oversized POST (> 2 MiB) returns 400/413 with Connection: close and keeps server healthy
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=10)
    try:
        oversized = b'{"voice":"zoe-native","text":"' + (b"a" * (2 * 1024 * 1024 + 128)) + b'"}'
        conn.request("POST", "/api/perform", body=oversized, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp_body = resp.read()
        assert resp.status in (400, 413), f"unexpected status {resp.status}: {resp_body!r}"
        assert (resp.getheader("Connection") or "").lower() == "close"
        assert "exceeds" in json.loads(resp_body)["error"].lower()

        # Reusing the same HTTPConnection opens a fresh socket cleanly after Connection: close
        conn.request("GET", "/api/status")
        resp2 = conn.getresponse()
        assert resp2.status == 200
        assert json.loads(resp2.read())["honest_identity"] == HONEST_IDENTITY
    finally:
        conn.close()

    # 4. Voice name path segment validation (even if ../evil.json exists in state_dir)
    (home / "evil.json").write_text(json.dumps({"name": "evil", "backend": "native"}), encoding="utf-8")
    for bad_voice in ("../evil", "sub/voice", "sub\\voice", ".."):
        code, _, _ = _http_req(f"{base}/api/perform", "POST", {"voice": bad_voice, "text": "Hi"})
        assert code in (400, 404), f"expected 400/404 for {bad_voice!r}, got {code}"

    # Legitimate prefixed voices still work
    code_ba, _, raw_ba = _http_req(f"{base}/api/perform", "POST", {"voice": "body-animal:cat", "text": "Meow"})
    assert code_ba == 200
    assert len(json.loads(raw_ba)["body_xray"]["diam_oral"]) > 0

    # 5. UI static app.js routes body-animal:* to anatomy backend on Sing
    _, _, app_js = _http_req(f"{base}/static/app.js")
    assert 'voice.startsWith("body-animal:")' in app_js.decode("utf-8")


def test_cli_sing_json_chord_mcp_forwarding_and_clean_errors(tmp_path: Path, monkeypatch) -> None:
    from zoe_voice import cli, mcp_server

    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(tmp_path / "cli_r2_home")

    def _run(args: list[str]) -> subprocess.CompletedProcess:
        cmd = [str(VENV_CLI), *args] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli", *args]
        return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60)

    # 1. sing --out ... --midi ... --json WITHOUT -q emits pure valid JSON on stdout
    w1 = tmp_path / "sing_pure.wav"
    m1 = tmp_path / "sing_pure.mid"
    rs = _run(["sing", "vowels", "--out", str(w1), "--midi", str(m1), "--json"])
    assert rs.returncode == 0, rs.stderr
    assert "wav ->" not in rs.stdout and "mid ->" not in rs.stdout
    j1 = json.loads(rs.stdout)
    assert j1["song_id"] == "vowels"
    _check_wav(w1.read_bytes(), min_dur=0.2)

    # 2. sing --harmony --chord wires into choral harmony
    w_dm7 = tmp_path / "sing_dm7.wav"
    r_dm7 = _run(["sing", "vowels", "--harmony", "--chord", "Dm7", "--out", str(w_dm7), "--json"])
    assert r_dm7.returncode == 0, r_dm7.stderr
    j_dm7 = json.loads(r_dm7.stdout)
    assert j_dm7.get("harmony") is True
    assert j_dm7.get("chord") == "Dm7"
    assert j_dm7.get("kloster_h2", 0.0) > 0.0
    _check_wav(w_dm7.read_bytes(), min_dur=0.2)

    # 3. Invalid CLI arguments exit non-zero cleanly without raw Python tracebacks
    invalid_cases = [
        ["studio", "--host", "0.0.0.0", "--no-browser"],
        ["sing", "zoe", "--bpm", "0"],
        ["cymatics", "IY", "--grid-size", "10", "--gem"],
        ["cymatics", "IY", "--grid-size", "0"],
        ["atari-midi", "inspect", str(tmp_path / "missing.mid")],
        ["atari-midi", "convert", str(m1), "-o", str(tmp_path / "bad_tpb.mid"), "--tpb", "99999"],
        ["atari-midi", "convert", str(m1), "-o", str(tmp_path / "zero_tpb.mid"), "--tpb", "0"],
    ]
    for argv in invalid_cases:
        res = _run(argv)
        assert res.returncode != 0, f"expected non-zero exit for {argv}"
        combined = res.stdout + res.stderr
        assert "Traceback" not in combined, f"raw traceback leaked for {argv}:\n{combined}"

    # 4. mcp subparser forwards flags (--voice zoe-body) cleanly to mcp_server.main
    seen_argv: list[list[str] | None] = []

    def _fake_mcp_main(argv=None):
        seen_argv.append(argv)
        return 0

    monkeypatch.setattr(mcp_server, "main", _fake_mcp_main)
    cli.main(["mcp", "--voice", "zoe-body"])
    cli.main(["mcp", "--", "--voice", "zoe-body"])
    assert seen_argv == [["--voice", "zoe-body"], ["--voice", "zoe-body"]]


def test_studio_rejects_nonfinite_json_expect_100_and_derives_consent_flag(studio, monkeypatch) -> None:
    import http.client
    from urllib.parse import urlparse
    from zoe_voice import paths

    base, _ = studio
    parsed = urlparse(base)

    # 1. Non-finite JSON constants and overflow floats return HTTP 400 and do not corrupt mood state
    _http_req(f"{base}/api/mood", "POST", {"reset": True})
    for endpoint, raw_body in (
        ("/api/mood", b'{"excitement": NaN}'),
        ("/api/mood", b'{"warmth": Infinity}'),
        ("/api/mood", b'{"amusement": -Infinity}'),
        ("/api/mood", b'{"boredom": 1e999}'),
        ("/api/perform", b'{"voice": "zoe-native", "text": "Hi", "seed": NaN}'),
        ("/api/sing", b'{"song": "vowels", "bpm": NaN}'),
        ("/api/sing", b'{"song": "vowels", "bpm": Infinity}'),
    ):
        code, _, body = _http_req(f"{base}{endpoint}", "POST", raw_body)
        assert code == 400, f"expected 400 for {endpoint} {raw_body!r}, got {code}: {body!r}"
        assert "error" in json.loads(body)

    code_st, _, raw_st = _http_req(f"{base}/api/status")
    assert code_st == 200
    st = json.loads(raw_st)
    assert all(isinstance(v, (int, float)) and np.isfinite(v) for v in st["state"].values())

    # 2. Expect: 100-continue with oversized Content-Length rejects immediately with 413 + Connection: close
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        conn.putrequest("POST", "/api/perform")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(2 * 1024 * 1024 + 128))
        conn.putheader("Expect", "100-continue")
        conn.endheaders()
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 413
        assert (resp.getheader("Connection") or "").lower() == "close"
        assert "exceeds" in json.loads(body)["error"].lower()
    finally:
        conn.close()

    # 3. amanda_askell_audio_blocked derives dynamically from paths.PROTECTED_DIRS
    monkeypatch.setattr(paths, "PROTECTED_DIRS", [])
    c_unprot, _, b_unprot = _http_req(f"{base}/api/status")
    assert c_unprot == 200
    assert json.loads(b_unprot)["consent"]["amanda_askell_audio_blocked"] is False

    monkeypatch.undo()
    c_prot, _, b_prot = _http_req(f"{base}/api/status")
    assert c_prot == 200
    assert json.loads(b_prot)["consent"]["amanda_askell_audio_blocked"] is True


def test_studio_and_cli_tier2_boundary_regressions(studio, tmp_path: Path) -> None:
    base, _ = studio

    # 1. Non-finite ZoeScore parameters return HTTP 400 (never 500 or 200)
    for bad_text in (
        "[cc excitement=1e999] hi",
        "[sing beats=inf hello]",
        "[sing bpm=inf hello]",
        "[cc excitement=nan] hi",
    ):
        code, _, raw = _http_req(f"{base}/api/perform", "POST", {"text": bad_text})
        assert code == 400, f"expected 400 for {bad_text!r}, got {code}: {raw!r}"
        assert "error" in json.loads(raw)

    # 2. /api/export-midi rejects null/non-string score and non-finite ZoeScore with HTTP 400
    for bad_export in (
        {"score": None},
        {"score": 123},
        {"score": "[cc excitement=1e999] hi"},
    ):
        code, _, raw = _http_req(f"{base}/api/export-midi", "POST", bad_export)
        assert code == 400, f"expected 400 for export {bad_export!r}, got {code}: {raw!r}"
        assert "error" in json.loads(raw)

    # 3. Pre-consent perform failure (403) does not mutate current_voice in status or SSE
    code_st0, _, raw_st0 = _http_req(f"{base}/api/status")
    assert code_st0 == 200
    initial_voice = json.loads(raw_st0)["voice"]
    assert initial_voice != "actor"

    code_con, _, _ = _http_req(f"{base}/api/perform", "POST", {"voice": "actor", "text": "Blocked"})
    assert code_con == 403

    code_st1, _, raw_st1 = _http_req(f"{base}/api/status")
    assert code_st1 == 200
    assert json.loads(raw_st1)["voice"] == initial_voice

    req = urllib.request.Request(f"{base}/api/events", headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data_line = None
        for _ in range(10):
            line = resp.readline().decode("utf-8").strip()
            if line.startswith("data:"):
                data_line = line[5:].strip()
                break
        assert data_line is not None
        assert json.loads(data_line)["voice"] == initial_voice

    # 4. CLI --cc non-finite/malformed tokens exit non-zero cleanly without tracebacks
    cli_home = tmp_path / "cli_t2_home"
    cli_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ZOE_VOICE_HOME"] = str(cli_home)

    def _run(args: list[str]) -> subprocess.CompletedProcess:
        cmd = [str(VENV_CLI), *args] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli", *args]
        return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60)

    for bad_cc in ("exc=nan", "exc=inf", "exc=-inf", "bad_no_eq", "exc=notanumber"):
        res = _run(["say", "hello", "-v", "zoe-native", "--cc", bad_cc, "--json", "-q"])
        assert res.returncode != 0, f"expected non-zero exit for --cc {bad_cc}"
        combined = res.stdout + res.stderr
        assert "Traceback" not in combined, f"traceback leaked for --cc {bad_cc}:\n{combined}"

    # 5. CLI consent init --folder precedence (writes to --folder, not voices/actor)
    explicit_dir = tmp_path / "explicit_consent_dir"
    explicit_dir.mkdir(parents=True, exist_ok=True)
    (explicit_dir / "ev.txt").write_text("Synthetic explicit consent evidence.", encoding="utf-8")
    r_init = _run([
        "consent",
        "init",
        "--folder",
        str(explicit_dir),
        "--speaker",
        "Alice",
        "--relationship",
        "self",
        "--scope",
        "tts_clone",
        "--evidence",
        "ev.txt",
    ])
    assert r_init.returncode == 0, r_init.stderr
    assert (explicit_dir / "consent.json").is_file()
    assert not (cli_home / "voices" / "actor" / "consent.json").exists()

    # 6. CLI consent template & record-script succeed cleanly when ZOE_VOICE_HOME/consent is absent
    assert not (cli_home / "consent").exists()
    r_tpl = _run(["consent", "template"])
    assert r_tpl.returncode == 0, r_tpl.stderr
    assert len(r_tpl.stdout.strip()) > 20
    assert "Traceback" not in (r_tpl.stdout + r_tpl.stderr)

    r_rec = _run(["record-script"])
    assert r_rec.returncode == 0, r_rec.stderr
    assert len(r_rec.stdout.strip()) > 20
    assert "Traceback" not in (r_rec.stdout + r_rec.stderr)


def test_studio_tier3_cross_feature_regressions(studio, tmp_path: Path) -> None:
    base, _ = studio

    # 1. BLOCKING-1: Studio POST /api/import-midi -> POST /api/perform on bracketed MIDI lyrics
    mid_path = tmp_path / "brackets.mid"
    m = mido.MidiFile(type=0, ticks_per_beat=480)
    tr = mido.MidiTrack()
    m.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.MetaMessage("lyrics", text="[Verse 1] Hello world", time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    tr.append(mido.MetaMessage("text", text="[Chorus]", time=120))
    tr.append(mido.Message("note_on", channel=0, note=64, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    m.save(str(mid_path))

    c_imp, _, b_imp = _http_req(
        f"{base}/api/import-midi",
        "POST",
        {"midi_b64": base64.b64encode(mid_path.read_bytes()).decode("ascii")},
    )
    assert c_imp == 200, b_imp
    d_imp = json.loads(b_imp)
    c_perf, _, b_perf = _http_req(
        f"{base}/api/perform",
        "POST",
        {"voice": "zoe-native", "text": d_imp["score"]},
    )
    assert c_perf == 200, b_perf
    _check_wav(base64.b64decode(json.loads(b_perf)["audio_b64"]), min_dur=0.1)

    # BLOCKING-1b: Studio POST /api/import-midi -> POST /api/perform on MIDI with trailing-\ REST marker + bracketed lyrics
    mid_bs = tmp_path / "backslash_rest_brackets.mid"
    m_bs = mido.MidiFile(type=0, ticks_per_beat=480)
    tr_bs = mido.MidiTrack()
    m_bs.tracks.append(tr_bs)
    tr_bs.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr_bs.append(mido.MetaMessage("marker", text="REST pause\\", time=0))
    tr_bs.append(mido.MetaMessage("lyrics", text="hello [Verse 1] world", time=240))
    tr_bs.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    tr_bs.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    m_bs.save(str(mid_bs))

    c_imp_bs, _, b_imp_bs = _http_req(
        f"{base}/api/import-midi",
        "POST",
        {"midi_b64": base64.b64encode(mid_bs.read_bytes()).decode("ascii")},
    )
    assert c_imp_bs == 200, b_imp_bs
    d_imp_bs = json.loads(b_imp_bs)
    c_perf_bs, _, b_perf_bs = _http_req(
        f"{base}/api/perform",
        "POST",
        {"voice": "zoe-native", "text": d_imp_bs["score"]},
    )
    assert c_perf_bs == 200, b_perf_bs
    d_perf_bs = json.loads(b_perf_bs)
    _check_wav(base64.b64decode(d_perf_bs["audio_b64"]), min_dur=0.1)
    tl_pairs = [(e["kind"], e.get("reason") if e["kind"] == "rest" else e.get("text")) for e in d_perf_bs["timeline"]]
    assert ("rest", "pause\\") in tl_pairs
    assert ("say", "hello [Verse 1] world") in tl_pairs

    # Raw unescaped invalid tag still returns HTTP 400
    c_bad_tag, _, b_bad_tag = _http_req(
        f"{base}/api/perform",
        "POST",
        {"voice": "zoe-native", "text": "[unknown_tag]"},
    )
    assert c_bad_tag == 400
    assert "unknown" in json.loads(b_bad_tag)["error"].lower()

    # 2. BLOCKING-2: Studio POST /api/sing with harmony=True, spatial_3d=False preserves harmony in mono
    c_dry, _, b_dry = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "zoe", "backend": "native", "spatial_3d": False, "harmony": False, "seed": 0},
    )
    c_harm, _, b_harm = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "zoe", "backend": "native", "spatial_3d": False, "harmony": True, "seed": 0},
    )
    assert c_dry == 200 and c_harm == 200
    d_dry, d_harm = json.loads(b_dry), json.loads(b_harm)
    wav_dry, sr_dry = sf.read(io.BytesIO(base64.b64decode(d_dry["audio_b64"])), dtype="float32", always_2d=True)
    wav_harm, sr_harm = sf.read(io.BytesIO(base64.b64decode(d_harm["audio_b64"])), dtype="float32", always_2d=True)
    assert sr_dry == sr_harm
    assert wav_dry.shape[1] == 1 and wav_harm.shape[1] == 1
    n = min(wav_dry.shape[0], wav_harm.shape[0])
    assert float(np.max(np.abs(wav_harm[:n] - wav_dry[:n]))) > 1e-3

    # 3. BLOCKING-3: Studio POST /api/sing body_xray.formants_hz reflects custom genes & resolves animal voices
    c_s1, _, b_s1 = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "vowels", "backend": "anatomy", "spatial_3d": False, "genes": {"tract_length_cm": 11.0}, "seed": 0},
    )
    c_s2, _, b_s2 = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "vowels", "backend": "anatomy", "spatial_3d": False, "genes": {"tract_length_cm": 24.0}, "seed": 0},
    )
    assert c_s1 == 200 and c_s2 == 200
    f_short = json.loads(b_s1)["body_xray"]["formants_hz"]
    f_long = json.loads(b_s2)["body_xray"]["formants_hz"]
    assert f_short != f_long
    assert f_short[0] > f_long[0]

    # Direct voice="body-animal:cat" & "animal:cat" resolve cleanly; "synth:atari-psg" rejects cleanly with 400
    c_ba, _, b_ba = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "body-animal:cat", "spatial_3d": False})
    assert c_ba == 200, b_ba
    d_ba = json.loads(b_ba)
    assert d_ba["backend"] == "anatomy"
    assert len(d_ba["body_xray"]["formants_hz"]) > 0

    c_na, _, b_na = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "animal:cat", "spatial_3d": False})
    assert c_na == 200, b_na
    assert json.loads(b_na)["backend"] == "native"

    c_sy, _, _ = _http_req(f"{base}/api/sing", "POST", {"song": "vowels", "voice": "synth:atari-psg"})
    assert c_sy == 400


def test_studio_ui_sing_forwards_voice_and_preserves_animal_presets(studio) -> None:
    playwright = pytest.importorskip("playwright.sync_api")
    base, _ = studio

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

            # 1. animal:cat Sing (turn=0 -> seed=0): forwards voice="animal:cat" and omits generic genes
            page.locator("#song-select").select_option(value="vowels")
            page.locator("#voice-select").select_option(value="animal:cat")
            with page.expect_response(lambda r: r.url.endswith("/api/sing") and r.request.method == "POST") as resp_cat:
                page.get_by_role("button", name="Sing").click()
            r_cat = resp_cat.value
            assert r_cat.status == 200
            req_cat = r_cat.request.post_data_json
            assert req_cat["voice"] == "animal:cat"
            assert req_cat["backend"] == "native"
            assert not req_cat.get("genes")
            res_cat = r_cat.json()

            # 2. body-animal:cat Sing (turn=1 -> seed=1): forwards voice="body-animal:cat", preserves anatomy formants
            page.locator("#voice-select").select_option(value="body-animal:cat")
            with page.expect_response(lambda r: r.url.endswith("/api/sing") and r.request.method == "POST") as resp_bcat:
                page.get_by_role("button", name="Sing").click()
            r_bcat = resp_bcat.value
            assert r_bcat.status == 200
            req_bcat = r_bcat.request.post_data_json
            assert req_bcat["voice"] == "body-animal:cat"
            assert req_bcat["backend"] == "anatomy"
            assert not req_bcat.get("genes")
            res_bcat = r_bcat.json()

            # 3. animal:whale Perform (turn=2 -> seed=2): preserves rate=0.86 (longer sample count than zoe-native)
            page.locator("#chk-spatial").uncheck()
            page.locator("#score-input").fill("Hello whale preset")
            page.locator("#voice-select").select_option(value="animal:whale")
            with page.expect_response(lambda r: r.url.endswith("/api/perform") and r.request.method == "POST") as resp_whale:
                page.get_by_role("button", name="Perform").click()
            r_whale = resp_whale.value
            assert r_whale.status == 200
            req_whale = r_whale.request.post_data_json
            assert req_whale["voice"] == "animal:whale"
            assert not req_whale.get("genes")
            res_whale = r_whale.json()

            # 4. User-adjusted slider on animal:cat sends ONLY the modified gene (preserving purr/tract)
            page.locator("#voice-select").select_option(value="animal:cat")
            page.evaluate("""() => {
                const el = document.getElementById('gene-pitch_hz');
                el.value = '249.9';
                el.dispatchEvent(new Event('input', { bubbles: true }));
            }""")
            with page.expect_response(lambda r: r.url.endswith("/api/sing") and r.request.method == "POST") as resp_cat_mod:
                page.get_by_role("button", name="Sing").click()
            req_cat_mod = resp_cat_mod.value.request.post_data_json
            assert req_cat_mod["voice"] == "animal:cat"
            assert set((req_cat_mod.get("genes") or {}).keys()) == {"pitch_hz"}
            assert abs(req_cat_mod["genes"]["pitch_hz"] - 249.9) < 0.2

            # 5. zoe-body slider control still works and shifts formants
            page.locator("#voice-select").select_option(value="zoe-body")
            page.evaluate("""() => {
                const el = document.getElementById('gene-tract_length_cm');
                el.value = '12.8';
                el.dispatchEvent(new Event('input', { bubbles: true }));
            }""")
            with page.expect_response(lambda r: r.url.endswith("/api/sing") and r.request.method == "POST") as resp_body_mod:
                page.get_by_role("button", name="Sing").click()
            r_body_mod = resp_body_mod.value
            req_body_mod = r_body_mod.request.post_data_json
            assert req_body_mod["voice"] == "zoe-body"
            assert req_body_mod["backend"] == "anatomy"
            assert abs(req_body_mod["genes"]["tract_length_cm"] - 12.8) < 0.1
            res_body_mod = r_body_mod.json()

            assert console_errors == []
            assert page_errors == []
        finally:
            browser.close()

    # Verify bit-exact parity with direct API calls (matching turn seeds 0, 1, 2) and clear divergence from defaults
    _, _, b_cat_dir = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "vowels", "voice": "animal:cat", "backend": "native", "spatial_3d": True, "harmony": False, "seed": 0},
    )
    _, _, b_nat_dir = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "vowels", "voice": "zoe-native", "backend": "native", "spatial_3d": True, "harmony": False, "seed": 0},
    )
    assert res_cat["audio_b64"] == json.loads(b_cat_dir)["audio_b64"]
    assert res_cat["audio_b64"] != json.loads(b_nat_dir)["audio_b64"]

    _, _, b_bcat_dir = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "vowels", "voice": "body-animal:cat", "backend": "anatomy", "spatial_3d": True, "harmony": False, "seed": 1},
    )
    _, _, b_body_dir = _http_req(
        f"{base}/api/sing",
        "POST",
        {"song": "vowels", "voice": "zoe-body", "backend": "anatomy", "spatial_3d": True, "harmony": False, "seed": 1},
    )
    d_bcat_dir = json.loads(b_bcat_dir)
    d_body_dir = json.loads(b_body_dir)
    assert res_bcat["audio_b64"] == d_bcat_dir["audio_b64"]
    assert res_bcat["body_xray"]["formants_hz"] == d_bcat_dir["body_xray"]["formants_hz"]
    assert res_bcat["body_xray"]["formants_hz"][0] > d_body_dir["body_xray"]["formants_hz"][0]
    assert res_body_mod["body_xray"]["formants_hz"][0] > d_body_dir["body_xray"]["formants_hz"][0]

    _, _, b_whale_dir = _http_req(
        f"{base}/api/perform",
        "POST",
        {"voice": "animal:whale", "text": "Hello whale preset", "spatial_3d": False, "seed": 2},
    )
    _, _, b_nat_perf_dir = _http_req(
        f"{base}/api/perform",
        "POST",
        {"voice": "zoe-native", "text": "Hello whale preset", "spatial_3d": False, "seed": 2},
    )
    d_whale_dir = json.loads(b_whale_dir)
    assert res_whale["audio_b64"] == d_whale_dir["audio_b64"]
    whale_samples = sf.read(io.BytesIO(base64.b64decode(res_whale["audio_b64"])), dtype="float32")[0].shape[0]
    native_samples = sf.read(io.BytesIO(base64.b64decode(json.loads(b_nat_perf_dir)["audio_b64"])), dtype="float32")[0].shape[0]
    assert whale_samples > native_samples + 2000
