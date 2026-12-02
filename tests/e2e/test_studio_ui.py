"""Opaque-box E2E tests for Live Interactive Studio HTTP/REST/SSE & Playwright UI (M4)."""
from __future__ import annotations

import base64
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

try:
    from .helpers import (
        StudioHttpClient,
        assert_valid_midi,
        assert_valid_wav,
    )
except ImportError:
    _E2E_DIR = str(Path(__file__).resolve().parent)
    if _E2E_DIR not in sys.path:
        sys.path.insert(0, _E2E_DIR)
    from helpers import (  # type: ignore[no-redef]
        StudioHttpClient,
        assert_valid_midi,
        assert_valid_wav,
    )


EXPECTED_HONEST_IDENTITY = {
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "impersonates_person": False,
}

# Allow localhost/127.0.0.1 and SVG XML namespaces, forbid external CDNs/resources.
_EXTERNAL_URL_RE = re.compile(r"https?://(?!(?:127\.0\.0\.1|localhost|\[::1\]|www\.w3\.org/2000/svg))[^\s\"'<>)]+")


def _raw_http(url: str, method: str = "GET", body: bytes | None = None, content_type: str = "application/json") -> tuple[int, str, bytes]:
    headers = {"Content-Type": content_type} if body is not None else {}
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", "") if exc.headers else "", exc.read()


def _extract_audio_bytes(client: StudioHttpClient, resp_json: dict) -> bytes:
    for key in ("audio_url", "wav_url", "url"):
        val = resp_json.get(key)
        if isinstance(val, str) and val.endswith(".wav"):
            return client.get_bytes(val)
    for key in ("audio_b64", "wav_b64", "audio_base64"):
        val = resp_json.get(key)
        if isinstance(val, str) and val:
            return base64.b64decode(val)
    raise AssertionError(f"No audio URL or base64 audio found in response keys: {list(resp_json)}")


def _extract_midi_bytes(client: StudioHttpClient, resp_json: dict) -> bytes:
    for key in ("midi_url", "url"):
        val = resp_json.get(key)
        if isinstance(val, str) and val.endswith(".mid"):
            return client.get_bytes(val)
    for key in ("midi_b64", "midi_base64"):
        val = resp_json.get(key)
        if isinstance(val, str) and val:
            return base64.b64decode(val)
    raise AssertionError(f"No MIDI URL or base64 MIDI found in response keys: {list(resp_json)}")


def _launch_chrome(pw):
    return pw.chromium.launch(
        executable_path="/usr/bin/google-chrome",
        headless=True,
        args=["--no-sandbox"],
    )


def _canvas_pixel_stats(page) -> list[dict]:
    return page.evaluate(
        """() => {
            const canvases = Array.from(document.querySelectorAll('canvas'));
            return canvases.map((c, idx) => {
                const w = c.width || 0;
                const h = c.height || 0;
                let nonZero = 0;
                let distinctSamples = 0;
                let sig = '';
                if (w > 0 && h > 0) {
                    const ctx = c.getContext('2d');
                    if (ctx) {
                        const data = ctx.getImageData(0, 0, w, h).data;
                        const seen = new Set();
                        const step = Math.max(4, Math.floor(data.length / 4000) * 4);
                        let hash = 2166136261;
                        for (let i = 0; i < data.length; i += step) {
                            const r = data[i], g = data[i + 1], b = data[i + 2], a = data[i + 3];
                            if (r !== 0 || g !== 0 || b !== 0 || a !== 0) nonZero++;
                            seen.add(`${r},${g},${b},${a}`);
                            hash = (((hash ^ r) * 16777619) >>> 0);
                            hash = (((hash ^ g) * 16777619) >>> 0);
                            hash = (((hash ^ b) * 16777619) >>> 0);
                            hash = (((hash ^ a) * 16777619) >>> 0);
                        }
                        distinctSamples = seen.size;
                        sig = `${w}x${h}:${hash}`;
                    }
                }
                return { id: c.id || `canvas_${idx}`, width: w, height: h, nonZero, distinctSamples, sig };
            });
        }"""
    )


# ---------------------------------------------------------------------------
# Tier 1: Studio Static Assets, REST/SSE Endpoints & Playwright UI
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_static_assets_and_zero_cdn_guarantee(studio_server: str) -> None:
    """GET /, /static/app.js, and /static/style.css succeed with zero external CDN URLs."""
    client = StudioHttpClient(studio_server)
    for path in ("/", "/static/app.js", "/static/style.css"):
        raw = client.get_bytes(path)
        assert len(raw) > 50, f"Empty asset at {path}"
        text = raw.decode("utf-8", errors="replace")
        external = _EXTERNAL_URL_RE.findall(text)
        assert external == [], f"External CDN/URL found in {path}: {external}"


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_status_and_honest_identity(studio_server: str) -> None:
    """GET /api/status returns voices, animals, synths, songs, mood, policy, consent, midi_ports, honest_identity."""
    client = StudioHttpClient(studio_server)
    st = client.get_json("/api/status")
    assert st.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    assert st.get("policy") in ("speak", "boundary", "terse", "silent")
    assert "state" in st or "mood" in st
    voices = st.get("voices", [])
    voice_names = {v["name"] if isinstance(v, dict) else v for v in voices}
    assert "zoe-body" in voice_names
    assert "zoe-native" in voice_names
    assert "animals" in st
    assert "synths" in st
    assert "songs" in st
    assert "consent" in st or "consent_status" in st
    assert "midi_ports" in st


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_mood_update_appraise_and_reset(studio_server: str) -> None:
    """POST /api/mood updates CC 20-24, appraises user text, and resets back to baseline."""
    client = StudioHttpClient(studio_server)

    upd = client.post_json("/api/mood", {"excitement": 112, "warmth": 94})
    assert upd.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    state = upd.get("state") or upd.get("mood")
    assert round(state["excitement"]) == 112
    assert round(state["warmth"]) == 94

    appraised = client.post_json("/api/mood", {"appraise": "Wow, amazing Atari MIDI music!"})
    assert appraised.get("policy") == "speak"
    assert appraised.get("honest_identity") == EXPECTED_HONEST_IDENTITY

    reset = client.post_json("/api/mood", {"reset": True})
    assert reset.get("policy") == "speak"
    assert reset.get("strikes", 0) == 0


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_perform_zoe_body_and_zoe_native(studio_server: str) -> None:
    """POST /api/perform synthesizes zoe-body (with X-ray & cymatics) and zoe-native valid WAVs."""
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})

    body_res = client.post_json(
        "/api/perform",
        {"voice": "zoe-body", "text": "[excitement=95] Hello physical vocal tract."},
    )
    assert body_res.get("policy") == "speak"
    assert body_res.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    assert isinstance(body_res.get("body_xray"), dict)
    assert isinstance(body_res.get("cymatics"), dict)
    body_wav = _extract_audio_bytes(client, body_res)
    assert_valid_wav(body_wav, min_duration_s=0.1)

    native_res = client.post_json(
        "/api/perform",
        {"voice": "zoe-native", "text": "Hello native engine."},
    )
    assert native_res.get("policy") == "speak"
    assert native_res.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    native_wav = _extract_audio_bytes(client, native_res)
    assert_valid_wav(native_wav, min_duration_s=0.1)


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_vocal_pad_and_sing(studio_server: str) -> None:
    """POST /api/vocal and POST /api/sing produce valid WAV/MIDI/visual responses."""
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})

    vocal_res = client.post_json("/api/vocal", {"vocal": "chuckle", "velocity": 96})
    assert vocal_res.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    assert "policy" in vocal_res
    vocal_wav = _extract_audio_bytes(client, vocal_res)
    assert_valid_wav(vocal_wav, min_duration_s=0.05)

    sing_res = client.post_json("/api/sing", {"song": "zoe", "spatial_3d": True})
    assert sing_res.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    sing_wav = _extract_audio_bytes(client, sing_res)
    assert_valid_wav(sing_wav, min_duration_s=0.2)


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_midi_export_download_and_import_roundtrip(studio_server: str, tmp_path: Path) -> None:
    """POST /api/export-midi -> GET /api/midi/<id>.mid -> POST /api/import-midi round-trip."""
    client = StudioHttpClient(studio_server)
    exp = client.post_json(
        "/api/export-midi",
        {"score": "[excitement=105] Hello MIDI studio! [sigh 80]", "fmt": 0, "tpb": 192},
    )
    mid_bytes = _extract_midi_bytes(client, exp)
    dl_mid = tmp_path / "studio_dl.mid"
    dl_mid.write_bytes(mid_bytes)
    assert_valid_midi(dl_mid, expected_fmt=0, expected_tpb=192)

    imp = client.post_json(
        "/api/import-midi",
        {"midi_b64": base64.b64encode(mid_bytes).decode("ascii")},
    )
    serialized = json.dumps(imp)
    assert "Hello MIDI studio!" in serialized
    assert "sigh" in serialized


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_sse_events_stream(studio_server: str) -> None:
    """GET /api/events emits a live SSE event with state/policy payload."""
    client = StudioHttpClient(studio_server)
    ev = client.read_sse_first_event("/api/events", timeout=5.0)
    assert ev is not None
    text = json.dumps(ev) if isinstance(ev, dict) else str(ev)
    assert "data:" in text or isinstance(ev, dict)
    assert any(tok in text for tok in ("policy", "state", "excitement", "honest_identity"))


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_all_six_vocal_pads_supported(studio_server: str) -> None:
    """POST /api/vocal renders valid WAV audio for all 6 channel-10 vocal drum pads."""
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})
    for vocal in ("breath", "gasp", "sigh", "hmm", "chuckle", "laugh"):
        res = client.post_json("/api/vocal", {"vocal": vocal, "velocity": 90})
        assert res.get("honest_identity") == EXPECTED_HONEST_IDENTITY
        wav_bytes = _extract_audio_bytes(client, res)
        assert_valid_wav(wav_bytes, min_duration_s=0.05)


@pytest.mark.tier1
@pytest.mark.m4
def test_studio_api_perform_chip_and_dectalk_voices(studio_server: str) -> None:
    """POST /api/perform supports creative built-in voices (zoe-chip, zoe-dectalk) with valid WAVs."""
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})
    for voice in ("zoe-chip", "zoe-dectalk"):
        res = client.post_json("/api/perform", {"voice": voice, "text": "Retro synth check."})
        assert res.get("honest_identity") == EXPECTED_HONEST_IDENTITY
        assert_valid_wav(_extract_audio_bytes(client, res), min_duration_s=0.1)


@pytest.mark.tier1
@pytest.mark.m4
@pytest.mark.playwright
def test_playwright_studio_ui_full_interactive_workflow(studio_server: str) -> None:
    """Headless Chrome interacts with CC sliders, vocal pads, voice switcher, ZoeScore, and canvases with 0 errors."""
    from playwright.sync_api import sync_playwright

    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})

    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as pw:
        browser = _launch_chrome(pw)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            page.goto(studio_server, wait_until="domcontentloaded")
            # Wait for initial status hydration (policy & honest identity notice)
            page.get_by_text(re.compile(r"speak", re.I)).first.wait_for(timeout=8000)
            page.get_by_text(re.compile(r"not sentient|no sentience|not.*askell|honest", re.I)).first.wait_for(timeout=8000)

            # Interact with CC 20-24 range slider(s)
            sliders = page.locator('input[type="range"]')
            assert sliders.count() >= 5, f"Expected >=5 CC/gene sliders, found {sliders.count()}"
            first_slider = sliders.first
            first_slider.evaluate(
                """el => {
                    el.value = '110';
                    el.dispatchEvent(new Event('input', { bubbles: true }));
                    el.dispatchEvent(new Event('change', { bubbles: true }));
                }"""
            )

            # Switch voice to zoe-body if selector exists
            selects = page.locator("select")
            for i in range(selects.count()):
                sel = selects.nth(i)
                opts = sel.locator("option").all_text_contents()
                if any("zoe-body" in o for o in opts):
                    sel.select_option(value="zoe-body")
                    break

            # Enter ZoeScore text into textarea and click Perform/Speak
            textareas = page.locator("textarea")
            assert textareas.count() > 0, "Expected ZoeScore <textarea> control in Studio UI"
            textareas.first.fill("[excitement=105] Hello from Playwright Studio!")

            before_sigs = {st["id"]: st["sig"] for st in _canvas_pixel_stats(page)}

            perform_btn = page.get_by_role("button", name=re.compile(r"perform|speak|render", re.I)).first
            perform_btn.click()

            # Wait for >=2 non-blank canvases across full canvas area and pixel change vs before perform
            page.wait_for_function(
                """(beforeSigs) => {
                    const canvases = Array.from(document.querySelectorAll('canvas'));
                    if (canvases.length < 2) return false;
                    let nonBlank = 0;
                    let changed = 0;
                    canvases.forEach((c, idx) => {
                        const w = c.width || 0, h = c.height || 0;
                        if (!w || !h) return;
                        const ctx = c.getContext('2d');
                        if (!ctx) return;
                        const d = ctx.getImageData(0, 0, w, h).data;
                        const step = Math.max(4, Math.floor(d.length / 4000) * 4);
                        const s = new Set();
                        let hash = 2166136261;
                        for (let i = 0; i < d.length; i += step) {
                            const r = d[i], g = d[i + 1], b = d[i + 2], a = d[i + 3];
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
                }""",
                arg=before_sigs,
                timeout=15000,
            )

            # Click a channel-10 vocal drum pad (e.g., Laugh or Chuckle)
            vocal_btn = page.get_by_role("button", name=re.compile(r"laugh|chuckle|sigh|gasp|breath|hmm", re.I)).first
            vocal_btn.click()

            # Verify >=2 canvases remain non-blank (X-ray & Cymatics)
            stats = _canvas_pixel_stats(page)
            assert len(stats) >= 2, f"Expected >=2 canvases (X-ray & Cymatics), got {stats}"
            non_blank = [st for st in stats if st["width"] > 0 and st["height"] > 0 and st["distinctSamples"] > 1]
            assert len(non_blank) >= 2, f"Expected >=2 non-blank canvases, got {stats}"

            assert console_errors == [], f"Console errors: {console_errors}"
            assert page_errors == [], f"Uncaught page errors: {page_errors}"
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# Tier 2: Boundaries, Rudeness Escalation, 4xx Errors & Viewports
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.m4
def test_studio_api_cc_clamping_boundaries(studio_server: str) -> None:
    """POST /api/mood clamps out-of-range CC values (-15 -> 0, 250 -> 127)."""
    client = StudioHttpClient(studio_server)
    res = client.post_json("/api/mood", {"excitement": 250, "irritation": -15})
    st = res.get("state") or res.get("mood")
    assert round(st["excitement"]) == 127
    assert round(st["irritation"]) == 0
    client.post_json("/api/mood", {"reset": True})


@pytest.mark.tier2
@pytest.mark.m4
def test_studio_api_rudeness_escalation_and_recovery(studio_server: str) -> None:
    """Rudeness escalates speak -> boundary -> terse -> silent with explicit reasons, and recovers on apology."""
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})

    r1 = client.post_json("/api/mood", {"appraise": "You are an idiot."})
    assert r1["policy"] == "boundary"
    assert r1["reason"]

    r2 = client.post_json("/api/mood", {"appraise": "Shut up, you are useless."})
    assert r2["policy"] == "terse"
    assert r2["reason"]

    r3 = client.post_json("/api/mood", {"appraise": "Nobody asked, moron."})
    assert r3["policy"] == "silent"
    assert r3["reason"]

    perf_silent = client.post_json("/api/perform", {"voice": "zoe-native", "text": "Should be silenced.", "respond": True})
    assert perf_silent["policy"] == "silent"
    assert bool(perf_silent.get("reason"))

    rec = client.post_json("/api/mood", {"appraise": "I am really sorry, my bad."})
    assert rec["policy"] == "speak"
    client.post_json("/api/mood", {"reset": True})


@pytest.mark.tier2
@pytest.mark.m4
def test_studio_api_error_handling_4xx(studio_server: str) -> None:
    """Malformed JSON, unknown endpoints, and bad vocal pad names return clean 4xx while keeping server alive."""
    status1, _, _ = _raw_http(f"{studio_server}/api/perform", method="POST", body=b"{not json")
    assert 400 <= status1 < 500

    status2, _, _ = _raw_http(f"{studio_server}/api/nonexistent-endpoint", method="GET")
    assert status2 == 404

    status3, _, body3 = _raw_http(
        f"{studio_server}/api/vocal",
        method="POST",
        body=json.dumps({"vocal": "airhorn", "velocity": 90}).encode("utf-8"),
    )
    assert 400 <= status3 < 500
    assert b"error" in body3.lower() or b"vocal" in body3.lower()

    # Server stays healthy
    st = StudioHttpClient(studio_server).get_json("/api/status")
    assert st.get("honest_identity") == EXPECTED_HONEST_IDENTITY


@pytest.mark.tier2
@pytest.mark.m4
@pytest.mark.playwright
def test_playwright_policy_banner_on_rudeness_escalation(studio_server: str) -> None:
    """Playwright UI updates policy banner visibly when rudeness escalates to boundary/silent."""
    from playwright.sync_api import sync_playwright

    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})

    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as pw:
        browser = _launch_chrome(pw)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            # Drive mood to boundary via API, then load UI (or use UI appraisal box)
            client.post_json("/api/mood", {"appraise": "You are an idiot."})
            page.goto(studio_server, wait_until="domcontentloaded")
            page.get_by_text(re.compile(r"boundary", re.I)).first.wait_for(timeout=8000)

            client.post_json("/api/mood", {"appraise": "Shut up, moron."})
            client.post_json("/api/mood", {"appraise": "Nobody asked, idiot."})
            page.reload(wait_until="domcontentloaded")
            page.get_by_text(re.compile(r"silent", re.I)).first.wait_for(timeout=8000)

            assert console_errors == []
            assert page_errors == []
        finally:
            client.post_json("/api/mood", {"reset": True})
            browser.close()


@pytest.mark.tier2
@pytest.mark.m4
@pytest.mark.playwright
def test_playwright_responsive_viewports_desktop_and_compact(studio_server: str) -> None:
    """Studio UI renders cleanly at 1440x900 desktop and 800x600 compact viewports with 0 console errors."""
    from playwright.sync_api import sync_playwright

    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as pw:
        browser = _launch_chrome(pw)
        try:
            page = browser.new_page()
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            for width, height in ((1440, 900), (800, 600)):
                page.set_viewport_size({"width": width, "height": height})
                page.goto(studio_server, wait_until="domcontentloaded")
                page.get_by_role("button").first.wait_for(timeout=8000)
                metrics = page.evaluate(
                    "() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth, btns: document.querySelectorAll('button').length })"
                )
                assert metrics["btns"] >= 4
                assert metrics["sw"] <= metrics["iw"] + 20, f"Severe horizontal overflow at {width}x{height}: {metrics}"

            assert console_errors == []
            assert page_errors == []
        finally:
            browser.close()


@pytest.mark.tier2
@pytest.mark.m4
def test_studio_api_perform_empty_text_and_unknown_voice_4xx(studio_server: str) -> None:
    """POST /api/perform with unknown voice returns 4xx; empty text returns 4xx JSON or 200 with duration_s == 0.0."""
    status1, _, _ = _raw_http(
        f"{studio_server}/api/perform",
        method="POST",
        body=json.dumps({"voice": "no_such_voice_xyz", "text": "Hello"}).encode("utf-8"),
    )
    assert 400 <= status1 < 500

    status2, ct2, body2 = _raw_http(
        f"{studio_server}/api/perform",
        method="POST",
        body=json.dumps({"voice": "zoe-native", "text": ""}).encode("utf-8"),
    )
    assert status2 < 500, f"Unexpected 5xx on empty text: HTTP {status2} {body2!r}"
    assert "json" in ct2.lower() or body2.lstrip().startswith(b"{")
    payload2 = json.loads(body2.decode("utf-8"))
    assert isinstance(payload2, dict)
    if 400 <= status2 < 500:
        assert any(k in payload2 for k in ("error", "detail", "message", "reason"))
    else:
        assert status2 == 200, f"Unexpected HTTP status {status2}: {payload2}"
        assert payload2.get("duration_s") == 0.0, f"Expected duration_s == 0.0 for empty text: {payload2}"


@pytest.mark.tier2
@pytest.mark.m4
def test_studio_api_import_invalid_midi_bytes_returns_4xx(studio_server: str) -> None:
    """POST /api/import-midi with corrupt non-SMF bytes returns clean 4xx error."""
    bad_b64 = base64.b64encode(b"NOT_A_MIDI_FILE_HEADER").decode("ascii")
    status, _, _ = _raw_http(
        f"{studio_server}/api/import-midi",
        method="POST",
        body=json.dumps({"midi_b64": bad_b64}).encode("utf-8"),
    )
    assert 400 <= status < 500


@pytest.mark.tier2
@pytest.mark.m4
def test_studio_api_perform_unicode_and_special_characters(studio_server: str) -> None:
    """POST /api/perform handles quotes, unicode, and ZoeScore tags cleanly."""
    client = StudioHttpClient(studio_server)
    client.post_json("/api/mood", {"reset": True})
    res = client.post_json(
        "/api/perform",
        {"voice": "zoe-native", "text": '[excitement=105] "Café — naïve" test! [sigh 75]'},
    )
    assert res.get("honest_identity") == EXPECTED_HONEST_IDENTITY
    assert_valid_wav(_extract_audio_bytes(client, res), min_duration_s=0.1)
