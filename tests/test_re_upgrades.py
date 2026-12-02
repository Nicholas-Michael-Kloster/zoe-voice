"""Tests for reverse-engineered voice physics, 1982 SAM chip voice, Atari ST ACIA/Groove,
and Studio live vocal-tract sculpting upgrades."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from zoe_voice import anatomy, atari_midi, backends, consent, paths, studio, voices


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Physical Anatomy v2 (Trachea, Piriform Fossae, Dang-Honda Nose, Flutter,
#    Pink-Trombone Automatic Reynolds Constriction Turbulence)
# ---------------------------------------------------------------------------


def test_anatomy_v2_genes_present_and_complete():
    g = anatomy.complete(None)
    for key in ("trachea_length_cm", "piriform_vol_cm3", "flutter"):
        assert key in anatomy.BODY_GENES
        assert key in g
        lo, hi, default, _ = anatomy.BODY_GENES[key]
        assert lo <= g[key] <= hi
        assert g[key] == pytest.approx(default)


def test_piriform_fossa_creates_upper_spectral_attenuation():
    d44 = anatomy.tract_shape(*anatomy.VOWEL_POSTURES["AA"])
    ir_no_piri = anatomy.tract_impulse_response_v2(d44, velum=0.0, tract_cm=15.6, piriform_vol=0.0)
    ir_piri = anatomy.tract_impulse_response_v2(d44, velum=0.0, tract_cm=15.6, piriform_vol=1.4)
    assert len(ir_no_piri) == len(ir_piri) == 1024
    assert np.all(np.isfinite(ir_piri)) and np.all(np.isfinite(ir_no_piri))

    freqs = np.fft.rfftfreq(len(ir_piri), 1.0 / anatomy.SR)
    mag0 = 20.0 * np.log10(np.abs(np.fft.rfft(ir_no_piri)) + 1e-9)
    mag1 = 20.0 * np.log10(np.abs(np.fft.rfft(ir_piri)) + 1e-9)
    diff = mag1 - mag0
    band = (freqs >= 3000.0) & (freqs <= 6500.0)
    # Physical piriform side-branch creates a real antiformant notch in 3-6.5 kHz
    assert float(np.min(diff[band])) < -4.0


def test_subglottal_trachea_and_flutter_stability():
    for trach_cm, flutter in ((12.0, 0.0), (19.5, 0.28), (27.5, 0.75)):
        g = anatomy.complete({"trachea_length_cm": trach_cm, "flutter": flutter})
        audio, tel = anatomy.synthesize("Mama made warm honey in the morning.", g=g, seed=42, return_telemetry=True)
        assert audio.dtype == np.float32
        assert len(audio) > anatomy.SR // 2
        assert np.all(np.isfinite(audio))
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        assert 0.005 < rms < 0.9
        assert float(np.max(np.abs(audio))) <= 1.0
        assert tel.end_lung_l > 0.0


def test_pink_trombone_auto_turbulence_on_pinch():
    audio_open, meta_open = anatomy.synthesize_posture(
        tongue_pos=22.0, tongue_diam=1.45, tip_pos=36.0, tip_diam=2.50, f0_hz=224.0, dur_s=0.35
    )
    audio_pinch, meta_pinch = anatomy.synthesize_posture(
        tongue_pos=22.0, tongue_diam=1.45, tip_pos=36.0, tip_diam=0.22, f0_hz=224.0, dur_s=0.35
    )
    assert np.all(np.isfinite(audio_open)) and np.all(np.isfinite(audio_pinch))
    assert len(meta_open["diam_oral"]) == anatomy.N_TRACT
    assert len(meta_pinch["formants_hz"]) >= 2

    def hf_ratio(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(len(x), 1.0 / anatomy.SR)
        return float(spec[freqs >= 2400.0].sum() / (spec.sum() + 1e-12))

    # Pinching the tract below 0.44 cm must trigger Reynolds frication energy > 2.4 kHz
    assert hf_ratio(audio_pinch) > hf_ratio(audio_open) + 0.04


def test_synthesize_posture_rejects_nonfinite():
    with pytest.raises(ValueError):
        anatomy.synthesize_posture(tongue_pos=float("nan"))
    with pytest.raises(ValueError):
        anatomy.synthesize_posture(f0_hz=-10.0)
    with pytest.raises(ValueError):
        anatomy.synthesize_posture(dur_s=0.0)


# ---------------------------------------------------------------------------
# 2. Clean-room 1982 SAM 4-bit DAC Voice (zoe-sam)
# ---------------------------------------------------------------------------


def test_zoe_sam_voice_load_and_synth():
    spec = voices.load("zoe-sam")
    assert spec["backend"] == "sam"
    be = voices.make_backend(spec)
    assert isinstance(be, backends.SamBackend)

    x_warm = be.synth("Hello Nicholas, this is Zoe on an eight bit chip.", speed=1.0, pitch_st=0.0,
                      expr={"e": 0.8, "b": 0.0, "w": 0.8, "a": 0.3, "i": 0.0})
    x_cool = be.synth("Hello Nicholas, this is Zoe on an eight bit chip.", speed=1.0, pitch_st=-3.0,
                      expr={"e": 0.0, "b": 0.8, "w": 0.0, "a": 0.0, "i": 0.5})
    assert x_warm.dtype == np.float32
    assert len(x_warm) > anatomy.SR // 2
    assert np.all(np.isfinite(x_warm)) and np.all(np.isfinite(x_cool))
    assert float(np.sqrt(np.mean(x_warm.astype(np.float64) ** 2))) > 0.02
    assert not np.allclose(x_warm[: min(len(x_warm), len(x_cool))], x_cool[: min(len(x_warm), len(x_cool))])


# ---------------------------------------------------------------------------
# 3. Atari ST MC6850 ACIA Wire Timing, GROOVE.PRG Sequencer & Hatari Helper
# ---------------------------------------------------------------------------


def test_groove_track_all_five_directions():
    steps = [(60 + i, 90, True) for i in range(4)]
    assert atari_midi.GrooveTrack(steps, direction="forward").sequence_indices(6) == [0, 1, 2, 3, 0, 1]
    assert atari_midi.GrooveTrack(steps, direction="backward").sequence_indices(6) == [3, 2, 1, 0, 3, 2]
    assert atari_midi.GrooveTrack(steps, direction="shuttle").sequence_indices(8) == [0, 1, 2, 3, 2, 1, 0, 1]
    assert atari_midi.GrooveTrack(steps, direction="single", first_step=2).sequence_indices(4) == [2, 2, 2, 2]
    rnd = atari_midi.GrooveTrack(steps, direction="random").sequence_indices(16, seed=7)
    assert len(rnd) == 16 and all(0 <= idx <= 3 for idx in rnd)

    with pytest.raises(ValueError):
        atari_midi.GrooveTrack([], direction="forward")
    with pytest.raises(ValueError):
        atari_midi.GrooveTrack(steps, direction="sideways")


def test_atari_groove_midi_acia_and_psg_preview(tmp_path: Path):
    out_mid = tmp_path / "groove.mid"
    res = atari_midi.build_zoe_groove_midi(out_mid, bars=2, bpm=120.0, tpb=192)
    assert out_mid.is_file()
    assert res["format"] == 0
    assert res["tpb"] == 192
    assert res["event_count"] > 40

    info = atari_midi.inspect_midi(out_mid)
    assert info["format"] == 0
    assert info["tpb"] == 192
    assert info["note_count"] > 15

    acia = res["acia"]
    assert acia["acia_baud"] == 31250
    assert acia["byte_us"] == pytest.approx(320.0, abs=0.1)
    assert acia["wire_bytes"] >= acia["message_count"] * 2
    assert acia["peak_lag_ms"] >= 0.0
    assert 0.0 < acia["bandwidth_pct"] < 100.0

    wav, sr = atari_midi.preview_midi_psg(out_mid, sr=24000)
    assert sr == 24000
    assert len(wav) > sr
    assert np.all(np.isfinite(wav))
    assert float(np.max(np.abs(wav))) > 0.01


def test_acia_warns_on_simultaneous_cc_burst(tmp_path: Path):
    burst_mid = tmp_path / "burst.mid"
    mid = mido.MidiFile(type=0, ticks_per_beat=192)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    # 12 simultaneous 3-byte CC messages at tick 0 -> 36 bytes = 11.52 ms wire burst (>5ms warning!)
    for i in range(12):
        tr.append(mido.Message("control_change", channel=0, control=20, value=(i * 10) % 128, time=0))
    tr.append(mido.MetaMessage("end_of_track", time=192))
    mid.save(str(burst_mid))

    acia = atari_midi.simulate_acia_timing(burst_mid)
    assert acia["peak_lag_ms"] > 5.0
    assert any("ACIA" in w for w in acia["warnings"])


def test_hatari_launch_command_readonly():
    info = atari_midi.hatari_launch_command()
    assert isinstance(info["argv"], list) and "--tos" in info["argv"] and "--midi" in info["argv"]
    assert isinstance(info["command"], str) and "--midi on" in info["command"]


# ---------------------------------------------------------------------------
# 4. Studio HTTP Endpoints (/api/tract-live, /api/atari-groove, ACIA export)
# ---------------------------------------------------------------------------


def test_studio_tract_live_and_atari_groove_endpoints(tmp_path: Path):
    srv = studio.create_studio_server(host="127.0.0.1", port=0, state_dir=tmp_path)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Valid /api/tract-live
        code, data = _http_json(
            f"{base}/api/tract-live",
            "POST",
            {"tongue_pos": 28.0, "tongue_diam": 0.75, "tip_pos": 36.0, "tip_diam": 0.25, "velum": 0.08, "f0_hz": 240.0, "dur_s": 0.25},
        )
        assert code == 200
        assert data["audio_url"].startswith("/api/audio/")
        assert len(data["formants_hz"]) >= 2
        assert "diam_oral" in data["body_xray"]
        assert "honest_identity" in data
        assert data["honest_identity"]["sentience_claimed"] is False
        assert data["honest_identity"]["impersonates_person"] is False

        # Fetch rendered WAV artifact
        with urllib.request.urlopen(f"{base}{data['audio_url']}", timeout=10) as r:
            assert r.status == 200
            wav_bytes = r.read()
        assert wav_bytes[:4] == b"RIFF"

        # Adversarial invalid inputs rejected with 400
        for bad in (
            {"tongue_pos": "nope"},
            {"f0_hz": -5},
            {"velum": True},
            {"dur_s": 0},
        ):
            bad_code, _ = _http_json(f"{base}/api/tract-live", "POST", bad)
            assert bad_code == 400

        # Valid /api/atari-groove
        gcode, gdata = _http_json(f"{base}/api/atari-groove", "POST", {"bars": 1, "bpm": 120, "tpb": 192})
        assert gcode == 200
        assert gdata["audio_url"].startswith("/api/audio/")
        assert gdata["midi_url"].startswith("/api/midi/")
        assert gdata["acia"]["acia_baud"] == 31250
        assert "honest_identity" in gdata

        bad_gcode, _ = _http_json(f"{base}/api/atari-groove", "POST", {"bars": 99})
        assert bad_gcode == 400

        # /api/export-midi includes ACIA timing
        ecode, edata = _http_json(
            f"{base}/api/export-midi", "POST", {"score": "[excitement=90] Hello Atari ST", "fmt": 0, "tpb": 192}
        )
        assert ecode == 200
        assert "acia" in edata and edata["acia"]["acia_baud"] == 31250

        # /api/status advertises zoe-sam
        scode, sdata = _http_json(f"{base}/api/status", "GET")
        assert scode == 200
        assert any(v["name"] == "zoe-sam" for v in sdata["voices"])
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 5. CLI & Consent Guardrail Sanity
# ---------------------------------------------------------------------------


def test_cli_atari_groove_acia_and_sam(tmp_path: Path):
    mid = tmp_path / "cli_groove.mid"
    wav = tmp_path / "cli_groove.wav"
    sam_wav = tmp_path / "cli_sam.wav"

    r1 = subprocess.run(
        [sys.executable, "-m", "zoe_voice.cli", "atari-midi", "groove", "-o", str(mid), "--bars", "1", "--wav", str(wav), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert r1.returncode == 0, r1.stderr
    g_out = json.loads(r1.stdout)
    assert Path(g_out["out_path"]).is_file() and Path(g_out["wav_out"]).is_file()

    r2 = subprocess.run(
        [sys.executable, "-m", "zoe_voice.cli", "atari-midi", "acia", str(mid), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert r2.returncode == 0, r2.stderr
    a_out = json.loads(r2.stdout)
    assert a_out["acia_baud"] == 31250

    r3 = subprocess.run(
        [sys.executable, "-m", "zoe_voice.cli", "say", "Hi Zoe", "-v", "zoe-sam", "-o", str(sam_wav), "-q"],
        capture_output=True, text=True, check=False,
    )
    assert r3.returncode == 0, r3.stderr
    x, sr = sf.read(str(sam_wav))
    assert sr == 24000 and len(x) > 1000 and np.all(np.isfinite(x))


def test_amanda_askell_consent_guardrail_intact():
    assert any("Amanda_Askell_Audio" in str(p) for p in paths.PROTECTED_DIRS)
    amanda_dir = next((p for p in paths.PROTECTED_DIRS if "Amanda_Askell_Audio" in str(p)), None)
    if amanda_dir is not None and amanda_dir.is_dir():
        assert len(consent._protected_hashes()) > 0
