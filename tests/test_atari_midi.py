"""Unit and integration tests for Milestone M2 (zoe_voice.midi_io & zoe_voice.atari_midi)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

from zoe_voice import Zoe, atari_midi, midi_io
from zoe_voice.engine import Renderer
from zoe_voice.mood import DEFAULT_BASELINE
from zoe_voice.score import CC, VOCAL_NOTES, Rest, Say, Sing, Vocal, to_markup
from zoe_voice.voices import load

REPO_ROOT = Path(__file__).resolve().parent.parent
def _resolve_atari_midi_dir() -> Path:
    env_dir = os.environ.get("ZOE_ATARI_MIDI_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    for candidate in (
        Path.home() / "Zoe Sing" / "Atari-ST-MIDI",
        Path.home() / "Desktop" / "Zoe Sing" / "Atari-ST-MIDI",
    ):
        if candidate.exists():
            return candidate
    return Path.home() / "Zoe Sing" / "Atari-ST-MIDI"


ATARI_MIDI_DIR = _resolve_atari_midi_dir()
DEMOS_DIR = REPO_ROOT / "demos"


def _fixture(*parts: str) -> Path:
    return ATARI_MIDI_DIR.joinpath(*parts)


# ---------------------------------------------------------------------------
# F3.2: zoe_voice/midi_io.py
# ---------------------------------------------------------------------------


def test_export_backward_compatible_defaults_and_validation(tmp_path: Path) -> None:
    z = Zoe("zoe-native", seed=1, auto_vocals=False)
    perf = z.perform("[excitement=105 warmth=90] Hello Atari! [laugh 85]")
    out_mid = tmp_path / "default_export.mid"

    ret = midi_io.export(perf.timeline, out_mid)
    assert ret == str(out_mid)
    mid = mido.MidiFile(str(out_mid))
    assert mid.type == 1
    assert mid.ticks_per_beat == 480

    # Validation checks (including bool rejection)
    for bad_fmt in (2, -1, True, False, "0"):
        with pytest.raises(ValueError):
            midi_io.export([], tmp_path / "bad_fmt.mid", fmt=bad_fmt)  # type: ignore[arg-type]
    for bad_tpb in (0, -96, True, False, 192.5):
        with pytest.raises(ValueError):
            midi_io.export([], tmp_path / "bad_tpb.mid", tpb=bad_tpb)  # type: ignore[arg-type]
    for bad_tempo in (0, -500000, True, False, 500000.0):
        with pytest.raises(ValueError):
            midi_io.export([], tmp_path / "bad_tempo.mid", tempo_us=bad_tempo)  # type: ignore[arg-type]


@pytest.mark.parametrize("fmt", [0, 1])
@pytest.mark.parametrize("tpb", [96, 192, 480])
def test_export_import_smf_formats_and_ppqn_presets(tmp_path: Path, fmt: int, tpb: int) -> None:
    z = Zoe("zoe-native", seed=2, auto_vocals=False)
    markup = (
        "[excitement=110 boredom=15 warmth=95 amusement=70 irritation=0] "
        "First line. [rest 450 dramatic pause] [chuckle 85] Second line."
    )
    perf = z.perform(markup)
    out_mid = tmp_path / f"rt_{fmt}_{tpb}.mid"
    midi_io.export(perf.timeline, out_mid, fmt=fmt, tpb=tpb)

    mid = mido.MidiFile(str(out_mid))
    assert mid.type == fmt
    assert mid.ticks_per_beat == tpb
    if fmt == 0:
        assert len(mid.tracks) == 1

    events = midi_io.import_midi(out_mid)
    says = [e for e in events if isinstance(e, Say)]
    vocals = [e for e in events if isinstance(e, Vocal)]
    rests = [e for e in events if isinstance(e, Rest)]
    ccs = {e.name: e.value for e in events if isinstance(e, CC)}

    assert [s.text for s in says] == ["First line.", "Second line."]
    assert any(v.name == "chuckle" and v.intensity == 85 for v in vocals)
    assert len(rests) == 1
    assert rests[0].reason == "dramatic pause"
    assert abs(rests[0].ms - 450) <= 15
    assert ccs == {
        "excitement": 110,
        "boredom": 15,
        "warmth": 95,
        "amusement": 70,
        "irritation": 0,
    }


def test_export_ppqn_duration_parity_and_empty_timeline(tmp_path: Path) -> None:
    z = Zoe("zoe-native", seed=3, auto_vocals=False)
    perf = z.perform("Check timing. [rest 400] End check. [sigh 75]")
    lengths = []
    for tpb in (96, 192, 240, 480):
        out_mid = tmp_path / f"len_{tpb}.mid"
        midi_io.export(perf.timeline, out_mid, fmt=0, tpb=tpb)
        lengths.append(mido.MidiFile(str(out_mid)).length)
    assert max(lengths) - min(lengths) < 0.05

    empty_mid = tmp_path / "empty.mid"
    midi_io.export([], empty_mid, fmt=0, tpb=192)
    assert midi_io.import_midi(empty_mid) == []


def test_export_clamping_and_same_tick_zero_duration_notes(tmp_path: Path) -> None:
    tl = [
        {"t0": 0.0, "t1": 0.0, "kind": "cc", "name": "excitement", "value": 999},
        {"t0": 0.0, "t1": 0.0, "kind": "cc", "name": "irritation", "value": -42},
        {"t0": 0.1, "t1": 0.1, "kind": "say", "text": "Zero dur high", "pitch": 150.0},
        {"t0": 0.2, "t1": 0.5, "kind": "say", "text": "Low pitch", "pitch": -150.0},
        {"t0": 0.6, "t1": 0.8, "kind": "vocal", "name": "laugh", "intensity": 250},
        {"t0": 0.9, "t1": 1.1, "kind": "vocal", "name": "breath", "intensity": -5},
    ]
    out_mid = tmp_path / "clamped.mid"
    midi_io.export(tl, out_mid)
    mid = mido.MidiFile(str(out_mid))
    for msg in mid.tracks[0]:
        if msg.type == "control_change":
            assert 0 <= msg.value <= 127
        elif msg.type in ("note_on", "note_off"):
            assert 0 <= msg.note <= 127
            assert 0 <= msg.velocity <= 127

    events = midi_io.import_midi(out_mid)
    says = [e for e in events if isinstance(e, Say)]
    vocals = [e for e in events if isinstance(e, Vocal)]
    assert len(says) == 2
    assert says[0].pitch_st == pytest.approx(67.0)  # 127 - 60
    assert says[1].pitch_st == pytest.approx(-60.0)  # 0 - 60
    assert [v.intensity for v in vocals] == [127, 1]


def test_roundtrip_short_rest_reasonless_rest_and_trailing_rest(tmp_path: Path) -> None:
    events = [
        Say("One."),
        Rest(180, "short breath"),
        Say("Two."),
        Rest(400, ""),
        Say("Three."),
        Rest(500, "trailing silence"),
    ]
    _, tl = Renderer(load("zoe-native")).render(events, dict(DEFAULT_BASELINE), seed=4)
    out_mid = tmp_path / "rests.mid"
    midi_io.export(tl, out_mid, fmt=1, tpb=480)

    imported = midi_io.import_midi(out_mid)
    rests = [e for e in imported if isinstance(e, Rest)]
    assert len(rests) == 3
    assert rests[0].reason == "short breath" and abs(rests[0].ms - 180) <= 10
    assert rests[1].reason == "" and abs(rests[1].ms - 400) <= 10
    assert rests[2].reason == "trailing silence" and abs(rests[2].ms - 500) <= 10

    atari_mid = tmp_path / "rests_atari.mid"
    atari_midi.convert_to_atari_type0(out_mid, atari_mid, tpb=192)
    imported_atari = midi_io.import_midi(atari_mid)
    atari_rests = [e for e in imported_atari if isinstance(e, Rest)]
    assert len(atari_rests) == 3
    assert atari_rests[2].reason == "trailing silence" and abs(atari_rests[2].ms - 500) <= 15

    # Rest-only timeline preserves duration
    _, tl_only = Renderer(load("zoe-native")).render([Rest(350, "solo rest")], dict(DEFAULT_BASELINE), seed=0)
    solo_mid = tmp_path / "solo_rest.mid"
    midi_io.export(tl_only, solo_mid, fmt=0, tpb=192)
    solo_imported = midi_io.import_midi(solo_mid)
    solo_rests = [e for e in solo_imported if isinstance(e, Rest)]
    assert len(solo_rests) == 1
    assert solo_rests[0].reason == "solo rest"
    assert abs(solo_rests[0].ms - 350) <= 15


def test_roundtrip_preserves_ch1_pitch_offsets_and_sing_metadata(tmp_path: Path) -> None:
    events = [
        Sing("La", note=72, beats=1.5, bpm=120.0),
        Sing("Sol", note=67, beats=0.75, bpm=110.0),
        Say("Spoken"),
    ]
    _, tl = Renderer(load("zoe-native")).render(events, dict(DEFAULT_BASELINE), seed=5)
    for item in tl:
        if item.get("kind") == "say" and item.get("text") == "Spoken":
            item["pitch"] = -4.0

    out_mid = tmp_path / "sing_pitch.mid"
    midi_io.export(tl, out_mid, fmt=1, tpb=480)
    imported = midi_io.import_midi(out_mid)

    sings = [e for e in imported if isinstance(e, Sing)]
    says = [e for e in imported if isinstance(e, Say)]
    assert len(sings) == 2
    assert sings[0] == Sing("La", note=72, beats=1.5, bpm=120.0)
    assert sings[1] == Sing("Sol", note=67, beats=0.75, bpm=110.0)
    assert len(says) == 1 and says[0].text == "Spoken"
    assert getattr(says[0], "pitch_st", None) == pytest.approx(-4.0)


def test_zero_spurious_rests_on_demos_and_high_boredom_exports(tmp_path: Path) -> None:
    for demo_name in ("03_engine_score.mid", "11_body_moods.mid"):
        demo_path = DEMOS_DIR / demo_name
        if demo_path.exists():
            events = midi_io.import_midi(demo_path)
            assert not any(isinstance(e, Rest) for e in events), (
                f"Unexpected spurious Rest in {demo_name}: {events}"
            )
            assert any(isinstance(e, Say) for e in events)

    # Fresh high-boredom export + CC change right after Say + Atari Type 0 conversion
    z = Zoe("zoe-native", seed=7, auto_vocals=False)
    perf = z.perform(
        "[boredom=120 excitement=5] Everything takes forever today. "
        "[excitement=115 boredom=10] Wait, now it works! [sigh 75] Back again."
    )
    raw_mid = tmp_path / "high_boredom.mid"
    midi_io.export(perf.timeline, raw_mid, fmt=1, tpb=480)
    events = midi_io.import_midi(raw_mid)
    assert not any(isinstance(e, Rest) for e in events), f"Spurious Rest in fresh boredom export: {events}"

    atari_mid = tmp_path / "high_boredom_96.mid"
    atari_midi.convert_to_atari_type0(raw_mid, atari_mid, tpb=96, flatten_tempo=True, trim_cc=True)
    events_96 = midi_io.import_midi(atari_mid)
    assert not any(isinstance(e, Rest) for e in events_96), f"Spurious Rest after 96 PPQN convert: {events_96}"


def test_generic_non_zoe_midi_still_detects_gap_rest(tmp_path: Path) -> None:
    mid = mido.MidiFile(type=0, ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.MetaMessage("lyrics", text="Alpha", time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=240))
    # 0.50s silent gap > 0.35s gap_rest
    tr.append(mido.MetaMessage("lyrics", text="Beta", time=480))
    tr.append(mido.Message("note_on", channel=0, note=62, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=62, velocity=0, time=240))
    p = tmp_path / "generic.mid"
    mid.save(str(p))

    events = midi_io.import_midi(p, gap_rest=0.35)
    assert [type(e) for e in events] == [Say, Rest, Say]
    assert events[1].ms == 500


# ---------------------------------------------------------------------------
# F3.3: zoe_voice/atari_midi.py
# ---------------------------------------------------------------------------


def test_atari_presets_and_cubase_drum_map() -> None:
    assert atari_midi.ATARI_PPQN_PRESETS == (96, 192, 480)
    dmap = atari_midi.CUBASE_DRUM_MAP
    assert isinstance(dmap, dict)
    assert set(VOCAL_NOTES.values()).issubset(set(dmap.values()))
    assert set(range(35, 82)).issubset(set(dmap.values()))
    assert len(atari_midi.GM_DRUM_MAP) == 47

    for name, note in VOCAL_NOTES.items():
        assert dmap[name] == note
        info_by_note = atari_midi.drum_note_info(note)
        info_by_name = atari_midi.drum_note_info(name)
        assert info_by_note["note"] == note
        assert info_by_note["vocal"] == name
        assert info_by_name == info_by_note

    assert dmap["Acoustic Snare"] == 38
    assert atari_midi.drum_note_info("Open Triangle")["note"] == 81


def test_convert_to_atari_type0_remv_sus_and_ctl_trim_and_onetempo(tmp_path: Path) -> None:
    in_mid = tmp_path / "complex.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480)

    # Track 0: tempo changes (120 BPM -> 60 BPM)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=1000000, time=480))
    mid.tracks.append(t0)

    # Track 1: sustain + dense redundant CCs + CC==0 value + note
    t1 = mido.MidiTrack()
    t1.append(mido.Message("control_change", channel=0, control=24, value=0, time=0))  # irritation=0
    t1.append(mido.Message("control_change", channel=0, control=24, value=0, time=0))  # same-tick dup
    t1.append(mido.Message("control_change", channel=0, control=64, value=127, time=0))
    t1.append(mido.Message("note_on", channel=0, note=60, velocity=95, time=0))
    for _ in range(8):
        t1.append(mido.Message("control_change", channel=0, control=20, value=88, time=20))
    t1.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=80))  # at tick 240
    t1.append(mido.Message("control_change", channel=0, control=64, value=0, time=240))  # release at tick 480
    # Second note sustained to EOF without pedal release
    t1.append(mido.Message("control_change", channel=0, control=64, value=127, time=120))
    t1.append(mido.Message("note_on", channel=0, note=64, velocity=90, time=0))
    t1.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=120))
    t1.append(mido.Message("control_change", channel=0, control=20, value=88, time=120))
    mid.tracks.append(t1)
    mid.save(str(in_mid))

    out_mid = tmp_path / "converted.mid"
    summary = atari_midi.convert_to_atari_type0(
        in_mid, out_mid, tpb=192, flatten_tempo=True, trim_cc=True, remove_sustain=True
    )
    assert summary["format"] == 0
    assert summary["tpb"] == 192
    assert summary["removed_sustain_events"] == 3
    assert summary["trimmed_cc_events"] == 9  # 1 dup CC24 + 8 dup CC20

    info = atari_midi.inspect_midi(out_mid)
    assert info["format"] == 0
    assert info["tracks"] == 1
    assert info["tempo_count"] == 1
    assert info["sustain_count"] == 0
    assert info["note_count"] == 2  # CC==0 never dropped notes!
    assert abs(info["duration_s"] - mido.MidiFile(str(in_mid)).length) < 0.05

    # Verify note 60 note_off stretched to sustain release and note 64 closed at EOF
    out = mido.MidiFile(str(out_mid))
    t = 0
    spans: dict[int, list[int]] = {}
    for msg in out.tracks[0]:
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            spans[msg.note] = [t]
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            spans[msg.note].append(t)
    assert spans[60][1] - spans[60][0] >= 180  # 480 ticks @480tpb == 192 ticks @192tpb
    assert len(spans[64]) == 2 and spans[64][1] > spans[64][0]


def test_convert_invalid_tpb_and_warnings(tmp_path: Path) -> None:
    p = tmp_path / "src.mid"
    midi_io.export([], p, fmt=0, tpb=240)
    info = atari_midi.inspect_midi(p)
    assert any("240" in w for w in info["warnings"])
    assert any("No set_tempo" in w for w in info["warnings"]) or info["tempo_count"] == 1

    for bad_tpb in (0, -192, True, "192"):
        with pytest.raises(ValueError):
            atari_midi.convert_to_atari_type0(p, tmp_path / "out.mid", tpb=bad_tpb)  # type: ignore[arg-type]


def test_preview_midi_psg_edge_cases(tmp_path: Path) -> None:
    # 1. Empty 0-note MIDI -> finite zeros
    empty = tmp_path / "empty.mid"
    midi_io.export([], empty, fmt=0, tpb=192)
    audio_e, sr_e = atari_midi.preview_midi_psg(empty, sr=24000)
    assert sr_e == 24000
    assert audio_e.dtype == np.float32
    assert np.all(np.isfinite(audio_e))
    assert len(audio_e) > 0

    # 2. note_on(vel=0) + unclosed note at EOF + ch-10 percussion fallback
    perc = tmp_path / "perc_only.mid"
    m = mido.MidiFile(type=0, ticks_per_beat=96)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("note_on", channel=9, note=38, velocity=110, time=0))
    tr.append(mido.Message("note_on", channel=9, note=38, velocity=0, time=48))
    tr.append(mido.Message("note_on", channel=9, note=46, velocity=100, time=24))  # left open at EOF
    m.tracks.append(tr)
    m.save(str(perc))

    audio_p, sr_p = atari_midi.preview_midi_psg(perc, sr=24000)
    assert sr_p == 24000
    assert audio_p.dtype == np.float32
    assert np.all(np.isfinite(audio_p))
    assert 0.01 < float(np.max(np.abs(audio_p))) <= 1.0


def test_list_midi_ports_safe_with_and_without_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    ports = atari_midi.list_midi_ports()
    assert isinstance(ports, list)
    assert all(isinstance(p, str) for p in ports)

    def _boom() -> list[str]:
        raise RuntimeError("no ALSA sequencer")

    monkeypatch.setattr(mido, "get_input_names", _boom)
    monkeypatch.setattr(mido, "get_output_names", _boom)
    assert atari_midi.list_midi_ports() == []


# ---------------------------------------------------------------------------
# Read-Only Atari-ST-MIDI Corpus Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not ATARI_MIDI_DIR.exists(), reason="Atari-ST-MIDI reference directory absent")
def test_real_atari_st_midi_fixtures_read_only(tmp_path: Path) -> None:
    qexample = _fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "mid_util", "QEXAMPLE.MID")
    qresult = _fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "mid_util", "QRESULT.MID")
    freak_lp = _fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "slave", "SEQUENCE", "FREAK_LP.MID")
    cor = _fixture("03_source_code", "atari_st_sources", "ASM", "Various", "Dave Lowe", "Lowe_MidwinterII", "COR.MID")
    roll = _fixture("03_source_code", "atari_st_sources", "ASM", "Various", "Dave Lowe", "Lowe_MidwinterII", "210ROLL.MID")
    axeg = _fixture("03_source_code", "atari_st_sources", "ASM", "Various", "Dave Lowe", "Lowe_MidwinterII", "10AXEG.MID")
    ex_m2t = _fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "st_m2t11", "EXAMPLE.MID")
    test_gfa = _fixture("03_source_code", "atari_st_sources", "GFA Basic", "ftp.gfa.net", "pub", "gfa", "gfabasic", "windows", "listings", "multimedia", "test.mid")
    niklas = _fixture("03_source_code", "atari_st_sources", "ASM", "Black Scorpion Software (BSS)", "BM307", "DATA", "NIKLAS.MID")
    spatch = _fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "d110_mng", "SEQUENZ.110", "S__PATCH.MID")
    demosoun = _fixture("03_source_code", "atari_st_sources", "GFA Basic", "FRANK WINKELMANN", "MIDIPLAY.CBA", "DEMOSOUN.MID")
    midstmag = _fixture("03_source_code", "atari_st_sources", "C", "Unknown", "ST Mag", "MIDNIGHT.C", "MIDSTMAG.MID")

    # 1. QRESULT.MID: 17 tempos -> 1 tempo across 96/192/480 preserving ~11.152s duration
    q_info = atari_midi.inspect_midi(qresult)
    assert q_info["tempo_count"] == 17
    for tpb in (96, 192, 480):
        out = tmp_path / f"qres_{tpb}.mid"
        conv = atari_midi.convert_to_atari_type0(qresult, out, tpb=tpb, flatten_tempo=True, trim_cc=True)
        assert conv["format"] == 0 and conv["tpb"] == tpb
        assert abs(conv["out_duration_s"] - 11.1518) < 0.05
        out_info = atari_midi.inspect_midi(out)
        assert out_info["tempo_count"] == 1
        assert out_info["cc_count"] < q_info["cc_count"]

    # 2. Type 1 multi-track fixtures collapse cleanly to Type 0, 1 track
    for name, src, expected_len in (("EXAMPLE", ex_m2t, 8.0), ("test_gfa", test_gfa, 18.2604)):
        before = atari_midi.inspect_midi(src)
        assert before["format"] == 1 and before["tracks"] >= 4
        out = tmp_path / f"{name}_t0.mid"
        conv = atari_midi.convert_to_atari_type0(src, out, tpb=192)
        assert abs(conv["out_duration_s"] - expected_len) < 0.08
        after = atari_midi.inspect_midi(out)
        assert after["format"] == 0 and after["tracks"] == 1

    # 3. 96 PPQN fixtures, ch-10 percussion, dense CC warning, non-preset PPQN, 0-tempo
    assert atari_midi.inspect_midi(freak_lp)["tpb"] == 96
    assert 9 in atari_midi.inspect_midi(roll)["channels"]
    axeg_info = atari_midi.inspect_midi(axeg)
    assert any("CC" in w for w in axeg_info["warnings"])
    nik_info = atari_midi.inspect_midi(niklas)
    assert nik_info["tpb"] == 240 and any("PPQN" in w for w in nik_info["warnings"])
    sp_info = atari_midi.inspect_midi(spatch)
    assert sp_info["tempo_count"] == 0 and sp_info["note_count"] == 0

    # 4. PSG preview on QEXAMPLE, COR, 10AXEG, and 0-note S__PATCH
    for src, min_peak in ((qexample, 0.05), (cor, 0.05), (axeg, 0.02), (spatch, 0.0)):
        audio, sr = atari_midi.preview_midi_psg(src, sr=24000)
        assert sr == 24000 and audio.dtype == np.float32
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) <= 1.0
        if min_peak > 0.0:
            assert float(np.max(np.abs(audio))) > min_peak

    # 5. Non-SMF .MID files raise cleanly
    for bad in (demosoun, midstmag):
        with pytest.raises((ValueError, OSError, EOFError)):
            atari_midi.inspect_midi(bad)
        with pytest.raises((ValueError, OSError, EOFError)):
            midi_io.import_midi(bad)


# ---------------------------------------------------------------------------
# CLI Smoke Checks (midi-export & midi-render)
# ---------------------------------------------------------------------------


def test_cli_midi_export_and_midi_render_roundtrip(tmp_path: Path) -> None:
    mid_path = tmp_path / "cli_score.mid"
    wav_path = tmp_path / "cli_rendered.wav"
    env = {**os.environ, "ZOE_VOICE_HOME": str(tmp_path / "zoe_home")}

    res_exp = subprocess.run(
        [
            sys.executable,
            "-m",
            "zoe_voice.cli",
            "midi-export",
            "[warmth=95] Atari CLI test. [rest 350 pause] [chuckle 85] Ready.",
            "-v",
            "zoe-native",
            "-o",
            str(mid_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "mid ->" in res_exp.stdout
    assert mid_path.is_file()

    res_ren = subprocess.run(
        [
            sys.executable,
            "-m",
            "zoe_voice.cli",
            "midi-render",
            str(mid_path),
            "-v",
            "zoe-native",
            "-o",
            str(wav_path),
            "-q",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert wav_path.is_file()
    payload = json.loads(res_ren.stdout.strip().splitlines()[-1])
    assert payload["policy"] == "speak"
    data, sr = sf.read(str(wav_path), dtype="float32")
    assert sr == 24000 and len(data) > 2400 and np.all(np.isfinite(data))


# ---------------------------------------------------------------------------
# Regression Tests (Zero Rest Ordering, REMV_SUS Refcount/EOF, Sing FIFO, Tempo Guard)
# ---------------------------------------------------------------------------


def test_zero_and_subtick_rest_ordering_before_say_and_vocal(tmp_path: Path) -> None:
    # 1. Rest(0) before Say via Renderer + export + import_midi
    _, tl = Renderer(load("zoe-native")).render(
        [Say("First."), Rest(0, "zero"), Say("Second.")],
        dict(DEFAULT_BASELINE),
        seed=1,
    )
    mid_say = tmp_path / "zero_before_say.mid"
    midi_io.export(tl, mid_say, fmt=1, tpb=480)
    non_cc = [e for e in midi_io.import_midi(mid_say) if not isinstance(e, CC)]
    assert non_cc == [Say("First."), Rest(0, "zero"), Say("Second.")]

    # 2. Rest(0) before Vocal + multiple consecutive Rest(0) + trailing Rest(0)
    tl_mix = [
        {"t0": 0.0, "t1": 0.3, "kind": "say", "text": "Hi"},
        {"t0": 0.3, "t1": 0.3, "kind": "rest", "ms": 0, "reason": "r1"},
        {"t0": 0.3, "t1": 0.3, "kind": "rest", "ms": 0, "reason": "r2"},
        {"t0": 0.3, "t1": 0.6, "kind": "vocal", "name": "sigh", "intensity": 80},
        {"t0": 0.6, "t1": 0.6, "kind": "rest", "ms": 0, "reason": "end"},
    ]
    mid_vocal = tmp_path / "zero_before_vocal.mid"
    midi_io.export(tl_mix, mid_vocal, fmt=0, tpb=192)
    assert midi_io.import_midi(mid_vocal) == [
        Say("Hi"),
        Rest(0, "r1"),
        Rest(0, "r2"),
        Vocal("sigh", 80),
        Rest(0, "end"),
    ]

    # 3. Sub-tick Rest (1ms rounds to 0 ticks at 96 PPQN / 120 BPM) before Say
    tl_sub = [
        {"t0": 0.0, "t1": 0.25, "kind": "say", "text": "Alpha"},
        {"t0": 0.25, "t1": 0.251, "kind": "rest", "ms": 1, "reason": "subtick"},
        {"t0": 0.251, "t1": 0.65, "kind": "say", "text": "Beta"},
    ]
    mid_sub = tmp_path / "subtick.mid"
    midi_io.export(tl_sub, mid_sub, fmt=0, tpb=96)
    assert midi_io.import_midi(mid_sub) == [
        Say("Alpha"),
        Rest(0, "subtick"),
        Say("Beta"),
    ]


def test_remv_sus_overlapping_same_pitch_balance(tmp_path: Path) -> None:
    def _run_case(name: str, msgs: list[mido.Message | mido.MetaMessage]) -> list[tuple[int, mido.Message]]:
        in_p = tmp_path / f"{name}_in.mid"
        out_p = tmp_path / f"{name}_out.mid"
        m = mido.MidiFile(type=0, ticks_per_beat=192)
        m.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0), *msgs]))
        m.save(str(in_p))
        atari_midi.convert_to_atari_type0(in_p, out_p, tpb=192, remove_sustain=True)
        out_m = mido.MidiFile(str(out_p))
        t = 0
        notes: list[tuple[int, mido.Message]] = []
        for msg in out_m.tracks[0]:
            t += msg.time
            if msg.type in ("note_on", "note_off"):
                notes.append((t, msg))
        return notes

    # Case 1: two overlapping note_on(60) both released before CC64=0
    notes1 = _run_case(
        "both_held",
        [
            mido.Message("control_change", channel=0, control=64, value=127, time=0),
            mido.Message("note_on", channel=0, note=60, velocity=90, time=0),
            mido.Message("note_on", channel=0, note=60, velocity=80, time=50),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=50),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=50),
            mido.Message("control_change", channel=0, control=64, value=0, time=50),
        ],
    )
    ons1 = [t for t, msg in notes1 if msg.type == "note_on" and msg.velocity > 0]
    offs1 = [t for t, msg in notes1 if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)]
    assert ons1 == [0, 50]
    assert offs1 == [200, 200]

    # Case 2: CC64=0 occurs while second overlapping note_on(60) is still sounding
    notes2 = _run_case(
        "pedal_up_mid_overlap",
        [
            mido.Message("control_change", channel=0, control=64, value=127, time=0),
            mido.Message("note_on", channel=0, note=60, velocity=90, time=0),
            mido.Message("note_on", channel=0, note=60, velocity=80, time=50),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=50),
            mido.Message("control_change", channel=0, control=64, value=0, time=20),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=30),
        ],
    )
    ons2 = [t for t, msg in notes2 if msg.type == "note_on" and msg.velocity > 0]
    offs2 = [t for t, msg in notes2 if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)]
    assert ons2 == [0, 50]
    assert offs2 == [150, 150]

    # Case 3: overlapping re-trigger while held
    notes3 = _run_case(
        "overlap_retrigger",
        [
            mido.Message("control_change", channel=0, control=64, value=127, time=0),
            mido.Message("note_on", channel=0, note=60, velocity=90, time=0),
            mido.Message("note_on", channel=0, note=60, velocity=85, time=20),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=20),
            mido.Message("note_on", channel=0, note=60, velocity=95, time=20),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=20),
            mido.Message("note_off", channel=0, note=60, velocity=0, time=20),
            mido.Message("control_change", channel=0, control=64, value=0, time=20),
        ],
    )
    ons3 = [t for t, msg in notes3 if msg.type == "note_on" and msg.velocity > 0]
    offs3 = [t for t, msg in notes3 if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)]
    assert len(ons3) == 3 and len(offs3) == 3


def test_remv_sus_preserves_trailing_rest_duration_at_eof(tmp_path: Path) -> None:
    in_p = tmp_path / "sustained_trailing_rest.mid"
    out_p = tmp_path / "sustained_trailing_rest_out.mid"
    m = mido.MidiFile(type=0, ticks_per_beat=192)
    m.tracks.append(
        mido.MidiTrack(
            [
                mido.MetaMessage("set_tempo", tempo=500000, time=0),
                mido.MetaMessage("track_name", name="ZOE-VOICE", time=0),
                mido.Message("control_change", channel=0, control=64, value=127, time=0),
                mido.MetaMessage("lyrics", text="Hello", time=0),
                mido.Message("note_on", channel=0, note=60, velocity=90, time=0),
                mido.Message("note_off", channel=0, note=60, velocity=0, time=96),
                mido.MetaMessage("marker", text="REST trailing", time=96),
                mido.MetaMessage("end_of_track", time=192),
            ]
        )
    )
    m.save(str(in_p))

    conv = atari_midi.convert_to_atari_type0(in_p, out_p, tpb=192, remove_sustain=True)
    assert conv["out_duration_s"] == pytest.approx(1.0, abs=1e-3)
    assert midi_io.import_midi(out_p) == [Say("Hello"), Rest(500, "trailing")]


def test_same_tick_simultaneous_sing_fifo_pairing(tmp_path: Path) -> None:
    tl = [
        {"t0": 0.0, "t1": 0.5, "kind": "say", "text": "One", "sing": True, "note": 60, "beats": 1.0, "bpm": 120.0},
        {"t0": 0.0, "t1": 0.5, "kind": "say", "text": "Two", "sing": True, "note": 67, "beats": 2.0, "bpm": 100.0},
    ]
    p = tmp_path / "same_tick_sing.mid"
    midi_io.export(tl, p, fmt=1, tpb=480)
    assert midi_io.import_midi(p) == [
        Sing("One", note=60, beats=1.0, bpm=120.0),
        Sing("Two", note=67, beats=2.0, bpm=100.0),
    ]


def test_malformed_zero_set_tempo_raises_value_error(tmp_path: Path) -> None:
    p = tmp_path / "zero_tempo.mid"
    m = mido.MidiFile(type=0, ticks_per_beat=192)
    m.tracks.append(
        mido.MidiTrack(
            [
                mido.MetaMessage("set_tempo", tempo=0, time=0),
                mido.MetaMessage("end_of_track", time=0),
            ]
        )
    )
    m.save(str(p))

    info = atari_midi.inspect_midi(p)
    assert any("set_tempo" in w for w in info["warnings"])

    with pytest.raises(ValueError):
        atari_midi.convert_to_atari_type0(p, tmp_path / "out.mid")


def test_cli_midi_render_and_score_roundtrip_with_bracketed_lyrics(tmp_path: Path) -> None:
    from zoe_voice import score

    # Unknown unescaped tags must still raise ValueError
    for bad_tag in ("[unknown_tag]", "[Verse 1]", "hello [Chorus] world", r"abc\\[unknown_tag]"):
        with pytest.raises(ValueError, match="unknown ZoeScore tag"):
            score.parse(bad_tag)

    # Escaped to_markup round-trips Say, Rest, and Sing containing brackets and trailing backslashes cleanly
    for ev_in in (
        [CC("excitement", 108), Say("[Verse 1] Hello world [Chorus]")],
        [Rest(250, "end\\"), Say("hello [Verse 1] world")],
        [Sing("abc\\", 64, 1.0, 104.0), Say("hello ] world")],
        [Rest(250, r"a\[b\]\\"), Say("ok ]")],
        [Sing(r"a[b]c\\", 64, 1.0, 104.0), Say("[Verse 1] hello ]")],
    ):
        markup = to_markup(ev_in)
        assert score.parse(markup) == ev_in

    # CLI midi-render renders a valid .mid containing bracketed lyrics/text meta events
    mid_path = tmp_path / "bracket_lyrics.mid"
    wav_path = tmp_path / "bracket_lyrics.wav"
    m = mido.MidiFile(type=0, ticks_per_beat=480)
    tr = mido.MidiTrack()
    m.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("control_change", channel=0, control=20, value=108, time=0))
    tr.append(mido.MetaMessage("lyrics", text="[Verse 1] Hello world", time=0))
    tr.append(mido.Message("note_on", channel=0, note=62, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=62, velocity=0, time=480))
    tr.append(mido.MetaMessage("text", text="[Chorus]", time=120))
    tr.append(mido.Message("note_on", channel=0, note=64, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=64, velocity=0, time=480))
    m.save(str(mid_path))

    env = {**os.environ, "ZOE_VOICE_HOME": str(tmp_path / "zoe_home")}
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "zoe_voice.cli",
            "midi-render",
            str(mid_path),
            "-v",
            "zoe-native",
            "-o",
            str(wav_path),
            "-q",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["policy"] == "speak"
    assert round(payload["mood"]["excitement"]) == 108
    data, sr = sf.read(str(wav_path), dtype="float32")
    assert sr == 24000 and len(data) > 2400 and np.all(np.isfinite(data))
