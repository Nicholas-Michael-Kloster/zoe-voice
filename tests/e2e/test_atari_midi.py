"""Opaque-box E2E tests for Standard MIDI round-trips & Atari ST / Cubase workflows (M2)."""
from __future__ import annotations

import sys
from pathlib import Path

import mido
import numpy as np
import pytest
import soundfile as sf

try:
    from .helpers import (
        ATARI_MIDI_DIR,
        assert_valid_midi,
        assert_valid_wav,
        snapshot_dir_stat,
    )
except ImportError:
    _E2E_DIR = str(Path(__file__).resolve().parent)
    if _E2E_DIR not in sys.path:
        sys.path.insert(0, _E2E_DIR)
    from helpers import (  # type: ignore[no-redef]
        ATARI_MIDI_DIR,
        assert_valid_midi,
        assert_valid_wav,
        snapshot_dir_stat,
    )


def _atari_fixture(*parts: str) -> Path:
    p = ATARI_MIDI_DIR.joinpath(*parts)
    assert p.exists(), f"Missing read-only Atari fixture: {p}"
    return p


def _tempo_count(info: dict) -> int:
    tempos = info.get("tempos")
    if isinstance(tempos, int):
        return tempos
    if isinstance(tempos, (list, tuple)):
        return len(tempos)
    return int(info.get("tempo_count", 0))


# ---------------------------------------------------------------------------
# Tier 1: Core Standard MIDI & Atari ST Functional Contracts
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.baseline
def test_baseline_midi_export_smf_channels_and_vocals(tmp_path: Path) -> None:
    """Baseline midi_io.export emits valid SMF with ch-1 lyrics, CC 20-24, and ch-10 vocal pads."""
    from zoe_voice import Zoe, midi_io
    from zoe_voice.score import CC_NUMBERS, VOCAL_NOTES

    z = Zoe("zoe-native", seed=1, auto_vocals=False)
    perf = z.perform("[excitement=105 warmth=85] Hello Atari! [laugh 90] [sigh 70]")
    out_mid = tmp_path / "baseline.mid"
    midi_io.export(perf.timeline, out_mid)

    assert_valid_midi(out_mid, expected_fmt=1, expected_tpb=480)
    mid = mido.MidiFile(str(out_mid))
    msgs = [m for tr in mid.tracks for m in tr]

    lyrics = [m.text for m in msgs if m.type == "lyrics"]
    assert any("Hello Atari!" in t for t in lyrics), f"Expected lyrics in {lyrics}"

    ch1_ccs = {m.control for m in msgs if m.type == "control_change" and m.channel == 0}
    assert set(CC_NUMBERS.values()).issubset(ch1_ccs)

    ch10_notes = {
        m.note for m in msgs if m.type == "note_on" and m.channel == 9 and m.velocity > 0
    }
    assert VOCAL_NOTES["laugh"] in ch10_notes
    assert VOCAL_NOTES["sigh"] in ch10_notes


@pytest.mark.tier1
@pytest.mark.m2
def test_midi_roundtrip_preserves_lyrics_cc_vocals_and_rest_reason(tmp_path: Path) -> None:
    """M2 midi_io export+import preserves ch-1 lyrics, CC 20-24, ch-10 vocals, and REST reason without spurious rests."""
    from zoe_voice import Zoe, midi_io
    from zoe_voice.score import CC, Rest, Say, Vocal

    z = Zoe("zoe-native", seed=2, auto_vocals=False)
    markup = (
        "[excitement=110 boredom=15 warmth=95 amusement=70 irritation=5] "
        "Hello there. [rest 450 dramatic pause] [chuckle 85] Back again!"
    )
    perf = z.perform(markup)
    out_mid = tmp_path / "roundtrip.mid"
    midi_io.export(perf.timeline, out_mid)
    assert_valid_midi(out_mid)

    events = midi_io.import_midi(out_mid)
    says = [e for e in events if isinstance(e, Say)]
    vocals = [e for e in events if isinstance(e, Vocal)]
    rests = [e for e in events if isinstance(e, Rest)]
    ccs = [e for e in events if isinstance(e, CC)]

    assert [s.text for s in says] == ["Hello there.", "Back again!"]
    assert any(v.name == "chuckle" and v.intensity == 85 for v in vocals), vocals
    assert any(r.reason == "dramatic pause" for r in rests), f"Expected REST reason in {rests}"
    # Clean round-trip must not insert spurious extra Rest events beyond the explicit one.
    assert len(rests) == 1, f"Spurious Rest events inserted on round-trip: {rests}"

    cc_latest = {}
    for c in ccs:
        cc_latest[c.name] = c.value
    assert cc_latest["excitement"] == 110
    assert cc_latest["boredom"] == 15
    assert cc_latest["warmth"] == 95
    assert cc_latest["amusement"] == 70
    assert cc_latest["irritation"] == 5


@pytest.mark.tier1
@pytest.mark.m2
def test_midi_roundtrip_preserves_ch1_pitches_and_sing_notes(tmp_path: Path) -> None:
    """M2 export+import preserves ch-1 note pitches (60 + pitch_st and Sing.note)."""
    from zoe_voice import midi_io
    from zoe_voice.engine import Renderer
    from zoe_voice.mood import DEFAULT_BASELINE
    from zoe_voice.score import Say, Sing
    from zoe_voice.voices import load

    spec = load("zoe-native")
    renderer = Renderer(spec)
    # Render a Sing sequence + spoken phrase to timeline
    events = [Sing("La", note=72, beats=1.0, bpm=120.0), Sing("Sol", note=67, beats=1.0, bpm=120.0), Say("Done.")]
    _, tl = renderer.render(events, dict(DEFAULT_BASELINE), seed=3)

    # Also test explicit pitch offset on a say timeline entry
    for item in tl:
        if item.get("kind") == "say" and item.get("text") == "Done.":
            item["pitch"] = 5.0

    out_mid = tmp_path / "pitches.mid"
    midi_io.export(tl, out_mid)
    mid = mido.MidiFile(str(out_mid))
    ch1_notes = [
        m.note for tr in mid.tracks for m in tr
        if m.type == "note_on" and m.channel == 0 and m.velocity > 0
    ]
    assert 72 in ch1_notes
    assert 67 in ch1_notes
    assert 65 in ch1_notes  # 60 + 5

    imported = midi_io.import_midi(out_mid)
    sings = [e for e in imported if isinstance(e, Sing)]
    melody_notes = {getattr(e, "note", None) for e in imported if getattr(e, "note", None) is not None}
    assert [s.note for s in sings] == [72, 67] or {72, 67}.issubset(melody_notes), imported
    done_says = [e for e in imported if isinstance(e, Say) and "Done." in e.text]
    assert done_says, imported
    pitch_st = getattr(done_says[0], "pitch_st", None)
    assert pitch_st is not None and round(pitch_st) == 5, f"Expected pitch_st=5 on {done_says[0]!r}"


@pytest.mark.tier1
@pytest.mark.m2
@pytest.mark.parametrize("fmt", [0, 1])
@pytest.mark.parametrize("tpb", [96, 192, 480])
def test_smf_type0_and_type1_across_atari_ppqn_presets(tmp_path: Path, fmt: int, tpb: int) -> None:
    """midi_io.export supports SMF Type 0 and Type 1 across ATARI_PPQN_PRESETS (96, 192, 480)."""
    from zoe_voice import Zoe, atari_midi, midi_io
    from zoe_voice.score import Say, Vocal

    assert atari_midi.ATARI_PPQN_PRESETS == (96, 192, 480)
    z = Zoe("zoe-native", seed=4, auto_vocals=False)
    perf = z.perform("[warmth=100] Atari preset check. [gasp 80]")

    out_mid = tmp_path / f"fmt{fmt}_tpb{tpb}.mid"
    midi_io.export(perf.timeline, out_mid, fmt=fmt, tpb=tpb)
    assert_valid_midi(out_mid, expected_fmt=fmt, expected_tpb=tpb)

    mid = mido.MidiFile(str(out_mid))
    if fmt == 0:
        assert len(mid.tracks) == 1

    recovered = midi_io.import_midi(out_mid)
    assert any(isinstance(e, Say) and "Atari preset check." in e.text for e in recovered)
    assert any(isinstance(e, Vocal) and e.name == "gasp" for e in recovered)


@pytest.mark.tier1
@pytest.mark.m2
def test_convert_to_atari_type0_on_real_atari_fixtures(tmp_path: Path) -> None:
    """convert_to_atari_type0 converts real read-only Atari-ST-MIDI fixtures without altering source dir."""
    from zoe_voice import atari_midi

    before = snapshot_dir_stat(ATARI_MIDI_DIR)

    qresult = _atari_fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "mid_util", "QRESULT.MID")
    test_mid = _atari_fixture("03_source_code", "atari_st_sources", "GFA Basic", "ftp.gfa.net", "pub", "gfa", "gfabasic", "windows", "listings", "multimedia", "test.mid")
    roll_mid = _atari_fixture("03_source_code", "atari_st_sources", "ASM", "Various", "Dave Lowe", "Lowe_MidwinterII", "210ROLL.MID")

    # 1. QRESULT.MID: 17 tempos -> 1 tempo, CC count bounded/trimmed
    q_before = atari_midi.inspect_midi(qresult)
    assert _tempo_count(q_before) == 17
    q_out = tmp_path / "QRESULT_type0.mid"
    atari_midi.convert_to_atari_type0(qresult, q_out, tpb=192, flatten_tempo=True, trim_cc=True)
    assert_valid_midi(q_out, expected_fmt=0, expected_tpb=192)
    q_after = atari_midi.inspect_midi(q_out)
    assert _tempo_count(q_after) == 1
    assert q_after["cc_count"] <= q_before["cc_count"]

    # 2. test.mid: 5 tracks Type 1 -> 1 track Type 0, CC count bounded/trimmed
    t_before = atari_midi.inspect_midi(test_mid)
    assert t_before["tracks"] == 5
    t_out = tmp_path / "test_type0.mid"
    atari_midi.convert_to_atari_type0(test_mid, t_out, tpb=192, flatten_tempo=True, trim_cc=True)
    assert_valid_midi(t_out, expected_fmt=0, expected_tpb=192)
    t_after = atari_midi.inspect_midi(t_out)
    assert t_after["tracks"] == 1
    assert t_after["cc_count"] <= t_before["cc_count"]

    # 3. 210ROLL.MID: 96 TPB, ch-10 (0-based channel 9) preserved
    r_before = atari_midi.inspect_midi(roll_mid)
    assert r_before["tpb"] == 96
    r_out = tmp_path / "210ROLL_type0.mid"
    atari_midi.convert_to_atari_type0(roll_mid, r_out, tpb=96, flatten_tempo=True, trim_cc=False)
    assert_valid_midi(r_out, expected_fmt=0, expected_tpb=96)
    r_after = atari_midi.inspect_midi(r_out)
    assert 9 in r_after["channels"]

    assert snapshot_dir_stat(ATARI_MIDI_DIR) == before


@pytest.mark.tier1
@pytest.mark.m2
def test_preview_midi_psg_on_real_atari_fixtures(tmp_path: Path) -> None:
    """preview_midi_psg synthesizes finite, non-empty Atari PSG audio for QEXAMPLE.MID and 210ROLL.MID."""
    from zoe_voice import atari_midi

    qexample = _atari_fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "mid_util", "QEXAMPLE.MID")
    roll_mid = _atari_fixture("03_source_code", "atari_st_sources", "ASM", "Various", "Dave Lowe", "Lowe_MidwinterII", "210ROLL.MID")

    for idx, src in enumerate((qexample, roll_mid)):
        audio, sr = atari_midi.preview_midi_psg(src, sr=24000)
        assert sr == 24000
        assert isinstance(audio, np.ndarray)
        assert audio.ndim == 1 and len(audio) > sr * 0.1
        assert np.all(np.isfinite(audio))
        assert float(np.max(np.abs(audio))) > 0.01

        wav_path = tmp_path / f"psg_preview_{idx}.wav"
        sf.write(str(wav_path), audio, sr)
        assert_valid_wav(wav_path, min_duration_s=0.1, expected_channels=1)


@pytest.mark.tier1
@pytest.mark.m2
def test_list_midi_ports_and_cubase_drum_map() -> None:
    """list_midi_ports is safe without hardware MIDI and CUBASE_DRUM_MAP maps GM/Cubase names to VOCAL_NOTES."""
    from zoe_voice import atari_midi
    from zoe_voice.score import VOCAL_NOTES

    ports = atari_midi.list_midi_ports()
    assert isinstance(ports, list)
    assert all(isinstance(p, str) for p in ports)

    dmap = atari_midi.CUBASE_DRUM_MAP
    assert isinstance(dmap, dict) and len(dmap) >= len(VOCAL_NOTES)
    mapped_notes = set(dmap.values())
    assert set(VOCAL_NOTES.values()).issubset(mapped_notes)


# ---------------------------------------------------------------------------
# Tier 2: Boundary, Error Handling & Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.m2
def test_convert_to_atari_type0_remove_sustain_remv_sus(tmp_path: Path) -> None:
    """remove_sustain=True (REMV_SUS) strips CC 64 and stretches held note_off to sustain release."""
    from zoe_voice import atari_midi

    in_mid = tmp_path / "with_sustain.mid"
    out_mid = tmp_path / "no_sustain.mid"

    mid = mido.MidiFile(type=0, ticks_per_beat=192)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("control_change", channel=0, control=64, value=127, time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=192))
    tr.append(mido.Message("control_change", channel=0, control=64, value=0, time=192))  # t=384
    mid.save(str(in_mid))

    atari_midi.convert_to_atari_type0(in_mid, out_mid, tpb=192, remove_sustain=True)
    assert_valid_midi(out_mid, expected_fmt=0, expected_tpb=192)

    out = mido.MidiFile(str(out_mid))
    cc64 = [m for trk in out.tracks for m in trk if m.type == "control_change" and m.control == 64]
    assert cc64 == [], f"CC 64 sustain should be removed: {cc64}"

    # Verify note 60 duration was extended from 192 ticks toward 384 ticks.
    t = 0
    on_tick, off_tick = None, None
    for m in out.tracks[0]:
        t += m.time
        if m.type == "note_on" and m.note == 60 and m.velocity > 0 and on_tick is None:
            on_tick = t
        elif ((m.type == "note_off") or (m.type == "note_on" and m.velocity == 0)) and m.note == 60:
            off_tick = t
    assert on_tick is not None and off_tick is not None
    assert (off_tick - on_tick) >= 350


@pytest.mark.tier2
@pytest.mark.m2
def test_atari_ppqn_duration_preservation_across_96_192_480(tmp_path: Path) -> None:
    """Total playback duration stays consistent across PPQN 96, 192, and 480."""
    from zoe_voice import Zoe, midi_io

    z = Zoe("zoe-native", seed=11, auto_vocals=False)
    perf = z.perform("First phrase. [rest 500] Second phrase. [laugh 80]")

    lengths = []
    for tpb in (96, 192, 480):
        out_mid = tmp_path / f"dur_{tpb}.mid"
        midi_io.export(perf.timeline, out_mid, fmt=0, tpb=tpb)
        lengths.append(mido.MidiFile(str(out_mid)).length)

    assert max(lengths) - min(lengths) < 0.05, f"Duration drift across PPQNs: {lengths}"


@pytest.mark.tier2
@pytest.mark.m2
def test_invalid_non_smf_and_truncated_midi_raise_clean_error(tmp_path: Path) -> None:
    """Invalid non-SMF files (DEMOSOUN.MID) and truncated .mid raise clean ValueError/OSError."""
    from zoe_voice import atari_midi, midi_io

    demosoun = _atari_fixture(
        "03_source_code", "atari_st_sources", "GFA Basic", "FRANK WINKELMANN", "MIDIPLAY.CBA", "DEMOSOUN.MID"
    )
    truncated = tmp_path / "truncated.mid"
    truncated.write_bytes(b"MThd\x00\x00\x00\x06\x00\x00")

    for bad_path in (demosoun, truncated):
        with pytest.raises((ValueError, OSError, EOFError)):
            midi_io.import_midi(bad_path)
        with pytest.raises((ValueError, OSError, EOFError)):
            atari_midi.inspect_midi(bad_path)
        with pytest.raises((ValueError, OSError, EOFError)):
            atari_midi.convert_to_atari_type0(bad_path, tmp_path / "fail.mid")
        with pytest.raises((ValueError, OSError, EOFError)):
            atari_midi.preview_midi_psg(bad_path)


@pytest.mark.tier2
@pytest.mark.m2
def test_convert_to_atari_type0_trim_cc_ctl_trim_reduces_redundant_ccs(tmp_path: Path) -> None:
    """trim_cc=True (CTL_TRIM) strictly reduces redundant/dense controller messages."""
    from zoe_voice import atari_midi

    in_mid = tmp_path / "redundant_ccs.mid"
    out_mid = tmp_path / "trimmed_ccs.mid"

    mid = mido.MidiFile(type=1, ticks_per_beat=192)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    # Emit redundant identical/dense CCs on ch-1 (CC 20 & CC 7)
    for _ in range(12):
        tr.append(mido.Message("control_change", channel=0, control=20, value=95, time=2))
    for _ in range(12):
        tr.append(mido.Message("control_change", channel=0, control=7, value=100, time=2))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=96))
    mid.save(str(in_mid))

    before = atari_midi.inspect_midi(in_mid)
    assert before["cc_count"] == 24
    atari_midi.convert_to_atari_type0(in_mid, out_mid, tpb=192, flatten_tempo=True, trim_cc=True)
    assert_valid_midi(out_mid, expected_fmt=0, expected_tpb=192)
    after = atari_midi.inspect_midi(out_mid)
    assert after["cc_count"] < before["cc_count"], (
        f"Expected trim_cc=True to reduce cc_count below {before['cc_count']}, got {after['cc_count']}"
    )
    assert after["cc_count"] >= 2


@pytest.mark.tier2
@pytest.mark.m2
def test_empty_timeline_midi_export_import_roundtrip(tmp_path: Path) -> None:
    """Exporting an empty timeline yields a valid empty SMF that imports back as []."""
    from zoe_voice import midi_io

    out_mid = tmp_path / "empty.mid"
    midi_io.export([], out_mid, fmt=0, tpb=192)
    assert_valid_midi(out_mid, expected_fmt=0, expected_tpb=192, allow_empty=True)
    assert midi_io.import_midi(out_mid) == []


@pytest.mark.tier2
@pytest.mark.m2
def test_out_of_range_cc_and_velocity_clamping_in_midi_export(tmp_path: Path) -> None:
    """Out-of-range CC, vocal intensity, and pitch values clamp cleanly within MIDI 0..127."""
    from zoe_voice import midi_io

    tl = [
        {"t0": 0.0, "t1": 0.0, "kind": "cc", "name": "excitement", "value": 250},
        {"t0": 0.0, "t1": 0.0, "kind": "cc", "name": "irritation", "value": -15},
        {"t0": 0.1, "t1": 0.5, "kind": "say", "text": "Extreme pitch", "pitch": 120.0},
        {"t0": 0.6, "t1": 0.9, "kind": "vocal", "name": "laugh", "intensity": 200},
        {"t0": 1.0, "t1": 1.2, "kind": "vocal", "name": "breath", "intensity": 0},
    ]
    out_mid = tmp_path / "clamped.mid"
    midi_io.export(tl, out_mid)
    assert_valid_midi(out_mid)

    mid = mido.MidiFile(str(out_mid))
    for msg in mid.tracks[0]:
        if msg.type == "control_change":
            assert 0 <= msg.value <= 127
        elif msg.type in ("note_on", "note_off"):
            assert 0 <= msg.note <= 127
            assert 0 <= msg.velocity <= 127


@pytest.mark.tier2
@pytest.mark.m2
def test_invalid_tpb_and_invalid_fmt_rejected(tmp_path: Path) -> None:
    """Invalid tpb or SMF format raises ValueError cleanly."""
    from zoe_voice import atari_midi, midi_io

    out_mid = tmp_path / "bad_cfg.mid"
    with pytest.raises(ValueError):
        midi_io.export([], out_mid, fmt=2, tpb=480)
    with pytest.raises(ValueError):
        midi_io.export([], out_mid, fmt=1, tpb=0)
    with pytest.raises(ValueError):
        midi_io.export([], out_mid, fmt=0, tpb=-96)

    qexample = _atari_fixture("02_midi_software", "umich", "umich.edu atari archive", "Music_extracted", "mid_util", "QEXAMPLE.MID")
    with pytest.raises(ValueError):
        atari_midi.convert_to_atari_type0(qexample, tmp_path / "bad_tpb.mid", tpb=0)
