"""Atari ST / Cubase Standard MIDI workflows for zoe-voice.

Provides:
- ``ATARI_PPQN_PRESETS = (96, 192, 480)``
- ``CUBASE_DRUM_MAP`` (GM/Cubase percussion + zoe-voice channel-10 vocal pad map)
- ``GM_DRUM_MAP`` (47-note GM/Atari ST percussion metadata keyed by MIDI note 35..81)
- ``inspect_midi(path)`` — inspect SMF format, PPQN, tracks, tempos, channels, CCs, vocals & Atari warnings
- ``convert_to_atari_type0(...)`` — SMF Type 0 export with ONETEMPO, CTL_TRIM, and REMV_SUS transforms
- ``preview_midi_psg(path, sr=24000)`` — Atari YM2149 PSG audio preview of a Standard MIDI file
- ``list_midi_ports()`` — safe read-only ALSA/rtmidi port probe
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mido
import numpy as np

from .score import VOCAL_NOTES
from .synth import synthesize_atari_psg

ATARI_PPQN_PRESETS: tuple[int, ...] = (96, 192, 480)
DEFAULT_TEMPO_US: int = 500_000
NOTE_VOCALS: dict[int, str] = {v: k for k, v in VOCAL_NOTES.items()}

# 47-note General MIDI Level 1 / Electronic Images Atari ST `midiplay` Percussion Map (notes 35..81)
_GM_PERCUSSION_SPECS: tuple[tuple[int, str, str, str], ...] = (
    (35, "Acoustic Bass Drum", "Kick 2", "kick"),
    (36, "Bass Drum 1", "Kick 1", "kick"),
    (37, "Side Stick", "Rimshot", "snare"),
    (38, "Acoustic Snare", "Snare 1", "snare"),
    (39, "Hand Clap", "Clap", "perc"),
    (40, "Electric Snare", "Snare 2", "snare"),
    (41, "Low Floor Tom", "Floor Tom Lo", "tom"),
    (42, "Closed Hi-Hat", "HH Closed", "hihat"),
    (43, "High Floor Tom", "Floor Tom Hi", "tom"),
    (44, "Pedal Hi-Hat", "HH Pedal", "hihat"),
    (45, "Low Tom", "Tom Lo", "tom"),
    (46, "Open Hi-Hat", "HH Open", "hihat"),
    (47, "Low-Mid Tom", "Tom Lo-Mid", "tom"),
    (48, "Hi-Mid Tom", "Tom Hi-Mid", "tom"),
    (49, "Crash Cymbal 1", "Crash 1", "cymbal"),
    (50, "High Tom", "Tom Hi", "tom"),
    (51, "Ride Cymbal 1", "Ride 1", "cymbal"),
    (52, "Chinese Cymbal", "China", "cymbal"),
    (53, "Ride Bell", "Ride Bell", "cymbal"),
    (54, "Tambourine", "Tambourine", "perc"),
    (55, "Splash Cymbal", "Splash", "cymbal"),
    (56, "Cowbell", "Cowbell", "perc"),
    (57, "Crash Cymbal 2", "Crash 2", "cymbal"),
    (58, "Vibraslap", "Vibraslap", "perc"),
    (59, "Ride Cymbal 2", "Ride 2", "cymbal"),
    (60, "Hi Bongo", "Bongo Hi", "perc"),
    (61, "Low Bongo", "Bongo Lo", "perc"),
    (62, "Mute Hi Conga", "Conga Mute", "perc"),
    (63, "Open Hi Conga", "Conga Hi", "perc"),
    (64, "Low Conga", "Conga Lo", "perc"),
    (65, "High Timbale", "Timbale Hi", "perc"),
    (66, "Low Timbale", "Timbale Lo", "perc"),
    (67, "High Agogo", "Agogo Hi", "perc"),
    (68, "Low Agogo", "Agogo Lo", "perc"),
    (69, "Cabasa", "Cabasa", "perc"),
    (70, "Maracas", "Maracas", "perc"),
    (71, "Short Whistle", "Whistle Short", "perc"),
    (72, "Long Whistle", "Whistle Long", "perc"),
    (73, "Short Guiro", "Guiro Short", "perc"),
    (74, "Long Guiro", "Guiro Long", "perc"),
    (75, "Claves", "Claves", "perc"),
    (76, "Hi Wood Block", "Wood Block Hi", "perc"),
    (77, "Low Wood Block", "Wood Block Lo", "perc"),
    (78, "Mute Cuica", "Cuica Mute", "perc"),
    (79, "Open Cuica", "Cuica Open", "perc"),
    (80, "Mute Triangle", "Triangle Mute", "perc"),
    (81, "Open Triangle", "Triangle Open", "perc"),
)

GM_DRUM_MAP: dict[int, dict[str, str | None]] = {
    note: {
        "gm_name": gm_name,
        "cubase_name": cubase_name,
        "vocal": NOTE_VOCALS.get(note),
        "gm_group": gm_group,
    }
    for note, gm_name, cubase_name, gm_group in _GM_PERCUSSION_SPECS
}

# Name -> MIDI note number (0..127) bridging GM/Cubase Atari ST names and Zoe vocal pads
CUBASE_DRUM_MAP: dict[str, int] = {}
for _note, _gm_name, _cubase_name, _ in _GM_PERCUSSION_SPECS:
    CUBASE_DRUM_MAP[_gm_name] = _note
    CUBASE_DRUM_MAP.setdefault(_cubase_name, _note)
CUBASE_DRUM_MAP.update({
    "Kick": 36,
    "Bass Drum": 36,
    "Snare": 38,
})
for _vocal_name, _vocal_note in VOCAL_NOTES.items():
    CUBASE_DRUM_MAP[_vocal_name] = _vocal_note


def drum_note_info(note_or_name: int | str) -> dict[str, Any]:
    """Look up GM/Cubase/Zoe vocal drum info by MIDI note number or drum/vocal name."""
    if isinstance(note_or_name, str):
        key = note_or_name.strip()
        if key in CUBASE_DRUM_MAP:
            note = CUBASE_DRUM_MAP[key]
        else:
            lower = key.lower()
            match = next((n for name, n in CUBASE_DRUM_MAP.items() if name.lower() == lower), None)
            if match is None:
                raise KeyError(f"Unknown Cubase/GM drum name: {note_or_name!r}")
            note = match
    else:
        note = int(note_or_name)
    meta = GM_DRUM_MAP.get(note)
    if meta is None:
        return {
            "note": note,
            "gm_name": None,
            "cubase_name": None,
            "vocal": NOTE_VOCALS.get(note),
            "gm_group": None,
        }
    return {"note": note, **meta}


def _load_smf(path: str | Path) -> mido.MidiFile:
    try:
        return mido.MidiFile(str(path))
    except (ValueError, OSError, EOFError):
        raise
    except Exception as exc:
        raise ValueError(f"Invalid MIDI file {path!r}: {exc}") from exc


def inspect_midi(path: str | Path) -> dict[str, Any]:
    """Inspect a Standard MIDI File and report Atari ST compatibility warnings."""
    mid = _load_smf(path)
    tpb = int(mid.ticks_per_beat)
    fmt = int(mid.type)
    tracks = len(mid.tracks)

    tempos: list[int] = []
    channels_set: set[int] = set()
    note_count = 0
    lyrics_count = 0
    cc_count = 0
    sysex_count = 0
    cc_breakdown: dict[int, int] = {}
    vocal_hits: list[dict[str, Any]] = []
    drum_hits: list[dict[str, Any]] = []

    for tr in mid.tracks:
        for msg in tr:
            if hasattr(msg, "channel"):
                channels_set.add(int(msg.channel))
            if msg.type == "set_tempo":
                tempos.append(int(msg.tempo))
            elif msg.type == "lyrics":
                lyrics_count += 1
            elif msg.type == "control_change":
                cc_count += 1
                ctrl = int(msg.control)
                cc_breakdown[ctrl] = cc_breakdown.get(ctrl, 0) + 1
            elif msg.type == "sysex":
                sysex_count += 1
            elif msg.type == "note_on" and msg.velocity > 0:
                note_count += 1
                if msg.channel == 9:
                    gm_info = GM_DRUM_MAP.get(int(msg.note), {})
                    hit = {
                        "channel": int(msg.channel),
                        "note": int(msg.note),
                        "velocity": int(msg.velocity),
                        "gm_name": gm_info.get("gm_name"),
                        "vocal": NOTE_VOCALS.get(int(msg.note)),
                    }
                    drum_hits.append(hit)
                    if int(msg.note) in NOTE_VOCALS:
                        vocal_hits.append({
                            "channel": int(msg.channel),
                            "note": int(msg.note),
                            "vocal": NOTE_VOCALS[int(msg.note)],
                            "velocity": int(msg.velocity),
                        })

    duration_s = 0.0
    if tpb > 0:
        try:
            raw_len = float(mid.length)
            if math.isfinite(raw_len):
                duration_s = max(0.0, raw_len)
        except (ValueError, ZeroDivisionError):
            duration_s = 0.0

    sustain_count = cc_breakdown.get(64, 0)
    invalid_tempos = [t for t in tempos if t <= 0]
    tempo_bpms = [round(float(mido.tempo2bpm(t)), 2) if t > 0 else 0.0 for t in tempos]

    warnings: list[str] = []
    if invalid_tempos:
        warnings.append(f"Invalid non-positive set_tempo value(s): {invalid_tempos}")
    if tpb <= 0:
        warnings.append(f"SMPTE timecode division ({tpb}) is unsupported by Atari ST players")
    elif tpb not in ATARI_PPQN_PRESETS:
        warnings.append(f"Non-standard Atari ST PPQN {tpb}; expected one of {ATARI_PPQN_PRESETS}")
    if fmt == 2:
        warnings.append("SMF Type 2 is unsupported by Atari ST players (e.g. midiplay)")
    elif fmt != 0:
        warnings.append(f"SMF Type {fmt}; Atari ST utilities (mid_util) require Type 0")
    if tracks > 16:
        warnings.append(f"Track count {tracks} exceeds classic 16-track Atari ST limit")
    if len(tempos) > 1:
        warnings.append(f"Multiple tempo events ({len(tempos)}); ONETEMPO flattening recommended")
    elif len(tempos) == 0:
        warnings.append("No set_tempo event; defaults to 120 BPM (500000 us/beat)")
    if sustain_count > 0:
        warnings.append(f"Contains {sustain_count} CC 64 sustain events; REMV_SUS cleanup available")
    if cc_count > 64 or (duration_s > 0.0 and cc_count / max(duration_s, 0.1) > 12.0):
        warnings.append(
            f"High CC density ({cc_count} events) may saturate 31.25 kbaud Atari ST MIDI; CTL_TRIM thinning recommended"
        )
    if sysex_count > 0:
        warnings.append(f"Contains {sysex_count} SysEx message(s)")

    return {
        "path": str(path),
        "format": fmt,
        "tpb": tpb,
        "tracks": tracks,
        "duration_s": round(duration_s, 4),
        "tempos": tempos,
        "tempo_count": len(tempos),
        "tempo_bpms": tempo_bpms,
        "bpms": tempo_bpms,
        "channels": sorted(channels_set),
        "note_count": note_count,
        "lyrics_count": lyrics_count,
        "cc_count": cc_count,
        "sustain_count": sustain_count,
        "sysex_count": sysex_count,
        "cc_breakdown": cc_breakdown,
        "vocal_hits": vocal_hits,
        "drum_hits": drum_hits,
        "warnings": warnings,
    }


def convert_to_atari_type0(
    in_path: str | Path,
    out_path: str | Path,
    tpb: int = 192,
    flatten_tempo: bool = True,
    trim_cc: bool = True,
    remove_sustain: bool = False,
) -> dict[str, Any]:
    """Convert an SMF Type 0/1 file into a clean Atari ST SMF Type 0 file.

    Transforms:
    - ``flatten_tempo=True`` (ONETEMPO): integrate real-time seconds across the source tempo map
      and rescale all ticks onto the first (or default 500000 us/beat) constant tempo.
    - ``remove_sustain=True`` (REMV_SUS): strip CC 64 sustain pedal messages and stretch held
      ``note_off`` events to pedal release (or EOF).
    - ``trim_cc=True`` (CTL_TRIM): coalesce same-tick duplicate ``(channel, control)`` updates and
      thin consecutive identical ``(channel, control, value)`` messages (never dropping notes).
    """
    if isinstance(tpb, bool) or not isinstance(tpb, int) or tpb <= 0 or tpb > 32767:
        raise ValueError(f"tpb must be an integer in [1, 32767], got {tpb!r}")

    mid = _load_smf(in_path)
    orig_tpb = int(mid.ticks_per_beat)
    if orig_tpb <= 0:
        raise ValueError(f"Unsupported non-positive/SMPTE ticks_per_beat: {orig_tpb}")

    cur_tempo = DEFAULT_TEMPO_US
    first_tempo: int | None = None
    abs_orig_tick = 0
    t_sec = 0.0
    raw_events: list[tuple[float, int, int, mido.Message | mido.MetaMessage]] = []
    max_eot_sec = 0.0
    max_eot_tick = 0
    has_rest_marker = False

    for seq_idx, msg in enumerate(mido.merge_tracks(mid.tracks)):
        dt = msg.time
        abs_orig_tick += dt
        t_sec += mido.tick2second(dt, orig_tpb, cur_tempo)
        if msg.type == "end_of_track":
            max_eot_sec = max(max_eot_sec, t_sec)
            max_eot_tick = max(max_eot_tick, abs_orig_tick)
            continue
        if msg.type == "set_tempo":
            tempo_val = int(msg.tempo)
            if tempo_val <= 0:
                raise ValueError(f"Invalid non-positive set_tempo: {tempo_val}")
            if first_tempo is None:
                first_tempo = tempo_val
            cur_tempo = tempo_val
        elif msg.type == "marker" and msg.text.strip().startswith("REST"):
            has_rest_marker = True
        raw_events.append((t_sec, abs_orig_tick, seq_idx, msg))

    try:
        orig_duration_s = float(mid.length)
    except ValueError:
        orig_duration_s = float(t_sec)

    target_tempo = first_tempo if first_tempo is not None else DEFAULT_TEMPO_US
    if target_tempo <= 0:
        raise ValueError(f"Invalid non-positive set_tempo: {target_tempo}")

    mapped: list[tuple[int, int, mido.Message | mido.MetaMessage]] = []
    if flatten_tempo:
        mapped.append((0, -1, mido.MetaMessage("set_tempo", tempo=target_tempo, time=0)))
        scale = float(tpb) * 1_000_000.0 / float(target_tempo)
        for ev_t, _, seq_idx, msg in raw_events:
            if msg.type == "set_tempo":
                continue
            new_tick = max(0, int(round(ev_t * scale)))
            mapped.append((new_tick, seq_idx, msg))
    else:
        if first_tempo is None:
            mapped.append((0, -1, mido.MetaMessage("set_tempo", tempo=target_tempo, time=0)))
        for _, ev_tick, seq_idx, msg in raw_events:
            new_tick = max(0, int(round(ev_tick * tpb / orig_tpb)))
            mapped.append((new_tick, seq_idx, msg))

    mapped.sort(key=lambda x: (x[0], x[1]))

    # REMV_SUS: remove CC 64 and stretch sustained note_offs to pedal release or EOF
    removed_sustain_events = 0
    if remove_sustain:
        sustain_on = [False] * 16
        sounding: list[dict[int, int]] = [{} for _ in range(16)]
        held: list[dict[int, int]] = [{} for _ in range(16)]
        max_tick = max((t for t, _, _ in mapped), default=0)
        sus_events: list[tuple[int, mido.Message | mido.MetaMessage]] = []

        for tick, _, msg in mapped:
            if msg.type == "control_change" and msg.control == 64:
                removed_sustain_events += 1
                ch = msg.channel
                if msg.value >= 64:
                    sustain_on[ch] = True
                else:
                    sustain_on[ch] = False
                    for note in sorted(list(held[ch])):
                        if sounding[ch].get(note, 0) == 0:
                            cnt = held[ch].pop(note)
                            for _ in range(cnt):
                                sus_events.append((tick, mido.Message("note_off", channel=ch, note=note, velocity=0, time=0)))
                continue
            if msg.type == "note_on" and msg.velocity > 0:
                ch, note = msg.channel, msg.note
                held_cnt = held[ch].pop(note, 0)
                for _ in range(held_cnt):
                    sus_events.append((tick, mido.Message("note_off", channel=ch, note=note, velocity=0, time=0)))
                sounding[ch][note] = sounding[ch].get(note, 0) + 1
                sus_events.append((tick, msg))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                ch, note = msg.channel, msg.note
                cur_sounding = sounding[ch].get(note, 0)
                if cur_sounding > 1:
                    sounding[ch][note] = cur_sounding - 1
                else:
                    sounding[ch].pop(note, None)
                if sustain_on[ch]:
                    held[ch][note] = held[ch].get(note, 0) + 1
                else:
                    sus_events.append((tick, msg))
                    if sounding[ch].get(note, 0) == 0:
                        held_cnt = held[ch].pop(note, 0)
                        for _ in range(held_cnt):
                            sus_events.append((tick, mido.Message("note_off", channel=ch, note=note, velocity=0, time=0)))
            else:
                sus_events.append((tick, msg))

        eof_note_offs: list[tuple[int, mido.Message | mido.MetaMessage]] = []
        for ch in range(16):
            for note in sorted(held[ch]):
                for _ in range(held[ch][note]):
                    eof_note_offs.append((max_tick, mido.Message("note_off", channel=ch, note=note, velocity=0, time=0)))
        if eof_note_offs:
            insert_idx = len(sus_events)
            while (
                insert_idx > 0
                and sus_events[insert_idx - 1][0] == max_tick
                and sus_events[insert_idx - 1][1].type == "marker"
                and sus_events[insert_idx - 1][1].text.strip().startswith("REST")
            ):
                insert_idx -= 1
            sus_events[insert_idx:insert_idx] = eof_note_offs
        stream: list[tuple[int, mido.Message | mido.MetaMessage]] = sus_events
    else:
        stream = [(tick, msg) for tick, _, msg in mapped]

    # CTL_TRIM: coalesce same-tick CCs and drop consecutive identical (channel, control, value)
    trimmed_cc_events = 0
    if trim_cc:
        last_idx_at_tick: dict[tuple[int, int, int], int] = {}
        for idx, (tick, msg) in enumerate(stream):
            if msg.type == "control_change":
                last_idx_at_tick[(tick, msg.channel, msg.control)] = idx

        dedup_tick_stream: list[tuple[int, mido.Message | mido.MetaMessage]] = []
        for idx, (tick, msg) in enumerate(stream):
            if msg.type == "control_change":
                key = (tick, msg.channel, msg.control)
                if idx != last_idx_at_tick[key]:
                    trimmed_cc_events += 1
                    continue
            dedup_tick_stream.append((tick, msg))

        last_cc_val: dict[tuple[int, int], int] = {}
        final_events: list[tuple[int, mido.Message | mido.MetaMessage]] = []
        for tick, msg in dedup_tick_stream:
            if msg.type == "control_change":
                ck = (msg.channel, msg.control)
                if last_cc_val.get(ck) == msg.value:
                    trimmed_cc_events += 1
                    continue
                last_cc_val[ck] = msg.value
            final_events.append((tick, msg))
    else:
        final_events = stream

    out_mid = mido.MidiFile(type=0, ticks_per_beat=int(tpb))
    tr = mido.MidiTrack()
    out_mid.tracks.append(tr)
    last_tick = 0
    for tick, msg in final_events:
        delta = max(0, int(tick) - last_tick)
        tr.append(msg.copy(time=delta))
        last_tick = max(last_tick, int(tick))
    eot_delta = 0
    if has_rest_marker and final_events:
        last_tick_events = [msg for tick, msg in final_events if tick == last_tick]
        has_trailing_rest = any(
            msg.type == "marker" and msg.text.strip().startswith("REST")
            for msg in last_tick_events
        ) and not any(
            msg.type in ("lyrics", "text") or (msg.type == "note_on" and msg.velocity > 0)
            for msg in last_tick_events
        )
        if has_trailing_rest:
            if flatten_tempo:
                eot_tick = max(0, int(round(max_eot_sec * float(tpb) * 1_000_000.0 / float(target_tempo))))
            else:
                eot_tick = max(0, int(round(max_eot_tick * tpb / orig_tpb)))
            eot_delta = max(0, eot_tick - last_tick)
    tr.append(mido.MetaMessage("end_of_track", time=eot_delta))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_mid.save(str(out_p))

    return {
        "in_path": str(in_path),
        "out_path": str(out_p),
        "format": 0,
        "tpb": int(tpb),
        "orig_tpb": orig_tpb,
        "orig_format": int(mid.type),
        "tempo_us": int(target_tempo),
        "bpm": round(float(mido.tempo2bpm(target_tempo)), 2),
        "orig_duration_s": round(orig_duration_s, 4),
        "out_duration_s": round(float(out_mid.length), 4),
        "removed_sustain_events": removed_sustain_events,
        "trimmed_cc_events": trimmed_cc_events,
        "event_count": len(tr),
    }


def preview_midi_psg(path: str | Path, sr: int = 24000) -> tuple[np.ndarray, int]:
    """Synthesize an Atari YM2149 PSG audio preview from any valid Standard MIDI file."""
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")

    mid = _load_smf(path)
    tpb = int(mid.ticks_per_beat)
    if tpb <= 0:
        raise ValueError(f"Unsupported non-positive/SMPTE ticks_per_beat: {tpb}")

    tempo = DEFAULT_TEMPO_US
    t_sec = 0.0
    active: dict[tuple[int, int], list[tuple[float, int]]] = {}
    melodic_events: list[dict[str, float]] = []
    perc_events: list[dict[str, float]] = []

    for msg in mido.merge_tracks(mid.tracks):
        t_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = int(msg.tempo)
            if tempo <= 0:
                raise ValueError(f"Invalid non-positive set_tempo: {tempo}")
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (int(msg.channel), int(msg.note))
            active.setdefault(key, []).append((t_sec, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (int(msg.channel), int(msg.note))
            stack = active.get(key)
            if stack:
                start_t, vel = stack.pop(0)
                dur = max(0.03, t_sec - start_t)
                ev = {
                    "midi_note": int(msg.note),
                    "start_sec": float(start_t),
                    "duration_sec": float(dur),
                    "velocity": int(vel),
                }
                if msg.channel == 9:
                    ev["duration_sec"] = min(0.18, dur)
                    perc_events.append(ev)
                else:
                    melodic_events.append(ev)

    end_t = t_sec + 0.10
    for (ch, note), stack in active.items():
        for start_t, vel in stack:
            dur = max(0.05, end_t - start_t)
            ev = {
                "midi_note": int(note),
                "start_sec": float(start_t),
                "duration_sec": float(min(0.18, dur) if ch == 9 else dur),
                "velocity": int(vel),
            }
            if ch == 9:
                perc_events.append(ev)
            else:
                melodic_events.append(ev)

    chosen = melodic_events if melodic_events else perc_events
    audio = synthesize_atari_psg(chosen, sr=sr)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = (audio / peak * 0.95).astype(np.float32)
    return audio, int(sr)


def list_midi_ports() -> list[str]:
    """Safely probe available ALSA/rtmidi MIDI input and output ports."""
    ports: list[str] = []
    seen: set[str] = set()
    for getter in (mido.get_input_names, mido.get_output_names):
        try:
            names = getter()
        except Exception:
            names = []
        for name in names:
            s = str(name)
            if s not in seen:
                seen.add(s)
                ports.append(s)
    return ports


# ---------------------------------------------------------------------------
# Reverse-engineered Atari ST MC6850 ACIA hardware timing (emutos/bios/midi.c)
# & Tim Wright's GROOVE.PRG polyrhythmic analogue step sequencer (GROOVE.TXT)
# ---------------------------------------------------------------------------
ACIA_BAUD: float = 31_250.0
ACIA_BITS_PER_BYTE: float = 10.0  # 8N1: 1 start + 8 data + 1 stop (ACIA_D8N1S)
ACIA_BYTE_SEC: float = ACIA_BITS_PER_BYTE / ACIA_BAUD  # exact 320 microseconds


def simulate_acia_timing(path: str | Path) -> dict[str, Any]:
    """Simulate Atari ST MC6850 ACIA 31,250-baud serial MIDI wire serialization.

    Every non-meta MIDI byte takes 320 microseconds (emutos/bios/midi.c: bconout3/midiws).
    Reports exact wire bytes, peak serialization queue lag, bandwidth utilization,
    and warnings if simultaneous chords/CC bursts exceed tight ST timing (>5 ms).
    """
    mid = _load_smf(path)
    tpb = int(mid.ticks_per_beat)
    if tpb <= 0:
        raise ValueError(f"Unsupported non-positive/SMPTE ticks_per_beat: {tpb}")

    tempo = DEFAULT_TEMPO_US
    t_sec = 0.0
    wire_free_t = 0.0
    total_bytes = 0
    msg_count = 0
    peak_lag_ms = 0.0
    lag_sum_ms = 0.0
    max_burst_bytes = 0
    burst_bytes = 0
    last_msg_t = -1.0

    for msg in mido.merge_tracks(mid.tracks):
        t_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = int(msg.tempo)
            if tempo <= 0:
                raise ValueError(f"Invalid non-positive set_tempo: {tempo}")
            continue
        if msg.is_meta:
            continue
        raw_len = len(msg.bytes())
        total_bytes += raw_len
        msg_count += 1
        if abs(t_sec - last_msg_t) < 1e-6:
            burst_bytes += raw_len
        else:
            burst_bytes = raw_len
            last_msg_t = t_sec
        if burst_bytes > max_burst_bytes:
            max_burst_bytes = burst_bytes

        send_start = max(t_sec, wire_free_t)
        lag_ms = (send_start - t_sec) * 1000.0
        wire_free_t = send_start + raw_len * ACIA_BYTE_SEC
        if lag_ms > peak_lag_ms:
            peak_lag_ms = lag_ms
        lag_sum_ms += lag_ms

    dur_s = max(t_sec, wire_free_t, 1e-6)
    bw_pct = min(100.0, (total_bytes * ACIA_BYTE_SEC / dur_s) * 100.0)
    warnings_out: list[str] = []
    if peak_lag_ms > 5.0:
        warnings_out.append(
            f"ACIA 31.25kbaud burst lag {peak_lag_ms:.2f}ms (>5ms): consider thinning CC bursts (CTL_TRIM)"
        )
    if bw_pct > 65.0:
        warnings_out.append(f"High MIDI wire utilization ({bw_pct:.1f}%): risk of Atari ST ACIA congestion")

    return {
        "path": str(path),
        "acia_baud": int(ACIA_BAUD),
        "byte_us": round(ACIA_BYTE_SEC * 1e6, 2),
        "message_count": msg_count,
        "wire_bytes": total_bytes,
        "max_burst_bytes": max_burst_bytes,
        "peak_lag_ms": round(peak_lag_ms, 3),
        "mean_lag_ms": round(lag_sum_ms / max(1, msg_count), 3),
        "duration_s": round(dur_s, 4),
        "bandwidth_pct": round(bw_pct, 2),
        "warnings": warnings_out,
    }


GROOVE_DIRECTIONS = ("forward", "backward", "shuttle", "random", "single")


class GrooveTrack:
    """Single 1..16 step track modeled on Tim Wright's Atari ST GROOVE.PRG."""

    def __init__(
        self,
        steps: list[tuple[int, int, bool]],
        *,
        first_step: int = 0,
        last_step: int | None = None,
        direction: str = "forward",
        mode: str = "note",        # "note" | "vocal" | "cc"
        channel: int = 0,
        cc_number: int = 20,
    ) -> None:
        if not steps or len(steps) > 16:
            raise ValueError("GrooveTrack requires 1..16 steps")
        if direction not in GROOVE_DIRECTIONS:
            raise ValueError(f"direction must be one of {GROOVE_DIRECTIONS}, got {direction!r}")
        if mode not in ("note", "vocal", "cc"):
            raise ValueError(f"mode must be 'note', 'vocal', or 'cc', got {mode!r}")
        self.steps = [(int(v1), int(v2), bool(on)) for v1, v2, on in steps]
        self.first_step = max(0, min(len(self.steps) - 1, int(first_step)))
        self.last_step = max(self.first_step, min(len(self.steps) - 1, len(self.steps) - 1 if last_step is None else int(last_step)))
        self.direction = direction
        self.mode = mode
        self.channel = 9 if mode == "vocal" else int(max(0, min(15, channel)))
        self.cc_number = int(max(0, min(127, cc_number)))

    def sequence_indices(self, total_steps: int, seed: int = 1989) -> list[int]:
        lo, hi = self.first_step, self.last_step
        span = list(range(lo, hi + 1))
        if not span:
            return [0] * total_steps
        if self.direction == "single":
            return [lo] * total_steps
        if self.direction == "forward":
            return [span[i % len(span)] for i in range(total_steps)]
        if self.direction == "backward":
            rev = list(reversed(span))
            return [rev[i % len(rev)] for i in range(total_steps)]
        if self.direction == "shuttle":
            cycle = span + list(reversed(span[1:-1])) if len(span) > 2 else span
            return [cycle[i % len(cycle)] for i in range(total_steps)]
        rng = np.random.default_rng(seed)
        return [int(rng.choice(span)) for _ in range(total_steps)]


def build_zoe_groove_midi(
    out_path: str | Path,
    *,
    tracks: list[GrooveTrack] | None = None,
    bars: int = 2,
    bpm: float = 118.0,
    tpb: int = 192,
    transpose: int = 0,
    seed: int = 1989,
) -> dict[str, Any]:
    """Generate a polyrhythmic Atari ST GROOVE.PRG-style SMF Type-0 file that can
    simultaneously drive Zoe's melody notes, channel-10 vocal pads, and CC 20-24 mood curves."""
    if tpb not in ATARI_PPQN_PRESETS:
        raise ValueError(f"tpb must be one of {ATARI_PPQN_PRESETS}, got {tpb}")
    if bars <= 0 or bars > 64:
        raise ValueError(f"bars must be in 1..64, got {bars}")
    if not math.isfinite(bpm) or bpm < 30.0 or bpm > 300.0:
        raise ValueError(f"bpm must be finite in [30, 300], got {bpm}")

    if tracks is None:
        # Default 3-track polyrhythmic Zoe Groove preset:
        # Track 1 (7-step shuttle melody), Track 2 (5-step vocal pad rhythm), Track 3 (4-step CC20 excitement sweep)
        tracks = [
            GrooveTrack(
                [(60, 96, True), (64, 88, True), (67, 94, True), (72, 102, True),
                 (71, 86, True), (67, 90, True), (62, 84, True)],
                direction="shuttle", mode="note", channel=0,
            ),
            GrooveTrack(
                [(36, 85, True), (40, 90, False), (42, 95, True), (38, 80, False), (46, 100, True)],
                direction="forward", mode="vocal", channel=9,
            ),
            GrooveTrack(
                [(55, 0, True), (82, 0, True), (112, 0, True), (74, 0, True)],
                direction="shuttle", mode="cc", channel=0, cc_number=20,
            ),
        ]

    total_steps = int(bars) * 16
    step_ticks = max(1, tpb // 4)  # 16th-note steps
    gate_ticks = max(1, int(round(step_ticks * 0.72)))
    tempo_us = int(round(mido.bpm2tempo(bpm)))

    events: list[tuple[int, int, mido.Message]] = []
    for ti, trk in enumerate(tracks):
        idxs = trk.sequence_indices(total_steps, seed=seed + ti * 97)
        for step_i, idx in enumerate(idxs):
            v1, v2, active = trk.steps[idx]
            if not active:
                continue
            tick = step_i * step_ticks
            if trk.mode == "cc":
                val = int(max(0, min(127, v1)))
                events.append((tick, 0, mido.Message("control_change", channel=trk.channel, control=trk.cc_number, value=val)))
            else:
                note = int(max(0, min(127, v1 + (transpose if trk.mode == "note" else 0))))
                vel = int(max(1, min(127, v2)))
                events.append((tick, 1, mido.Message("note_on", channel=trk.channel, note=note, velocity=vel)))
                events.append((tick + gate_ticks, -1, mido.Message("note_off", channel=trk.channel, note=note, velocity=0)))

    events.sort(key=lambda item: (item[0], item[1]))
    mid = mido.MidiFile(type=0, ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("track_name", name="ZOE-ATARI-GROOVE", time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    last = 0
    for tick, _, msg in events:
        tr.append(msg.copy(time=max(0, tick - last)))
        last = tick
    tr.append(mido.MetaMessage("end_of_track", time=step_ticks))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_p))
    acia = simulate_acia_timing(out_p)
    return {
        "out_path": str(out_p),
        "format": 0,
        "tpb": tpb,
        "bpm": round(float(bpm), 2),
        "bars": bars,
        "tracks": len(tracks),
        "event_count": len(events),
        "acia": acia,
    }


def hatari_launch_command(
    rom_path: str | Path | None = None,
    midi_in: str | None = None,
    midi_out: str | None = None,
) -> dict[str, Any]:
    """Build a safe, read-only Hatari + EmuTOS ALSA-MIDI launch command referencing
    installed system Hatari and EmuTOS firmware (never modifies external paths)."""
    import os
    import shlex
    import shutil
    env_dir = os.environ.get("ZOE_ATARI_MIDI_DIR", "").strip()
    rom_subpath = Path("01_os_firmware") / "emutos" / "emutos-512k-1.4" / "etos512us.img"
    candidates = [Path(env_dir).expanduser() / rom_subpath] if env_dir else []
    candidates.extend([
        Path.home() / "Zoe Sing" / "Atari-ST-MIDI" / rom_subpath,
        Path.home() / "Desktop" / "Zoe Sing" / "Atari-ST-MIDI" / rom_subpath,
    ])
    default_rom = next((p for p in candidates if p.is_file()), candidates[0])
    rom = Path(rom_path) if rom_path else default_rom
    hatari_bin = shutil.which("hatari") or "hatari"
    argv = [hatari_bin, "--tos", str(rom), "--midi", "on"]
    if midi_in:
        argv += ["--midi-in", str(midi_in)]
    if midi_out:
        argv += ["--midi-out", str(midi_out)]
    return {
        "hatari_found": shutil.which("hatari") is not None,
        "rom_exists": rom.is_file(),
        "rom_path": str(rom),
        "argv": argv,
        "command": " ".join(shlex.quote(x) for x in argv),
    }
