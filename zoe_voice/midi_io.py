"""Standard MIDI File bridge.

Export: CC 20-24 on channel 1 carry the mood curves, each spoken phrase is a
note on channel 1 (pitch = 60 + semitone offset) with a lyrics meta event, and
vocals are drum hits on channel 10 (breath 36, gasp 37, sigh 38, hmm 40,
chuckle 42, laugh 46). Open the .mid in any sequencer - Cubase on an Atari ST
included - edit the curves, and render it back with `zoe-voice midi-render`.
"""
from __future__ import annotations

import math
import numbers
from pathlib import Path
import re

import mido

from .mood import DEFAULT_BASELINE
from .score import CC, CC_NUMBERS, CONTROLS, VOCAL_NOTES, Rest, Say, Sing, Vocal

TPB = 480
TEMPO = 500000  # 120 bpm -> 960 ticks per second
CC_NAMES = {v: k for k, v in CC_NUMBERS.items()}
NOTE_VOCALS = {v: k for k, v in VOCAL_NOTES.items()}

_SING_MARKER_RE = re.compile(
    r"^SING\s+note=(\d+)\s+beats=([^\s]+)\s+bpm=([^\s]+)$"
)


def _latin1(s: str) -> str:
    return s.encode("latin-1", "replace").decode("latin-1")


def _require_finite_num(name: str, val) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {val!r}")
    return fv


def _clamp_midi(v: float, lo: int = 0, hi: int = 127) -> int:
    fv = _require_finite_num("midi value", v)
    return int(max(lo, min(hi, round(fv))))


def _validate_int_range(name: str, val, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {val!r}")
    return int(val)


def _expected_pause(state: dict[str, float]) -> float:
    e = float(state.get("excitement", DEFAULT_BASELINE["excitement"])) / 127.0
    b = float(state.get("boredom", DEFAULT_BASELINE["boredom"])) / 127.0
    i = float(state.get("irritation", DEFAULT_BASELINE["irritation"])) / 127.0
    return max(0.08, 0.22 + 0.40 * b - 0.08 * e - 0.06 * i)


def export(timeline: list[dict], path, fmt: int = 1, tpb: int = TPB, tempo_us: int = TEMPO) -> str:
    """Export a Renderer timeline to Standard MIDI File (Type 0 or Type 1)."""
    if isinstance(fmt, bool) or not isinstance(fmt, int) or fmt not in (0, 1):
        raise ValueError(f"fmt must be 0 or 1, got {fmt!r}")
    tpb_i = _validate_int_range("tpb", tpb, 1, 32767)
    tempo_i = _validate_int_range("tempo_us", tempo_us, 1, 16_777_215)

    def sec(s, label: str = "time") -> int:
        sv = _require_finite_num(label, s)
        ticks_f = sv * tpb_i * 1_000_000.0 / tempo_i
        if not math.isfinite(ticks_f):
            raise ValueError(f"{label} overflows MIDI tick range: {s!r}")
        return max(0, int(round(ticks_f)))

    evs: list[tuple[int, int, int, mido.Message | mido.MetaMessage]] = []
    seq = 0
    max_end_tick = 0

    def push(tick: int, order: int, msg: mido.Message | mido.MetaMessage) -> None:
        nonlocal seq
        evs.append((tick, order, seq, msg))
        seq += 1

    for e in timeline:
        k = e["kind"]
        t0_tick = sec(e["t0"], "t0")
        t1_tick = sec(e.get("t1", e["t0"]), "t1")
        max_end_tick = max(max_end_tick, t0_tick, t1_tick)

        if k == "cc":
            ctrl = CC_NUMBERS[e["name"]]
            val = _clamp_midi(e["value"], 0, 127)
            push(t0_tick, 0, mido.Message("control_change", channel=0, control=ctrl, value=val))
        elif k in ("say", "sing"):
            is_sing = (k == "sing") or bool(e.get("sing"))
            if is_sing:
                if "note" in e:
                    note = _clamp_midi(e["note"], 0, 127)
                else:
                    note = _clamp_midi(60.0 + _require_finite_num("pitch", e.get("pitch", 0.0)), 0, 127)
                beats = max(0.05, _require_finite_num("beats", e.get("beats", 1.0)))
                bpm = max(20.0, _require_finite_num("bpm", e.get("bpm", 104.0)))
                push(
                    t0_tick,
                    1,
                    mido.MetaMessage("marker", text=_latin1(f"SING note={note} beats={beats:g} bpm={bpm:g}")),
                )
            else:
                note = _clamp_midi(60.0 + _require_finite_num("pitch", e.get("pitch", 0.0)), 0, 127)
            push(t0_tick, 2, mido.MetaMessage("lyrics", text=_latin1(str(e["text"]))))
            push(t0_tick, 3, mido.Message("note_on", channel=0, note=note, velocity=90))
            off_order = 4 if t1_tick <= t0_tick else -1
            push(max(t0_tick, t1_tick), off_order, mido.Message("note_off", channel=0, note=note, velocity=0))
        elif k == "vocal":
            n = VOCAL_NOTES[e["name"]]
            vel = _clamp_midi(e.get("intensity", 90), 1, 127)
            push(t0_tick, 3, mido.Message("note_on", channel=9, note=n, velocity=vel))
            off_order = 4 if t1_tick <= t0_tick else -1
            push(max(t0_tick, t1_tick), off_order, mido.Message("note_off", channel=9, note=n, velocity=0))
        elif k == "rest":
            reason = str(e.get("reason") or "").strip()
            marker_text = f"REST {reason}" if reason else "REST"
            push(t0_tick, 1, mido.MetaMessage("marker", text=_latin1(marker_text)))

    evs.sort(key=lambda x: (x[0], x[1], x[2]))
    mid = mido.MidiFile(type=int(fmt), ticks_per_beat=tpb_i)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo_i, time=0))
    tr.append(mido.MetaMessage("track_name", name="ZOE-VOICE", time=0))
    last = 0
    for tick, _, _, msg in evs:
        tr.append(msg.copy(time=max(0, tick - last)))
        last = max(last, tick)
    tr.append(mido.MetaMessage("end_of_track", time=max(0, max_end_tick - last)))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))
    return str(out_path)


def _group_ticks(mid: mido.MidiFile) -> list[tuple[int, float, list[mido.Message | mido.MetaMessage]]]:
    """Flatten tracks into tick-grouped batches with exact tempo-integrated seconds."""
    tpb = mid.ticks_per_beat
    if tpb <= 0:
        raise ValueError(f"Unsupported non-positive/SMPTE ticks_per_beat: {tpb}")
    tempo = TEMPO
    t_sec = 0.0
    abs_tick = 0
    batches: list[tuple[int, float, list[mido.Message | mido.MetaMessage]]] = []
    cur_msgs: list[mido.Message | mido.MetaMessage] = []
    cur_tick = 0
    cur_sec = 0.0

    for msg in mido.merge_tracks(mid.tracks):
        if msg.time > 0:
            if cur_msgs:
                batches.append((cur_tick, cur_sec, cur_msgs))
                cur_msgs = []
            abs_tick += msg.time
            t_sec += mido.tick2second(msg.time, tpb, tempo)
            cur_tick = abs_tick
            cur_sec = t_sec
        if msg.type == "set_tempo":
            tempo = int(msg.tempo)
            if tempo <= 0:
                raise ValueError(f"Invalid non-positive set_tempo: {tempo}")
        cur_msgs.append(msg)

    if cur_msgs:
        batches.append((cur_tick, cur_sec, cur_msgs))
    return batches


def import_midi(path, gap_rest: float = 0.35) -> list:
    """Read a .mid back into ZoeScore events (lyrics/Sing, CC 20-24, ch10 vocals, REST markers)."""
    try:
        mid = mido.MidiFile(str(path))
    except (ValueError, OSError, EOFError):
        raise
    except Exception as exc:
        raise ValueError(f"Invalid MIDI file {path!r}: {exc}") from exc

    batches = _group_ticks(mid)
    state: dict[str, float] = {k: float(DEFAULT_BASELINE[k]) for k in CONTROLS}
    last_say_state: dict[str, float] = dict(state)
    is_zoe_track = False
    last_kind: str | None = None
    busy_until = 0.0
    pending_rest: tuple[float, str] | None = None
    pending_sings: list[dict] = []
    events: list = []

    def _flush_pending_rest(t_now: float, force: bool = False) -> None:
        nonlocal pending_rest, busy_until, last_kind
        if pending_rest is None:
            return
        t0_r, reason = pending_rest
        if t_now > t0_r or force:
            dur_ms = max(0, int(round((t_now - t0_r) * 1000.0)))
            events.append(Rest(dur_ms, reason))
            pending_rest = None
            busy_until = max(busy_until, t_now)
            last_kind = "rest"

    def _gap_threshold() -> float:
        if is_zoe_track and last_kind == "say":
            return max(float(gap_rest), _expected_pause(last_say_state) + 0.05)
        return float(gap_rest)

    final_t = 0.0
    for _, t, msgs in batches:
        final_t = t

        for msg in msgs:
            if msg.type == "track_name" and msg.name.strip() == "ZOE-VOICE":
                is_zoe_track = True
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                busy_until = max(busy_until, t)

        # If an earlier REST marker has elapsed by this tick, flush it before CCs/events at t.
        if pending_rest is not None and t > pending_rest[0]:
            _flush_pending_rest(t, force=False)

        ccs = [m for m in msgs if m.type == "control_change" and m.control in CC_NAMES]
        markers = [m for m in msgs if m.type == "marker"]
        lyrics_msgs = [m for m in msgs if m.type in ("lyrics", "text") and m.text.strip()]
        ch0_notes = [m for m in msgs if m.type == "note_on" and m.velocity > 0 and m.channel == 0]
        vocal_notes = [
            m for m in msgs
            if m.type == "note_on" and m.velocity > 0 and m.channel == 9 and m.note in NOTE_VOCALS
        ]

        rest_markers: list[str] = []
        for m in markers:
            txt = m.text.strip()
            if txt == "REST":
                rest_markers.append("")
            elif txt.startswith("REST "):
                rest_markers.append(txt[5:].strip())
            else:
                sm = _SING_MARKER_RE.match(txt)
                if sm:
                    try:
                        note_val = max(0, min(127, int(sm.group(1))))
                        beats_val = float(sm.group(2))
                        bpm_val = float(sm.group(3))
                        if math.isfinite(beats_val) and math.isfinite(bpm_val):
                            pending_sings.append({
                                "note": note_val,
                                "beats": max(0.05, beats_val),
                                "bpm": max(20.0, bpm_val),
                                "t": t,
                            })
                    except (ValueError, OverflowError):
                        pass

        # Check implicit inter-event gap only if no explicit REST marker is already active.
        has_sound_start = bool(lyrics_msgs or vocal_notes or rest_markers)
        if has_sound_start and pending_rest is None and events:
            thresh = _gap_threshold()
            if t - busy_until > thresh:
                events.append(Rest(int(round((t - busy_until) * 1000.0))))
                last_kind = "rest"

        for m in ccs:
            name = CC_NAMES[m.control]
            state[name] = float(m.value)
            events.append(CC(name, int(m.value)))

        # Zero/sub-tick REST markers sharing a tick with sound starts precede those sound events.
        if rest_markers and (lyrics_msgs or vocal_notes):
            for reason in rest_markers:
                if pending_rest is not None:
                    _flush_pending_rest(t, force=True)
                events.append(Rest(0, reason))
                busy_until = max(busy_until, t)
                last_kind = "rest"
            rest_markers = []

        pending_sings = [ps for ps in pending_sings if abs(t - ps["t"]) < 1e-4]
        for idx, m in enumerate(lyrics_msgs):
            text = m.text.strip()
            paired_note = ch0_notes[idx].note if idx < len(ch0_notes) else (ch0_notes[0].note if ch0_notes else None)
            if pending_sings:
                ps = pending_sings.pop(0)
                note = int(paired_note) if paired_note is not None else ps["note"]
                events.append(Sing(text=text, note=note, beats=ps["beats"], bpm=ps["bpm"]))
            else:
                ev = Say(text)
                if paired_note is not None:
                    ev.pitch_st = float(int(paired_note) - 60)
                events.append(ev)
            last_kind = "say"
            last_say_state = dict(state)
            busy_until = max(busy_until, t)

        for m in vocal_notes:
            events.append(Vocal(NOTE_VOCALS[m.note], int(m.velocity)))
            last_kind = "vocal"
            busy_until = max(busy_until, t)

        for reason in rest_markers:
            if pending_rest is not None:
                _flush_pending_rest(t, force=True)
            pending_rest = (t, reason)

    if pending_rest is not None:
        _flush_pending_rest(final_t, force=True)

    return events
