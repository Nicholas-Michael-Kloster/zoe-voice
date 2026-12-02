"""zoe-voice command line."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import consent, voices
from .paths import CONSENT_DIR, DEMOS_DIR, SAMPLES_DIR, VOICES_DIR
from .score import CC_NUMBERS, CONTROLS, VOCAL_NOTES, VOCALS, canonical


def _cc_args(items):
    import math
    out = {}
    for it in items:
        for tok in it.replace(",", " ").split():
            if "=" not in tok:
                raise SystemExit(f"error: invalid --cc {tok!r}; expected name=value")
            k, v = tok.split("=", 1)
            k = canonical(k)
            if k not in CONTROLS:
                raise SystemExit(f"error: unknown control {k}; use {', '.join(CONTROLS)}")
            try:
                val = float(v)
            except (ValueError, OverflowError):
                raise SystemExit(f"error: invalid --cc value for {k}: {v!r}") from None
            if not math.isfinite(val):
                raise SystemExit(f"error: non-finite --cc value for {k}: {v!r}")
            out[k] = val
    return out


def _finish(perf, args, title):
    from .tracker import render
    if not getattr(args, "quiet", False):
        print(render(perf.timeline, title, perf.policy, perf.reason))
        if getattr(args, "xray", False) and perf.body_telemetry is not None:
            from . import anatomy
            print(anatomy.render_xray(perf.body_telemetry, getattr(perf.body_telemetry, "genome", None)))
    if getattr(args, "out", None):
        print("wav ->", perf.save(args.out))
    if getattr(args, "midi", None):
        print("mid ->", perf.save_midi(args.midi))
    if getattr(args, "json", False):
        print(json.dumps({**perf.summary(), "wav": getattr(args, "out", None)}))
    if getattr(args, "play", False):
        perf.play()


def cmd_say(a):
    from .engine import Zoe
    try:
        z = Zoe(a.voice, seed=a.seed, auto_vocals=a.auto)
        for k, v in _cc_args(a.cc).items():
            z.mood.set(k, v)
        _finish(z.perform(a.text, auto_vocals=a.auto), a, f"voice={a.voice}")
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, TypeError, FileNotFoundError, OSError, RuntimeError, MemoryError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_react(a):
    from .engine import Zoe
    try:
        z = Zoe(a.voice, seed=a.seed)
        if a.state:
            z.load_state(a.state)
            z.turn = len(z.mood.history)
        perf = z.respond(a.reply, user_text=a.user)
        if a.state:
            z.save_state(a.state)
        _finish(perf, a, f"voice={a.voice}  heard: {', '.join(perf.appraisal.notes) or '-'}")
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, TypeError, FileNotFoundError, OSError, RuntimeError, MemoryError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_voices(a):
    for n, about in voices.list_voices():
        print(f"  {n:22} {about}")


def _maybe_say(spec, a):
    if a.save:
        print("saved ->", voices.save(spec))
    if a.say:
        from .engine import Zoe
        if not a.save:
            voices.save(spec)
        perf = Zoe(spec["name"]).perform(a.say)
        out = a.out or str(DEMOS_DIR / f"{spec['name']}.wav")
        print("wav ->", perf.save(out))
        if a.play:
            perf.play()


def cmd_design(a):
    try:
        spec = voices.design(a.description, a.name)
        print(json.dumps(spec, indent=2))
        _maybe_say(spec, a)
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_blend(a):
    try:
        w = {}
        for p in a.weights:
            if ":" in p:
                k, raw_v = p.split(":", 1)
                w[k] = float(raw_v)
            else:
                w[p] = 1.0
        spec = voices.blend(w, a.name, a.lang)
        print(json.dumps(spec, indent=2))
        _maybe_say(spec, a)
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_breed(a):
    try:
        spec = voices.breed(a.seed, a.gender, a.accent, a.k, a.mutate)
        if a.name:
            spec["name"] = a.name
        print(json.dumps(spec, indent=2))
        _maybe_say(spec, a)
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_midi_export(a):
    from .engine import Zoe
    try:
        text = Path(a.score).read_text() if Path(a.score).is_file() else a.score
        perf = Zoe(a.voice).perform(text)
        print("mid ->", perf.save_midi(a.out))
        if a.wav:
            print("wav ->", perf.save(a.wav))
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, TypeError, FileNotFoundError, OSError, RuntimeError, MemoryError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_midi_render(a):
    import struct
    from .engine import Zoe
    from .midi_io import import_midi
    from .score import to_markup
    try:
        events = import_midi(a.midi)
        print("score:", to_markup(events))
        a.midi = None
        _finish(Zoe(a.voice).perform_events(events), a, f"{Path(a.out or 'midi').name} voice={a.voice}")
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, FileNotFoundError, OSError, RuntimeError, MemoryError, EOFError, struct.error) as exc:
        raise SystemExit(f"error: {exc}") from None


def _consent_doc(filename: str) -> Path:
    src = CONSENT_DIR / filename
    if src.is_file():
        return src
    pkg_src = Path(__file__).resolve().parent.parent / "consent" / filename
    if pkg_src.is_file():
        return pkg_src
    raise SystemExit(f"error: consent document not found: {src}")


def cmd_consent(a):
    try:
        if a.action == "template":
            src = _consent_doc("CONSENT_REQUEST_TEMPLATE.md")
            print(src.read_text())
        elif a.action == "init":
            if not a.speaker or not a.relationship or not a.evidence:
                raise ValueError("--speaker, --relationship, and --evidence are required for consent init")
            folder = Path(a.folder) if a.folder else VOICES_DIR / (a.voice or "actor")
            refs = [tuple(r.split("::", 1)) if "::" in r else (r, "") for r in a.ref]
            print("wrote", consent.init(folder, a.speaker, a.relationship, a.granted_by or a.speaker,
                                        a.scope, a.evidence, refs, a.expires))
        elif a.action == "verify":
            if not a.record:
                raise ValueError("--record is required for consent verify")
            try:
                rec = consent.verify(Path(a.record), a.purpose)
                print(f"OK: {rec['speaker']} ({rec['relationship']}) agreed to {a.purpose}")
            except consent.ConsentError as e:
                raise SystemExit(f"BLOCKED: {e}")
        elif a.action == "revoke":
            if not a.record:
                raise ValueError("--record is required for consent revoke")
            try:
                consent.revoke(Path(a.record))
            except consent.ConsentError as exc:
                if "protected" in str(exc).lower():
                    raise
                raise SystemExit(f"error: {exc}") from None
            print("revoked. Delete any audio or models derived from this voice.")
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, FileNotFoundError, OSError, RuntimeError, TypeError, MemoryError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_record_script(a):
    src = _consent_doc("RECORDING_SCRIPT.md")
    if a.out:
        shutil.copy(src, a.out)
        print("->", a.out)
    else:
        print(src.read_text())


def cmd_record(a):
    """Record your OWN vocal samples (laughs, sighs...) into a consented sample bank."""
    folder = SAMPLES_DIR / a.voice
    folder.mkdir(parents=True, exist_ok=True)
    rec = folder / "consent.json"
    if not rec.exists():
        name = a.speaker or input("Your name (this is a self-consent record for your own voice): ").strip()
        (folder / "statement.txt").write_text(
            f"I, {name}, am recording my own voice and agree to its use as Zoe vocal samples.\n")
        consent.init(folder, name, "self", name, ["vocal_samples"], "statement.txt")
    if a.vocal not in VOCALS:
        raise SystemExit(f"vocal must be one of {VOCALS}")
    if not shutil.which("arecord"):
        raise SystemExit("arecord not found (alsa-utils)")
    n = len(list(folder.glob(f"{a.vocal}_*.wav"))) + 1
    for i in range(a.count):
        out = folder / f"{a.vocal}_{n + i:02d}.wav"
        input(f"[{i + 1}/{a.count}] Press Enter, then {a.vocal} for up to {a.seconds}s...")
        subprocess.run(["arecord", "-q", "-f", "S16_LE", "-r", "24000", "-c", "1", "-d", str(a.seconds), str(out)])
        print("  saved", out)


def cmd_repl(a):
    from .engine import Zoe
    from .tracker import render
    z = Zoe(a.voice, seed=a.seed)
    pending = None
    print(__doc_repl__)
    while True:
        try:
            line = input("zoe-voice> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line.startswith(">"):
            pending = line[1:].strip()
            ap = z.hear(pending)
            pol, why = z.mood.policy()
            print(f"  heard: {', '.join(ap.notes) or '-'}  policy: {pol}  {why}")
            print("  " + "  ".join(f"{k[:3].upper()}={int(v)}" for k, v in z.mood.state.items()))
            pending = None  # already heard
            continue
        if line.startswith("/"):
            cmd, *rest = line[1:].split()
            if cmd in ("q", "quit", "exit"):
                return
            if cmd == "mood":
                print("  " + "  ".join(f"{k}={int(v)}" for k, v in z.mood.state.items()), f"strikes={z.mood.strikes}")
            elif cmd == "cc":
                try:
                    for k, v in _cc_args(rest).items():
                        z.mood.set(k, v)
                except SystemExit as e:
                    print(" ", e)
            elif cmd == "voice" and rest:
                z = Zoe(rest[0], seed=a.seed)
            elif cmd in VOCALS:
                perf = z.perform(f"[{cmd} {rest[0] if rest else 90}]")
                perf.play()
            elif cmd == "save" and rest and hasattr(z, "_last"):
                print("  ->", z._last.save(rest[0]))
            else:
                print("  ?", line)
            continue
        perf = z.respond(line) if pending is None else z.respond(line, pending)
        z._last = perf
        print(render(perf.timeline, f"voice={z.spec['name']}", perf.policy, perf.reason))
        if not a.mute:
            perf.play()


__doc_repl__ = """ZOE-VOICE REPL
  > text           what the HUMAN says (Zoe appraises it, mood moves)
  text             what ZOE says (rendered with her current mood; markup tags allowed)
  /cc exc=110 ...  set controllers     /mood   show mood
  /laugh [vel]     trigger a vocal      /voice NAME   switch voice
  /save out.wav    save last line       /quit
"""


def cmd_live(a):
    """Play Zoe's controllers from a MIDI controller: CC20-24 = mood knobs,
    channel-10 pads = vocals, any other note = speak the next line from --lines."""
    try:
        names = mido_names()
    except Exception as e:
        raise SystemExit(f"live MIDI needs python-rtmidi: {e}")
    from .engine import Zoe
    import mido
    z = Zoe(a.voice)
    lines = Path(a.lines).read_text().splitlines() if a.lines else ["Hello there."]
    li = 0
    port = a.port or (names[0] if names else None)
    if not port:
        raise SystemExit("no MIDI input ports found")
    print(f"listening on {port} (Ctrl-C to stop). CC{list(CC_NUMBERS.values())} = {list(CC_NUMBERS)}; "
          f"pads {VOCAL_NOTES}")
    inv = {v: k for k, v in CC_NUMBERS.items()}
    pads = {v: k for k, v in VOCAL_NOTES.items()}
    with mido.open_input(port) as inp:
        for msg in inp:
            if msg.type == "control_change" and msg.control in inv:
                z.mood.set(inv[msg.control], msg.value)
                print(f"  {inv[msg.control]}={msg.value}")
            elif msg.type == "note_on" and msg.velocity:
                if msg.note in pads:
                    z.perform(f"[{pads[msg.note]} {msg.velocity}]").play()
                else:
                    z.respond(lines[li % len(lines)]).play()
                    li += 1


def mido_names():
    import mido
    return mido.get_input_names()


def cmd_audition(a):
    from . import anatomy, audition, native
    try:
        if a.action == "new":
            d = audition.new(a.n, a.seed, a.lock, a.line or audition.LINE, a.moods, a.session, a.zoo, a.wild, a.engine)
            _show_round(d)
        elif a.action == "evolve":
            if not a.pick:
                raise SystemExit("error: --pick which candidates you liked, e.g. --pick 3 5")
            _show_round(audition.evolve(a.session, a.pick, a.n, a.amount))
        elif a.action == "keep":
            if not (a.pick and a.name):
                raise SystemExit("error: usage: zoe-voice audition keep --pick 4 --name zoe-v1 [--round N]")
            p = audition.keep(a.session, a.pick[0], a.name, a.round)
            print(f"saved -> {p}\nuse it: zoe-voice say \"[excitement=110] It's me!\" -v {a.name} --play")
        elif a.action == "play":
            d = audition._session(a.session)
            rnd = a.round or json.loads((d / "session.json").read_text())["rounds"]
            for w in sorted((d / f"round_{rnd:02d}").glob("cand_??.wav")):
                if a.pick and audition._idx(w.stem) not in [audition._idx(p) for p in a.pick]:
                    continue
                print("  >", w.stem)
                subprocess.run(["aplay", "-q", str(w)])
        elif a.action == "ask-zoe":
            print(audition.ask_zoe(a.session, a.round, a.url))
        elif a.action == "animals":
            pool = anatomy.BODY_ANIMALS if a.engine == "body" else native.ANIMALS
            for k, (g, blurb) in pool.items():
                print(f"  {k:10} {blurb}")
        elif a.action == "genes":
            pool = anatomy.ALL_BODY_GENES if a.engine == "body" else native.ALL_GENES
            for k, (lo, hi, d, what) in pool.items():
                print(f"  {k:16} {lo:>8g} .. {hi:<8g} default={d:<8g} {what}")
            print("  rhotic, cot_caught_merger   accent toggles")
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, IndexError, FileNotFoundError, OSError, RuntimeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_body(a):
    """Direct access to Zoe's physical vocal anatomy (lungs, folds, vocal tract, nose)."""
    from . import anatomy
    from .engine import Zoe
    try:
        if a.vowels:
            print("Cardinal vowel acoustic resonances from Zoe's 44-segment physical vocal tract:")
            for sym in ("IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH", "AX", "ER"):
                fm = anatomy.measure_formants(anatomy.tract_shape(*anatomy.VOWEL_POSTURES[sym]))
                print(f"  {sym:3s}  F1={fm[0]:5.0f} Hz   F2={fm[1]:5.0f} Hz" + (f"   F3={fm[2]:5.0f} Hz" if len(fm) > 2 else ""))
            text = "beet, bit, bet, bat, father, caught, book, boot, bird."
        elif a.breathe:
            text = ("When my voice comes from real simulated lungs and vocal folds, air runs down as I speak, "
                    "and whenever my reserve gets low I naturally pause to inhale and fill my lungs back up "
                    "before finishing the sentence.")
        elif a.vocals:
            text = "[breath 80] [hmm 90] [chuckle 85] [sigh 90] [gasp 95] [laugh 100]"
        else:
            text = a.text or "Hello Nicholas, I am Zoe. I have lungs, vocal folds, a throat, and a nose."

        z = Zoe(a.voice, seed=a.seed)
        for k, v in _cc_args(a.cc).items():
            z.mood.set(k, v)
        perf = z.perform(text)
        a.xray = True
        _finish(perf, a, f"body voice={a.voice}")
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, TypeError, FileNotFoundError, OSError, RuntimeError, MemoryError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from None


def _show_round(d):
    print((d / "SHEET.md").read_text())
    print(f"wavs: {d}\nnext: zoe-voice audition play | evolve --pick 2 5 | keep --pick 5 --name zoe-v1 | ask-zoe")


def cmd_vocode(a):
    """Zoe speaks through an animal recording (talk box)."""
    import soundfile as sf
    from .dsp import MAX_VOCODE_BANDS, SR, resample, vocode
    from .engine import Zoe
    try:
        if a.bands < 1 or a.bands > MAX_VOCODE_BANDS:
            raise ValueError(f"bands must be in 1..{MAX_VOCODE_BANDS}, got {a.bands}")
        perf = Zoe(a.voice).perform(a.text)
        car, sr = sf.read(a.carrier, dtype="float32", always_2d=True)
        y = vocode(perf.audio, resample(car.mean(axis=1), sr, SR), SR, a.bands, dry=a.dry)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        sf.write(a.out, y, SR)
        print("wav ->", a.out)
        if a.play:
            subprocess.run(["aplay", "-q", a.out])
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, TypeError, FileNotFoundError, OSError, RuntimeError, MemoryError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_demo(a):
    from .demo import run
    run(a.out, a.play)


def cmd_studio(a):
    from .studio import main as studio_main
    argv = ["--host", str(a.host), "--port", str(a.port)]
    if a.state_dir:
        argv.extend(["--state-dir", str(a.state_dir)])
    if a.no_browser:
        argv.append("--no-browser")
    try:
        rc = studio_main(argv)
    except (ValueError, OverflowError, OSError, KeyError) as exc:
        raise SystemExit(f"error: {exc}") from None
    if rc:
        raise SystemExit(rc)


def cmd_mcp(a):
    from .mcp_server import main as mcp_main
    extra = list(getattr(a, "extra", None) or [])
    if extra and extra[0] == "--":
        extra = extra[1:]
    if getattr(a, "voice", None):
        extra = ["--voice", str(a.voice), *extra]
    try:
        rc = mcp_main(extra)
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"error: {exc}") from None
    if rc:
        raise SystemExit(rc)


def cmd_sing(a):
    import math
    import struct
    import numpy as np
    import soundfile as sf
    from . import midi_io, singing

    song_val = a.song if a.song is not None else (a.song_opt or "zoe")
    if a.bpm is not None:
        if not math.isfinite(a.bpm) or a.bpm < 20.0 or a.bpm > 1000.0:
            raise SystemExit("error: --bpm must be a finite number between 20.0 and 1000.0")
    raw_v = str(a.voice or "zoe-native").strip()
    low_v = raw_v.lower()
    if low_v in ("native", "zoe-native"):
        voice_key = "zoe-native"
    elif low_v in ("anatomy", "body", "zoe-body"):
        voice_key = "zoe-body"
    elif low_v.startswith("animal:"):
        voice_key = "animal:" + raw_v[7:]
    elif low_v.startswith("body-animal:"):
        voice_key = "body-animal:" + raw_v[12:]
    else:
        voice_key = raw_v
    try:
        spec = voices.load(voice_key)
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    backend = spec.get("backend")
    if backend not in ("native", "anatomy"):
        raise SystemExit(
            f"error: voice {raw_v!r} uses backend {backend!r}, which does not support singing (use a native or anatomy voice)"
        )
    genome = spec.get("genome")
    try:
        res = singing.sing_song(
            song_or_lyrics=song_val,
            backend=backend,
            genome=genome,
            bpm=a.bpm,
            spatial_3d=not a.no_spatial,
            harmony=bool(a.harmony),
            seed=a.seed,
        )
        out_audio = res["stereo"] if not a.no_spatial else res["audio"]
        choral_info = None
        if a.harmony:
            choral_res = singing.synthesize_choral(
                phrase=song_val,
                chord=a.chord,
                sr=res["sr"],
                seed=a.seed,
            )
            choral_info = choral_res
            bed = choral_res["audio"].astype(np.float64)
            if out_audio.ndim == 1:
                bed = bed.mean(axis=1)
            n_target = len(out_audio)
            if len(bed) > 0 and n_target > 0:
                if len(bed) < n_target:
                    reps = (n_target + len(bed) - 1) // len(bed)
                    if out_audio.ndim == 2:
                        bed = np.tile(bed, (reps, 1))[:n_target]
                    else:
                        bed = np.tile(bed, reps)[:n_target]
                else:
                    bed = bed[:n_target]
                fade_n = min(n_target, max(16, int(0.12 * res["sr"])))
                ramp_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float64)
                if out_audio.ndim == 2:
                    bed[-fade_n:] *= ramp_out[:, None]
                else:
                    bed[-fade_n:] *= ramp_out
                mixed = out_audio.astype(np.float64) + 0.25 * bed
                pk = max(float(np.max(np.abs(mixed))), 1e-6)
                if pk > 0.90:
                    mixed = mixed * (0.90 / pk)
                out_audio = mixed.astype(np.float32)

        if a.out:
            out_p = Path(a.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), out_audio, res["sr"])
            if not a.quiet and not a.json:
                print("wav ->", str(out_p))
        if a.midi:
            from .mood import DEFAULT_BASELINE
            bpm = max(20.0, float(res["bpm"]))
            tl = [
                {
                    "kind": "sing",
                    "t0": max(0.0, float(ev.get("start_sec", 0.0))),
                    "t1": max(0.0, float(ev.get("start_sec", 0.0))) + max(0.05, float(ev.get("duration_sec", 0.25))),
                    "text": str(ev.get("lyric", "la")).strip() or "la",
                    "note": int(max(0, min(127, int(ev.get("midi_note", 64))))),
                    "pitch": float(int(ev.get("midi_note", 64)) - 60),
                    "sing": True,
                    "beats": max(0.05, float(ev.get("duration_sec", 0.25)) * bpm / 60.0),
                    "bpm": bpm,
                    "state": dict(DEFAULT_BASELINE),
                }
                for ev in res["midi_notes"]
            ]
            mid_out = midi_io.export(tl, a.midi, fmt=1, tpb=480)
            if not a.quiet and not a.json:
                print("mid ->", mid_out)
        if a.json:
            payload = {
                "song_id": res["song_id"],
                "title": res["title"],
                "bpm": res["bpm"],
                "backend": res["backend"],
                "sr": res["sr"],
                "duration_s": round(len(res["audio"]) / float(res["sr"]), 4),
                "cymatics_preview": res["cymatics_preview"],
                "wav": a.out,
                "midi": a.midi,
            }
            if choral_info is not None:
                payload["harmony"] = True
                payload["chord"] = choral_info["chord"]
                payload["kloster_h2"] = choral_info["kloster_h2"]
            print(json.dumps(payload))
        elif not a.quiet:
            print(f"sing={res['song_id']} ({res['bpm']:.0f} bpm, {len(res['midi_notes'])} notes, backend={res['backend']})")
        if a.play and a.out:
            subprocess.run(["aplay", "-q", str(a.out)], check=False)
    except consent.ConsentError:
        raise
    except (ValueError, KeyError, FileNotFoundError, OSError, RuntimeError, MemoryError, ZeroDivisionError, struct.error) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_cymatics(a):
    import math
    from . import _phonetics, cymatics
    ph = (a.phoneme if a.phoneme is not None else (a.phoneme_opt or "IY")).strip().upper()
    if ph not in _phonetics.PHONEME_INVENTORY:
        raise SystemExit(f"error: unknown phoneme {ph!r}")
    if not math.isfinite(a.f0) or a.f0 <= 0:
        raise SystemExit("error: --f0 must be a positive finite number")
    if a.grid_size <= 0 or a.grid_size > cymatics.MAX_CYMATICS_GRID_SIZE:
        raise SystemExit(f"error: --grid-size must be between 1 and {cymatics.MAX_CYMATICS_GRID_SIZE}")
    if a.gem and (a.grid_size < 16 or a.grid_size % 16 != 0):
        raise SystemExit("error: --grid-size must be a positive multiple of 16 when --gem is set")
    try:
        cy = cymatics.render_phoneme_cymatics(ph, f0_hz=a.f0, grid_size=a.grid_size)
        payload = {
            "contract": cymatics.CYMATICS_CONTRACT,
            "phoneme": cy["phoneme"],
            "ipa": cy["ipa"],
            "f0_hz": cy["f0_hz"],
            "modes": list(cy["modes"]),
            "grid_size": cy["grid_size"],
            "kloster_a_tau": cy["kloster_a_tau"],
            "kloster_fill_fraction": cy["kloster_fill_fraction"],
            "kloster_h2": cy["kloster_h2"],
            "plate": cy["plate"].round(4).tolist(),
        }
        if a.gem:
            payload["gem_raster"] = cymatics.encode_gem_3bitplane_raster(cy["plate"])
        if a.json:
            rendered = json.dumps(payload)
        else:
            plate = cy["plate"]
            step = max(1, plate.shape[0] // 16)
            ramp = " .:-=+*#%@"
            lines = [
                f"Cymatics {cy['phoneme']} /{cy['ipa']}/ f0={cy['f0_hz']:.1f}Hz modes={cy['modes']} "
                f"A_tau={cy['kloster_a_tau']} H2={cy['kloster_h2']:.4f}"
            ]
            for row in plate[::step]:
                lines.append("".join(ramp[min(len(ramp) - 1, int(v * (len(ramp) - 1)))] for v in row[::step]))
            rendered = "\n".join(lines)
        if a.out:
            out_p = Path(a.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered + "\n", encoding="utf-8")
            print("cymatics ->", str(out_p))
        else:
            print(rendered)
    except (ValueError, KeyError, FileNotFoundError, OSError, RuntimeError, MemoryError, ZeroDivisionError) as exc:
        raise SystemExit(f"error: {exc}") from None


def cmd_atari_midi(a):
    import struct
    from . import atari_midi
    try:
        if a.atari_action == "ports":
            ports = atari_midi.list_midi_ports()
            if a.json:
                print(json.dumps({"ports": ports}))
            else:
                for p in ports:
                    print(" ", p)
                if not ports:
                    print("(no MIDI ports found)")
            return

        if a.atari_action == "hatari":
            info = atari_midi.hatari_launch_command(
                rom_path=a.rom,
                midi_in=a.midi_in,
                midi_out=a.midi_out,
            )
            if a.json:
                print(json.dumps(info, indent=2))
            else:
                print(f"hatari_found={info['hatari_found']} rom_exists={info['rom_exists']}")
                print(info["command"])
            return

        if a.atari_action == "groove":
            res = atari_midi.build_zoe_groove_midi(
                a.out,
                bars=a.bars,
                bpm=a.bpm,
                tpb=a.tpb,
                transpose=a.transpose,
                seed=a.seed,
            )
            if a.wav:
                import soundfile as sf
                audio, sr = atari_midi.preview_midi_psg(res["out_path"])
                wav_p = Path(a.wav)
                wav_p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(wav_p), audio, sr)
                res["wav_out"] = str(wav_p)
                if a.play:
                    subprocess.run(["aplay", "-q", str(wav_p)], check=False)
            if a.json:
                print(json.dumps(res, indent=2))
            else:
                acia = res["acia"]
                print(
                    f"groove -> {res['out_path']} (bars={res['bars']} bpm={res['bpm']} "
                    f"events={res['event_count']} acia_peak_lag={acia['peak_lag_ms']}ms)"
                )
                if a.wav:
                    print("psg wav ->", res["wav_out"])
            return

        src = a.in_opt if getattr(a, "in_opt", None) else getattr(a, "path", None)
        if not src:
            raise SystemExit("error: missing input MIDI path (pass positional path or --in)")
        if not Path(src).is_file():
            raise SystemExit(f"error: MIDI file not found: {src}")

        if a.atari_action == "inspect":
            info = atari_midi.inspect_midi(src)
            print(json.dumps(info, indent=2))
        elif a.atari_action == "acia":
            info = atari_midi.simulate_acia_timing(src)
            if a.json:
                print(json.dumps(info, indent=2))
            else:
                print(
                    f"ACIA {info['acia_baud']} baud ({info['byte_us']}us/byte): "
                    f"msgs={info['message_count']} bytes={info['wire_bytes']} "
                    f"peak_lag={info['peak_lag_ms']}ms bw={info['bandwidth_pct']}%"
                )
                for w in info["warnings"]:
                    print("  warning:", w)
        elif a.atari_action == "convert":
            if not (1 <= int(a.tpb) <= 32767):
                raise SystemExit("error: --tpb must be between 1 and 32767")
            res = atari_midi.convert_to_atari_type0(
                src,
                a.out,
                tpb=a.tpb,
                flatten_tempo=not a.no_flatten_tempo,
                trim_cc=not a.no_trim_cc,
                remove_sustain=bool(a.remove_sustain),
            )
            if a.json:
                print(json.dumps(res, indent=2))
            else:
                print(f"atari-midi -> {res['out_path']} (fmt=0 tpb={res['tpb']} bpm={res['bpm']})")
        elif a.atari_action in ("preview", "psg-preview"):
            import soundfile as sf
            if int(a.sr) <= 0:
                raise SystemExit("error: --sr must be positive")
            audio, sr = atari_midi.preview_midi_psg(src, sr=a.sr)
            out_p = Path(a.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), audio, sr)
            if a.json:
                print(json.dumps({"out": str(out_p), "sr": sr, "duration_s": round(len(audio) / float(sr), 4)}))
            else:
                print("wav ->", str(out_p))
            if a.play:
                subprocess.run(["aplay", "-q", str(out_p)], check=False)
    except (ValueError, FileNotFoundError, OSError, ZeroDivisionError, struct.error, KeyError, EOFError) as exc:
        raise SystemExit(f"error: {exc}") from None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="zoe-voice", description="Expressive, MIDI-style voice engine for Zoe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, out=True):
        p.add_argument("-v", "--voice", default="zoe")
        p.add_argument("--seed", type=int, default=0)
        if out:
            p.add_argument("-o", "--out")
            p.add_argument("--midi")
            p.add_argument("--play", action="store_true")
            p.add_argument("-q", "--quiet", action="store_true")
            p.add_argument("--json", action="store_true")
            p.add_argument("--xray", action="store_true", help="print physical anatomy cross-section (zoe-body)")

    p = sub.add_parser("say", help="perform ZoeScore markup")
    p.add_argument("text"); common(p)
    p.add_argument("--cc", action="append", default=[], help="e.g. --cc excitement=110,warmth=90")
    p.add_argument("--auto", action="store_true", help="add mood-driven breaths/laughs/sighs")
    p.set_defaults(fn=cmd_say)

    p = sub.add_parser("react", help="hear the human, then speak a reply with the resulting mood")
    p.add_argument("--user", required=True); p.add_argument("--reply", required=True); common(p)
    p.add_argument("--state", help="JSON file that persists Zoe's mood between calls")
    p.set_defaults(fn=cmd_react)

    sub.add_parser("voices", help="list voices").set_defaults(fn=cmd_voices)

    for name, fn, helptext in (("design", cmd_design, "design a voice from a text description"),
                               ("blend", cmd_blend, "blend stock voices, e.g. bf_emma:0.6 af_heart:0.4"),
                               ("breed", cmd_breed, "randomly breed a new voice from the stock pool")):
        p = sub.add_parser(name, help=helptext)
        if name == "design":
            p.add_argument("description")
        if name == "blend":
            p.add_argument("weights", nargs="+"); p.add_argument("--lang")
        if name == "breed":
            p.add_argument("--seed", type=int, default=0); p.add_argument("--gender", default="f", choices="fm")
            p.add_argument("--accent", choices=["us", "uk"]); p.add_argument("-k", type=int, default=3)
            p.add_argument("--mutate", type=float, default=0.0)
        p.add_argument("--name"); p.add_argument("--save", action="store_true")
        p.add_argument("--say"); p.add_argument("-o", "--out"); p.add_argument("--play", action="store_true")
        p.set_defaults(fn=fn)

    p = sub.add_parser("midi-export", help="render a score and export its timeline as .mid")
    p.add_argument("score", help="markup text or a file"); p.add_argument("-o", "--out", required=True)
    p.add_argument("-v", "--voice", default="zoe"); p.add_argument("--wav")
    p.set_defaults(fn=cmd_midi_export)

    p = sub.add_parser("midi-render", help="render a .mid (lyrics + CC20-24 + ch10 vocals) to audio")
    p.add_argument("midi"); common(p)
    p.set_defaults(fn=cmd_midi_render)

    p = sub.add_parser("consent", help="consent records for reference voices and sample banks")
    p.add_argument("action", choices=["template", "init", "verify", "revoke"])
    p.add_argument("--voice", default=None); p.add_argument("--folder")
    p.add_argument("--speaker"); p.add_argument("--relationship", choices=consent.RELATIONSHIPS)
    p.add_argument("--granted-by"); p.add_argument("--scope", nargs="+", default=["tts_clone"])
    p.add_argument("--evidence"); p.add_argument("--ref", action="append", default=[],
                                                help="reference wav path relative to folder, optionally ::transcript")
    p.add_argument("--expires"); p.add_argument("--record"); p.add_argument("--purpose", default="tts_clone")
    p.set_defaults(fn=cmd_consent)

    p = sub.add_parser("record-script", help="print the recording script for a voice actor / yourself")
    p.add_argument("-o", "--out"); p.set_defaults(fn=cmd_record_script)

    p = sub.add_parser("record", help="record your own vocal samples (laugh, sigh...) into a sample bank")
    p.add_argument("vocal"); p.add_argument("--voice", default="zoe"); p.add_argument("--count", type=int, default=3)
    p.add_argument("--seconds", type=int, default=3); p.add_argument("--speaker")
    p.set_defaults(fn=cmd_record)

    p = sub.add_parser("repl", help="interactive session"); common(p, out=False)
    p.add_argument("--mute", action="store_true"); p.set_defaults(fn=cmd_repl)

    p = sub.add_parser("live", help="drive Zoe from a hardware MIDI controller")
    p.add_argument("-v", "--voice", default="zoe"); p.add_argument("--port"); p.add_argument("--lines")
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("audition", help="randomize / evolve / pick Zoe's native or physical anatomy voice")
    p.add_argument("action", choices=["new", "evolve", "keep", "play", "ask-zoe", "genes", "animals"])
    p.add_argument("--engine", default="native", choices=["native", "body"],
                   help="'native' (formant synth) or 'body' (physical lungs + folds + vocal tract)")
    p.add_argument("--zoo", nargs="*", help="audition animal presets (none listed = all), pure + crossed with Zoe")
    p.add_argument("--wild", action="store_true", help="random rolls also flip the animal genes")
    p.add_argument("--session"); p.add_argument("-n", type=int, default=8); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lock", nargs="*", default=[], help="genes to keep at Zoe's default value, e.g. fold_pitch_hz rhotic")
    p.add_argument("--pick", nargs="*", default=[]); p.add_argument("--amount", type=float, default=0.3)
    p.add_argument("--name"); p.add_argument("--round", type=int); p.add_argument("--line")
    p.add_argument("--moods", action="store_true", help="also render excited + bored takes")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.set_defaults(fn=cmd_audition)

    p = sub.add_parser("body", help="speak with Zoe's physical vocal anatomy + ASCII throat/lung X-ray")
    p.add_argument("text", nargs="?")
    p.add_argument("-v", "--voice", default="zoe-body")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cc", action="append", default=[])
    p.add_argument("--vowels", action="store_true", help="measure & speak cardinal vowel triangle")
    p.add_argument("--breathe", action="store_true", help="long sentence demonstrating automatic inhales")
    p.add_argument("--vocals", action="store_true", help="body-made breath, hmm, chuckle, sigh, gasp, laugh")
    p.add_argument("-o", "--out"); p.add_argument("--midi"); p.add_argument("--play", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true"); p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_body)

    p = sub.add_parser("vocode", help="Zoe talks through an animal (or any) recording, talk-box style")
    p.add_argument("text"); p.add_argument("--carrier", required=True, help="wav/flac/ogg of the animal sound")
    p.add_argument("-v", "--voice", default="zoe-native"); p.add_argument("-o", "--out", default="demos/vocoded.wav")
    p.add_argument("--bands", type=int, default=28); p.add_argument("--dry", type=float, default=0.12)
    p.add_argument("--play", action="store_true"); p.set_defaults(fn=cmd_vocode)

    p = sub.add_parser("demo", help="render the demo gallery")
    p.add_argument("--out", default=str(DEMOS_DIR)); p.add_argument("--play", action="store_true")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("studio", help="launch the local zoe-voice interactive Web Studio")
    p.add_argument("--host", default="127.0.0.1", help="loopback host (127.0.0.1, localhost, ::1)")
    p.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    p.add_argument("--state-dir", default=None, help="directory for persisted studio state")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser automatically")
    p.set_defaults(fn=cmd_studio)

    p = sub.add_parser("mcp", help="run the stdio JSON-RPC 2.0 MCP server for Zoe's stack")
    p.add_argument("--voice", default=None, help="Default session voice preset (e.g. zoe-native, zoe-body)")
    p.add_argument("extra", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_mcp)

    p = sub.add_parser("sing", help="sing a built-in song ('zoe', 'daisy', 'vowels') or custom lyrics")
    p.add_argument("song", nargs="?", default=None, help="song id ('zoe', 'daisy', 'vowels') or custom lyrics")
    p.add_argument("--song", dest="song_opt", default=None, help="song id or lyrics (alternative to positional)")
    p.add_argument("-v", "--voice", default="zoe-native", help="singing voice ('zoe-native' or 'zoe-body')")
    p.add_argument("--bpm", type=float, default=None)
    p.add_argument("--no-spatial", "--no-spatial-3d", dest="no_spatial", action="store_true",
                   help="disable Woodworth 3D binaural spatialization")
    p.add_argument("--harmony", "--choral", dest="harmony", action="store_true", help="add harmony bed")
    p.add_argument("--chord", default="Cmaj7", help="chord for choral harmony")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--out", help="output WAV path")
    p.add_argument("--midi", help="output Standard MIDI path")
    p.add_argument("--play", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_sing)

    p = sub.add_parser("cymatics", help="render Chladni sand plate, Kloster A_tau/H_2, and GEM 3-bitplane cymatics")
    p.add_argument("phoneme", nargs="?", default=None, help="phoneme symbol (e.g. IY, AA, UW)")
    p.add_argument("--phoneme", dest="phoneme_opt", default="IY", help="phoneme symbol")
    p.add_argument("--f0", type=float, default=232.0, help="fundamental frequency in Hz")
    p.add_argument("--grid-size", type=int, default=64, help="Chladni grid size (multiple of 16 for --gem)")
    p.add_argument("--gem", action="store_true", help="include GEM 3-bitplane VDI raster encoding")
    p.add_argument("--json", action="store_true", help="emit JSON output")
    p.add_argument("-o", "--out", help="write output to file")
    p.set_defaults(fn=cmd_cymatics)

    p = sub.add_parser(
        "atari-midi",
        help="Atari ST / Cubase Standard MIDI workflows (convert, inspect, acia, groove, preview, hatari, ports)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Subcommands & flags:\n"
            "  convert --in IN.mid --out OUT.mid --tpb 192\n"
            "  inspect IN.mid\n"
            "  acia IN.mid\n"
            "  groove --out GROOVE.mid --bars 2 --bpm 118 --wav PSG.wav\n"
            "  preview IN.mid --out PSG.wav\n"
            "  hatari\n"
            "  ports"
        ),
    )
    asub = p.add_subparsers(dest="atari_action", required=True)

    pc = asub.add_parser("convert", help="convert SMF Type 0/1 to Atari ST SMF Type 0")
    pc.add_argument("path", nargs="?", help="input .mid path")
    pc.add_argument("--in", dest="in_opt", help="input .mid path")
    pc.add_argument("-o", "--out", required=True, help="output Atari Type 0 .mid path")
    pc.add_argument("--tpb", type=int, default=192, help="target PPQN (96, 192, 480)")
    pc.add_argument("--no-flatten-tempo", action="store_true", help="disable ONETEMPO flattening")
    pc.add_argument("--no-trim-cc", action="store_true", help="disable CTL_TRIM CC thinning")
    pc.add_argument("--remove-sustain", action="store_true", help="enable REMV_SUS CC 64 removal")
    pc.add_argument("--json", action="store_true")
    pc.set_defaults(fn=cmd_atari_midi)

    pi = asub.add_parser("inspect", help="inspect SMF format, PPQN, tracks, CCs, vocals & Atari warnings")
    pi.add_argument("path", nargs="?", help="input .mid path")
    pi.add_argument("--in", dest="in_opt", help="input .mid path")
    pi.add_argument("--json", action="store_true")
    pi.set_defaults(fn=cmd_atari_midi)

    pa = asub.add_parser("acia", help="simulate Atari ST MC6850 ACIA 31.25 kbaud wire timing & burst lag")
    pa.add_argument("path", nargs="?", help="input .mid path")
    pa.add_argument("--in", dest="in_opt", help="input .mid path")
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(fn=cmd_atari_midi)

    pg = asub.add_parser("groove", help="generate a polyrhythmic Atari ST GROOVE.PRG-style SMF Type 0 file")
    pg.add_argument("-o", "--out", required=True, help="output groove .mid path")
    pg.add_argument("--bars", type=int, default=2, help="number of 16-step bars (default 2)")
    pg.add_argument("--bpm", type=float, default=118.0, help="tempo in BPM (default 118)")
    pg.add_argument("--tpb", type=int, default=192, help="Atari PPQN (96, 192, 480)")
    pg.add_argument("--transpose", type=int, default=0, help="melody semitone transpose")
    pg.add_argument("--seed", type=int, default=1989)
    pg.add_argument("--wav", help="optional YM2149 PSG audio preview WAV path")
    pg.add_argument("--play", action="store_true")
    pg.add_argument("--json", action="store_true")
    pg.set_defaults(fn=cmd_atari_midi)

    pp = asub.add_parser("preview", aliases=["psg-preview"], help="render Atari YM2149 PSG audio preview of a .mid")
    pp.add_argument("path", nargs="?", help="input .mid path")
    pp.add_argument("--in", dest="in_opt", help="input .mid path")
    pp.add_argument("-o", "--out", required=True, help="output WAV path")
    pp.add_argument("--sr", type=int, default=24000)
    pp.add_argument("--play", action="store_true")
    pp.add_argument("--json", action="store_true")
    pp.set_defaults(fn=cmd_atari_midi)

    ph = asub.add_parser("hatari", help="print read-only Hatari + EmuTOS ALSA-MIDI launch command")
    ph.add_argument("--rom", help="optional path to EmuTOS .img")
    ph.add_argument("--midi-in", help="optional ALSA MIDI-IN device")
    ph.add_argument("--midi-out", help="optional ALSA MIDI-OUT device")
    ph.add_argument("--json", action="store_true")
    ph.set_defaults(fn=cmd_atari_midi)

    pports = asub.add_parser("ports", help="list available ALSA/rtmidi MIDI ports")
    pports.add_argument("--json", action="store_true")
    pports.set_defaults(fn=cmd_atari_midi)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except consent.ConsentError as e:
        raise SystemExit(f"BLOCKED (consent): {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
