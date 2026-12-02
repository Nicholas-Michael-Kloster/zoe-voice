"""The sequencer: renders a ZoeScore with a voice, and the Zoe orchestrator
that hears the human, updates mood, picks a policy and performs the reply."""
from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import voices
from .dsp import SR, concat, eq, fade, gain, limit, normalize, silence
from .mood import DEFAULT_INTERESTS, Appraisal, Mood
from .paths import SAMPLES_DIR, resolve_contained_subdir
from .prosody import decorate, params
from .score import CC, CONTROLS, Rest, Say, Sing, Vocal, parse, split_sentences
from .vocalizer import VocalBank


class Renderer:
    def __init__(self, spec: dict):
        self.spec = spec
        self._backend = None
        raw_samples = spec["samples"] if "samples" in spec else spec["name"].replace(":", "_")
        sample_dir = resolve_contained_subdir(SAMPLES_DIR, raw_samples, "samples directory")
        self.bank = VocalBank(sample_dir)

    @property
    def backend(self):
        if self._backend is None:
            self._backend = voices.make_backend(self.spec)
        return self._backend

    def render(self, events: list, state: dict, seed: int = 0) -> tuple[np.ndarray, list[dict]]:
        st = {k: float(state[k]) for k in CONTROLS}
        rng = np.random.default_rng(seed)
        chunks, tl, t = [], [], 0.0
        for k in CONTROLS:
            tl.append(dict(t0=0.0, t1=0.0, kind="cc", name=k, value=int(round(st[k])), state=dict(st), init=True))

        def push(x, **info):
            nonlocal t
            d = len(x) / SR
            tl.append(dict(t0=t, t1=t + d, state=dict(st), **info))
            chunks.append(x)
            t += d

        if hasattr(self.backend, "reset_body"):
            self.backend.reset_body()
        if hasattr(self.backend, "last_telemetry"):
            self.backend.last_telemetry = None
        for ev in events:
            if isinstance(ev, CC):
                st[ev.name] = float(ev.value)
                tl.append(dict(t0=t, t1=t, kind="cc", name=ev.name, value=ev.value, state=dict(st)))
            elif isinstance(ev, Say):
                p = params(st, self.spec)
                sents = split_sentences(ev.text)
                for j, s in enumerate(sents):
                    pst = p["pitch_st"] + float(np.clip(rng.normal(0, p["pitch_var"] * 0.5), -2.5, 2.5))
                    if s.rstrip().endswith("?"):
                        pst += 0.5
                    if getattr(self.backend, "expressive", False):
                        x = self.backend.synth(s, p["speed"], pst, expr=p)
                    else:
                        x = self.backend.synth(s, p["speed"], pst)
                    x = eq(normalize(x, 0.7), SR, p["low_db"], p["presence_db"], p["high_db"])
                    push(fade(gain(x, p["gain_db"])), kind="say", text=s, pitch=pst, speed=p["speed"])
                    push(silence(p["pause_s"] * 1000), kind="gap")
            elif isinstance(ev, Vocal):
                p = params(st, self.spec)
                f0 = self.spec.get("base_f0", 200) * 2 ** (p["pitch_st"] / 12)
                if not self.bank.samples.get(ev.name) and hasattr(self.backend, "synth_vocal"):
                    vx = self.backend.synth_vocal(ev.name, ev.intensity, f0, seed=int(rng.integers(1 << 30)))
                else:
                    vx = self.bank.get(ev.name, ev.intensity, f0, rng, self.spec.get("vocal_fscale", 1.0))
                push(vx, kind="vocal", name=ev.name, intensity=ev.intensity)
                push(silence(70), kind="gap")
            elif isinstance(ev, Rest):
                push(silence(ev.ms), kind="rest", ms=ev.ms, reason=ev.reason)
            elif isinstance(ev, Sing):
                from . import singing
                p = params(st, self.spec)
                x = singing.synthesize_sing_event(
                    ev,
                    self.backend,
                    spec=self.spec,
                    expr=p,
                    seed=int(rng.integers(1 << 30)),
                    sr=SR,
                )
                x = eq(normalize(x, 0.7), SR, p["low_db"], p["presence_db"], p["high_db"])
                push(
                    fade(gain(x, p["gain_db"])),
                    kind="say",
                    text=ev.text,
                    pitch=float(ev.note - 60),
                    sing=True,
                    note=int(ev.note),
                    beats=float(ev.beats),
                    bpm=float(ev.bpm),
                )
        return limit(concat(chunks)), tl


@dataclass
class Performance:
    audio: np.ndarray
    timeline: list
    events: list
    policy: str = "speak"
    reason: str = ""
    state: dict = field(default_factory=dict)
    appraisal: Appraisal | None = None
    body_telemetry: object = None
    sr: int = SR

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr

    def save(self, path) -> str:
        import soundfile as sf
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        audio = np.asarray(self.audio, dtype=np.float32)
        if audio.size == 0:
            audio = np.zeros((1, audio.shape[1]) if audio.ndim == 2 else (1,), dtype=np.float32)
        sf.write(str(path), audio, self.sr)
        return str(path)

    def save_midi(self, path) -> str:
        from .midi_io import export
        return export(self.timeline, path)

    def play(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            self.save(tmp.name)
            subprocess.run(["aplay", "-q", tmp.name], check=False)

    def summary(self) -> dict:
        return {"policy": self.policy, "reason": self.reason, "duration_s": round(self.duration, 2),
                "mood": {k: round(v) for k, v in self.state.items()},
                "heard": self.appraisal.notes if self.appraisal else [],
                "score": [e.__class__.__name__.lower() + ":" + (getattr(e, "text", None) or getattr(e, "name", "")
                          or str(getattr(e, "ms", ""))) for e in self.events]}


class Zoe:
    def __init__(self, voice: str = "zoe", seed: int = 0, interests=DEFAULT_INTERESTS,
                 baseline: dict | None = None, auto_vocals: bool = True):
        self.spec = voices.load(voice)
        self.mood = Mood({**self.spec.get("personality", {}), **(baseline or {})}, interests)
        self.renderer = Renderer(self.spec)
        self.seed, self.turn, self.auto_vocals = seed, 0, auto_vocals

    # mood persistence, so a stateless caller can keep Zoe's feelings between turns
    def save_state(self, path) -> None:
        Path(path).write_text(json.dumps(self.mood.to_dict(), indent=1))

    def load_state(self, path) -> None:
        if Path(path).exists():
            self.mood.load_dict(json.loads(Path(path).read_text()))

    def hear(self, text: str) -> Appraisal:
        return self.mood.hear(text)

    def respond(self, reply: str, user_text: str | None = None) -> Performance:
        ap = self.hear(user_text) if user_text is not None else None
        policy, reason = self.mood.policy()
        rng = np.random.default_rng(self.seed + self.turn)
        if policy == "silent":
            events = [Rest(1500, reason)]
        else:
            if policy == "boundary":
                reply = self.mood.boundary_line()
            events = parse(reply)
            if policy == "terse":
                first = next((e for e in events if isinstance(e, Say)), None)
                events = [Say(split_sentences(first.text)[0])] if first else []
            elif self.auto_vocals:
                events = decorate(events, self.mood.state, rng)
        perf = self._render(events, rng)
        perf.policy, perf.reason, perf.appraisal = policy, reason, ap
        self._after(events)
        return perf

    def perform_events(self, events: list, auto_vocals: bool = False) -> Performance:
        """Render pre-parsed ZoeScore events. CC tags in events also move Zoe's mood."""
        ev_list = list(events)
        if auto_vocals:
            ev_list = decorate(ev_list, self.mood.state, np.random.default_rng(self.seed + self.turn))
        perf = self._render(ev_list, None)
        for ev in ev_list:
            if isinstance(ev, CC):
                self.mood.set(ev.name, ev.value)
        perf.state = dict(self.mood.state)
        self._after(ev_list)
        return perf

    def perform(self, markup: str, auto_vocals: bool = False) -> Performance:
        """Render an explicit score. CC tags in the markup also move Zoe's mood."""
        return self.perform_events(parse(markup), auto_vocals=auto_vocals)

    def _render(self, events, rng) -> Performance:
        audio, tl = self.renderer.render(events, self.mood.state, seed=self.seed + self.turn)
        tel = getattr(self.renderer.backend, "last_telemetry", None)
        if tel is not None:
            tel.genome = getattr(self.renderer.backend, "genome", None)
        return Performance(audio, tl, events, state=dict(self.mood.state), body_telemetry=tel)

    def _after(self, events) -> None:
        self.turn += 1
        if any(isinstance(e, Vocal) and e.name in ("laugh", "chuckle") for e in events):
            self.mood.bump("amusement", -20)   # a laugh discharges some amusement
