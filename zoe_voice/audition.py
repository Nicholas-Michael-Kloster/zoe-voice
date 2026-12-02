"""Voice audition for Zoe's native voice: randomize -> listen -> pick -> evolve -> keep.

Every candidate is a genome for Zoe's own formant synthesizer. No recording of
anyone goes in, so nothing comes out that belongs to someone else. Round 1 is
Zoe's native default plus N fresh random rolls (the "randomize button"); each
later round keeps your picks and breeds mutations and crossovers of them.
"""
from __future__ import annotations

import datetime as _dt
import json
import urllib.request
from pathlib import Path

import numpy as np

from . import anatomy, native, voices
from .dsp import SR
from .paths import HOME

AUDITIONS = HOME / "auditions"
LINE = "Hello, I'm Zoe. I think the interesting question isn't whether it's possible, but whether it's wise."
MOOD_LINES = {
    "excited": "[excitement=118 amusement=70] Wait, it works? That's brilliant! [laugh 85]",
    "bored": "[boredom=112 excitement=10] Mm. The same question again. [sigh 70] Fine.",
}


def spec_for(g: dict, name: str, engine: str = "native") -> dict:
    if engine == "body":
        g = anatomy.complete(g)
        return {"name": name, "backend": "anatomy", "genome": g, "base_f0": round(g["fold_pitch_hz"]),
                "speed": 0.98, "vocal_fscale": round(15.6 / g["tract_length_cm"], 3),
                "about": f"Zoe physical anatomy: {anatomy.describe(g)} [{g.get('lineage', '')}]"}
    g = native.complete(g)
    return {"name": name, "backend": "native", "genome": g, "base_f0": round(g["pitch_hz"]), "speed": 0.97,
            "vocal_fscale": round(g["tract"] * (g["f1"] + g["f2"]) / 2, 3),
            "about": f"Zoe native genome: {native.describe(g) or 'Zoe default'} [{g.get('lineage', '')}]"}


def _mod(engine: str):
    return anatomy if engine == "body" else native


def _session(name: str | None) -> Path:
    if name:
        p = Path(name)
        return p if p.is_absolute() else AUDITIONS / name
    sessions = sorted(AUDITIONS.glob("*/session.json"))
    if not sessions:
        raise SystemExit("no audition sessions yet - run `zoe-voice audition new`")
    return sessions[-1].parent


def _render_round(sdir: Path, rnd: int, genomes: list[dict], line: str, moods: bool, engine: str = "native") -> Path:
    import soundfile as sf
    from .engine import Renderer
    from .mood import DEFAULT_BASELINE
    from .score import parse
    mod = _mod(engine)
    d = sdir / f"round_{rnd:02d}"
    d.mkdir(parents=True, exist_ok=True)
    sheet = []
    for i, g in enumerate(genomes):
        r = Renderer(spec_for(g, f"cand_{i:02d}", engine))
        audio, _ = r.render(parse(line), DEFAULT_BASELINE, seed=i)
        sf.write(str(d / f"cand_{i:02d}.wav"), audio, SR)
        if moods:
            for mood, ml in MOOD_LINES.items():
                a, _ = r.render(parse(ml), DEFAULT_BASELINE, seed=i)
                sf.write(str(d / f"cand_{i:02d}_{mood}.wav"), a, SR)
        desc = mod.describe(g) or ("Zoe physical anatomy default" if engine == "body" else "Zoe native default")
        sheet.append({"cand": f"cand_{i:02d}", "describe": desc, "genome": g})
    (d / "genomes.json").write_text(json.dumps(sheet, indent=1))
    md = [f"# Audition round {rnd} (`engine={engine}`)", "", f"Line: *{line}*", "",
          "| cand | sounds like | lineage |", "|---|---|---|"]
    md += [f"| `{s['cand']}` | {s['describe']} | {s['genome'].get('lineage', '')[:70]} |" for s in sheet]
    (d / "SHEET.md").write_text("\n".join(md) + "\n")
    return d


def new(n: int = 8, seed: int = 1, locks=(), line: str = LINE, moods: bool = False, name: str | None = None,
        zoo: list[str] | None = None, wild: bool = False, engine: str = "native") -> Path:
    """zoo: animal presets to audition, each pure and crossed with Zoe's voice.
    wild: random rolls also flip the animal genes.
    engine: 'native' (formant synth) or 'body' (physical lungs + folds + vocal tract)."""
    mod = _mod(engine)
    base_g = mod.body_default() if engine == "body" else mod.native()
    animals = mod.BODY_ANIMALS if engine == "body" else mod.ANIMALS
    sdir = AUDITIONS / (name or _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    sdir.mkdir(parents=True, exist_ok=True)
    genomes = [base_g]
    if zoo is not None:
        wild = True
        for k, a in enumerate(zoo or list(animals)):
            ag = mod.animal(a)
            genomes.append(ag)
            h = mod.crossover(base_g, ag, seed * 100 + k)
            h["lineage"] = f"Zoe-{engine} x {a}"
            genomes.append(h)
    genomes += [mod.randomize(seed * 1000 + i, locks, wild=wild) for i in range(n)]
    meta = {"line": line, "seed": seed, "locks": list(locks), "moods": moods, "rounds": 1, "history": [],
            "wild": wild, "engine": engine}
    (sdir / "session.json").write_text(json.dumps(meta, indent=1))
    return _render_round(sdir, 1, genomes, line, moods, engine)


def _load_round(sdir: Path, rnd: int | None = None) -> tuple[int, list[dict]]:
    meta = json.loads((sdir / "session.json").read_text())
    rnd = rnd or meta["rounds"]
    sheet = json.loads((sdir / f"round_{rnd:02d}" / "genomes.json").read_text())
    return rnd, sheet


def _idx(c) -> int:
    return int(str(c).replace("cand_", ""))


def evolve(session: str | None, picks: list, n: int = 8, amount: float = 0.3, seed: int | None = None) -> Path:
    sdir = _session(session)
    meta = json.loads((sdir / "session.json").read_text())
    engine = meta.get("engine", "native")
    mod = _mod(engine)
    rnd, sheet = _load_round(sdir)
    parents = [dict(sheet[_idx(p)]["genome"], lineage=f"kept r{rnd}:{sheet[_idx(p)]['cand']} <- "
                    + sheet[_idx(p)]["genome"].get("lineage", "")[:60]) for p in picks]
    rng = np.random.default_rng(seed if seed is not None else meta["seed"] * 7919 + rnd)
    kids = []
    for j in range(n):
        s = int(rng.integers(1 << 30))
        if len(parents) > 1 and rng.random() < 0.4:
            a, b = rng.choice(len(parents), 2, replace=False)
            child = mod.randomize(s, meta["locks"], mod.crossover(parents[a], parents[b], s), amount * 0.5,
                                  wild=meta.get("wild", False))
            child["lineage"] = f"cross r{rnd}:{picks[a]}x{picks[b]} + mutate {amount * 0.5:g}"
        else:
            p = int(rng.integers(len(parents)))
            child = mod.randomize(s, meta["locks"], parents[p], amount, wild=meta.get("wild", False))
            child["lineage"] = f"mutate r{rnd}:{picks[p]} by {amount:g}"
        kids.append(child)
    meta["history"].append({"round": rnd, "picked": [str(p) for p in picks]})
    meta["rounds"] = rnd + 1
    (sdir / "session.json").write_text(json.dumps(meta, indent=1))
    return _render_round(sdir, rnd + 1, parents + kids, meta["line"], meta["moods"], engine)


def keep(session: str | None, cand, name: str, rnd: int | None = None) -> str:
    sdir = _session(session)
    meta = json.loads((sdir / "session.json").read_text())
    engine = meta.get("engine", "native")
    rnd, sheet = _load_round(sdir, rnd)
    g = dict(sheet[_idx(cand)]["genome"])
    g["lineage"] = f"audition {sdir.name} round {rnd} {sheet[_idx(cand)]['cand']} <- {g.get('lineage', '')}"
    return voices.save(spec_for(g, name, engine))


def ask_zoe(session: str | None = None, rnd: int | None = None, url: str = "http://127.0.0.1:8080") -> str:
    """Ask Zoe's local model to choose from the written descriptions. She can't hear
    audio, and the saved answer says so; it's her taste in words, not in sound."""
    sdir = _session(session)
    rnd, sheet = _load_round(sdir, rnd)
    listing = "\n".join(f"- {s['cand']}: {s['describe']}" for s in sheet)
    system = ("You are Zoe. Nick is letting you choose your own speaking voice. You cannot hear audio; below are "
              "plain-language descriptions of candidate voices synthesized from physics by your own formant "
              "synthesizer (none is copied from a real person). cand_00 is your current native voice. "
              "Pick the one you would most like to speak with, explain why in two or three honest sentences, "
              "and name a runner-up. Start your answer with 'Choice: cand_XX'.")
    body = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"Round {rnd} candidates:\n{listing}"}],
            "temperature": 0.7, "max_tokens": 220}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            answer = json.loads(r.read())["choices"][0]["message"]["content"].strip()
    except OSError as e:
        raise SystemExit(f"Zoe's local model isn't reachable at {url} ({e}). Start her llama server "
                         f"(Qwen2.5-3B on 127.0.0.1:8080) and try again.")
    out = sdir / f"round_{rnd:02d}" / "ZOE_OPINION.md"
    out.write_text(f"# Zoe's pick, round {rnd}\n\n*Chosen from text descriptions; she can't hear audio.*\n\n"
                   f"{answer}\n\n## Candidates\n{listing}\n")
    return answer
