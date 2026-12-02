"""Render a gallery covering every voice option and the emotion engine."""
from __future__ import annotations

import json
from pathlib import Path

from . import consent, voices
from .engine import Zoe
from .tracker import render

LINE = "Hello, I'm Zoe. I think the interesting question isn't whether it's possible, but whether it's wise."


def run(out: str, play: bool = False) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = ["# zoe-voice demo gallery", ""]

    def save(perf, name, note, show=False):
        p = perf.save(out / f"{name}.wav")
        index.append(f"- `{name}.wav` ({perf.duration:.1f}s) - {note}")
        print(f"[{name}] {note}")
        if show:
            print(render(perf.timeline, name, perf.policy, perf.reason))
        if play:
            perf.play()
        return p

    # Option 1 - designed voice + emotion engine
    index += ["", "## Option 1 - designed voice `zoe` + emotion engine"]
    save(Zoe("zoe").perform(LINE), "01_zoe_neutral", "designed voice, baseline mood")
    save(Zoe("zoe").perform("[excitement=118 warmth=100] Wait, it actually works? That's brilliant! "
                            "Okay, show me everything."), "01_zoe_excited", "excitement 118: faster, higher, livelier")
    save(Zoe("zoe").perform("[boredom=115 excitement=10] Mm. Yes. The same question again. "
                            "The answer is still the same."), "01_zoe_bored", "boredom 115: slow, low, flat, long pauses")
    save(Zoe("zoe").perform("[amusement=110] Oh no. You named the cat Schrödinger? [laugh 100] "
                            "Please tell me you've checked on him."), "01_zoe_laugh", "amusement + explicit laugh hit")
    save(Zoe("zoe").perform("[hmm 80] That's a harder question than it looks. [breath 60] "
                            "Let me think about it properly. [sigh 70] Alright. Here's where I land."),
         "01_zoe_vocals", "hmm / breath / sigh drum hits")

    # Conversation: mood reacts to the human, including rudeness
    z = Zoe("zoe")
    convo = [
        ("guess what, the MIDI synth finally works!!", "No way! That's wonderful. What did you play first?"),
        ("haha I made it play the Tetris theme, it's so funny", "Of course you did. That's perfect."),
        ("ok", "Do you want to try routing my voice through it next?"),
        ("ok", "We could also just leave it here for today."),
        ("you're useless, shut up", "Sure, let me fix that."),
        ("you're so stupid", "I understand. Here's the fix. It should work now."),
        ("shut up idiot", "Anything else?"),
        ("sorry, that was rude of me. long day.", "Thanks for saying so. Long days happen. Want to try again?"),
    ]
    index += ["", "## Conversation (mood engine reacting to the human, `05_convo_*.wav`)"]
    log = []
    for i, (user, reply) in enumerate(convo, 1):
        perf = z.respond(reply, user_text=user)
        note = f'human: "{user}" -> policy={perf.policy}; heard={perf.appraisal.notes}'
        save(perf, f"05_convo_{i:02d}", note, show=True)
        log.append({"turn": i, "user": user, "reply": reply, **perf.summary()})
    (out / "05_convo_log.json").write_text(json.dumps(log, indent=1))

    # Option 2 - stock voices
    index += ["", "## Option 2 - stock voices"]
    for v in ("af_heart", "bf_emma", "bm_george"):
        save(Zoe(f"stock:{v}").perform(LINE), f"02_stock_{v}", f"stock Kokoro {v}")

    # Option 3 - engine only: score + MIDI, no voice decision needed
    index += ["", "## Option 3 - engine only (score -> MIDI)"]
    perf = Zoe("zoe").perform("[warmth=90] Morning. [excitement=100] Oh! You fixed the sequencer? "
                              "[laugh 90] [boredom=90 excitement=20] Anyway. [sigh] Back to the paperwork.")
    perf.save_midi(out / "03_engine_score.mid")
    save(perf, "03_engine_score", "same score as 03_engine_score.mid (open it in any sequencer)")

    # Option 4 - blends and bred voices
    index += ["", "## Option 4 - blended / bred voices (not any real person)"]
    for spec in (voices.blend({"bf_emma": 0.5, "af_nicole": 0.3, "af_sarah": 0.2}, name="blend-soft-measured"),
                 voices.breed(7, "f"), voices.breed(42, "f", "uk", mutate=0.04)):
        voices.save(spec)
        save(Zoe(spec["name"]).perform(LINE), f"04_{spec['name']}", spec["about"])

    # Option 5/6 - consent-gated reference voices
    index += ["", "## Options 5 & 6 - voice actor / your own voice (consent-gated)"]
    for v in ("actor", "self"):
        try:
            Zoe(v).perform("test").audio
            index.append(f"- `{v}`: consent verified, rendered")
        except (consent.ConsentError, RuntimeError) as e:
            index.append(f"- `{v}`: **blocked until consent exists** - {e}")
            print(f"[{v}] blocked (as designed): {e}")

    # Option 7 - chip voices
    index += ["", "## Option 7 - retro chip voices"]
    for v in ("zoe-chip", "zoe-dectalk"):
        save(Zoe(v).perform(LINE), f"07_{v}_neutral", voices.load(v)["about"])
        save(Zoe(v).perform("[excitement=120] It works! It actually works! [laugh 100] "
                            "[boredom=110 excitement=0] Anyway."), f"07_{v}_moods", "chip voice with mood swings")

    # Option 8 - described voice
    index += ["", "## Option 8 - designed from a text description"]
    for desc in ("warm British woman, thoughtful, measured, with dry wry humor",
                 "bright energetic young American woman, playful"):
        spec = voices.design(desc)
        voices.save(spec)
        save(Zoe(spec["name"]).perform(LINE), f"08_{spec['name']}",
             f"\"{desc}\" -> {spec['blend']}")

    (out / "INDEX.md").write_text("\n".join(index) + "\n")
    print("\nindex ->", out / "INDEX.md")
