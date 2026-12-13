> **Consolidated Repository Notice:** `zoe-voice` is now maintained inside [**Zoe**](https://github.com/Nicholas-Michael-Kloster/Zoe/tree/main/companions/zoe-voice).

# zoe-voice

![](https://komarev.com/ghpvc/?username=Ablation-Tool&color=grey)

**An expressive, MIDI-style voice engine for Zoe.** Five mood controllers work like synth knobs, non-verbal sounds trigger like drum pads, silence is a deliberate "rest", and the whole performance exports to a Standard MIDI File, so you can edit Zoe's feelings in a sequencer.

Runs offline on CPU. No GPU needed.

```
+==============================================================================+
| ZOE-VOICE TRACKER v1.0   voice=zoe                                           |
| TIME   EVT   | EXC      BOR      WRM      AMU      IRR                       |
| START        | ##.... 42 #..... 12 ####.. 84 ##.... 48 ......  0 |
|   0.00 SAY   | #####.115 #..... 12 ####.. 84 ##.... 48 ......  0 | "Wait, it works?"
|   2.49 VOCAL | #####.115 #..... 12 ####.. 84 ##.... 48 ......  0 | <laugh 100>
+==============================================================================+
```

## Quick start

```bash
cd ~/zoe-voice
alias zoe-voice=~/zoe-voice/.venv/bin/zoe-voice

zoe-voice demo                                  # renders demos/ + demos/INDEX.md
zoe-voice say "[excitement=115] It works! [laugh 100] Okay, show me." --play
zoe-voice react --user "you're useless" --reply "Here's the fix." --state mood.json --json
zoe-voice repl                                  # interactive: '> text' = the human, plain text = Zoe
```

Python:

```python
from zoe_voice import Zoe
zoe = Zoe("zoe")
perf = zoe.respond("Oh, that's lovely!", user_text="guess what, the synth works!!")
perf.save("reply.wav"); perf.save_midi("reply.mid")
print(perf.policy, perf.reason, perf.state)     # speak / boundary / terse / silent
```

## The MIDI map

| Control | CC | What it does to the voice |
|---|---|---|
| `excitement` | 20 | faster, higher, more melodic, brighter, louder; breath/gasp before speaking |
| `boredom` | 21 | slower, lower, flatter, darker, quieter, longer pauses; breath/sigh first |
| `warmth` | 22 | low-end body (chest) |
| `amusement` | 23 | lift in pitch; chuckles, and laughs when it's high |
| `irritation` | 24 | clipped and edgy (presence boost, less warmth); drives the response policy |

| Vocal "pad" (channel 10) | Note |
|---|---|
| breath | 36 |
| gasp | 37 |
| sigh | 38 |
| hmm | 40 |
| chuckle | 42 |
| laugh | 46 |

Each spoken phrase exports as a note on channel 1, with its text stored as a lyrics event. `zoe-voice midi-export` writes the file and `zoe-voice midi-render` plays it back, so any sequencer works for authoring, including Cubase on the Atari ST in `~/Desktop/Zoe Sing/Atari-ST-MIDI`.

### ZoeScore markup

```
[cc excitement=110 warmth=90] Oh, brilliant! [laugh 80]
[rest 400] [boredom=100] Anyway. [sigh] Where were we?
```

Cues an LLM writes on its own are converted automatically: `haha`/`lol`/`*laughs*` become a laugh, `heh`/`*chuckles*` a chuckle, `*sighs*` a sigh, `hmm` a hmm, `*gasps*` a gasp.

## Mood engine and manners

`Zoe.respond(reply, user_text)` first appraises what the human said:

- **Excitement** rises with hype words, `!`, and topics Zoe likes (philosophy, ethics, MIDI, synths, music, …).
- **Amusement** rises with jokes, "haha" and emoji.
- **Boredom** rises with flat replies ("ok", "k", "sure") and repetition.
- **Kindness** raises warmth.

Every controller then decays back toward Zoe's personality baseline, like a slow synth envelope.

**Rudeness policy.** Rudeness is detected when it's aimed at Zoe ("you're stupid", "shut up"), not when someone says "this bug is stupid".

1. First strike: Zoe sets a calm **boundary**.
2. Second strike: **terse**, flat one-sentence answers.
3. Third strike: **silent**. She returns a `Rest` with an explicit reason instead of a reply.

An apology removes two strikes. Otherwise Zoe returns to normal after a few calm messages.

Nothing is hidden: every `Performance` carries `policy` and `reason`, so the UI can show *"Zoe is choosing not to respond"*. She never pretends to be broken or offline.

## Zoe's physical vocal anatomy (`zoe-body`)

`zoe-body` simulates a vocal body from physics in pure C + Python (`_anatomy.c`, `anatomy.py`):

- **Lungs:** finite air capacity (liters) draining with real glottal airflow. When breath runs low across a long sentence, Zoe pauses and **physically inhales** (audible airflow back through her open airway).
- **Larynx:** coupled two-mass vocal folds driven by Bernoulli intraglottal pressure and midline collision, with phonation threshold pressure, pressed-vs-breathy adduction, and optional animal laryngeal extensions (purr, avian bilateral syrinx, whistle, false vocal folds).
- **Vocal & nasal tracts:** 44-segment power-normalized Kelly-Lochbaum waveguide (subglottal **trachea** → epilarynx + **piriform fossa** side-branch antiformant → pharynx → palate → lips) joined by a passive 3-way Householder velopharyngeal junction to an MRI-measured Dang & Honda (1994) 19-point nasal cavity. Includes Klatt & Klatt (1990) triple-sine F0 flutter and Pink-Trombone automatic Reynolds constriction turbulence when pinched. All 44 English phonemes are physical mouth postures; smiling (`amusement`) literally spreads her lips slightly.
- **Interactive Studio Live Sculpt & Atari ST Groove:** `zoe-voice studio` includes drag-to-sculpt vocal tract synthesis (`POST /api/tract-live`, Shift+drag to pinch frication hiss) plus Atari ST `GROOVE.PRG`-style polyrhythmic MIDI generation (`POST /api/atari-groove`) and 31.25 kbaud MC6850 ACIA wire-timing diagnostics (`zoe-voice atari-midi acia|groove|hatari`).
- **Same-body non-verbals:** `[breath]`, `[gasp]`, `[sigh]`, `[hmm]` (sealed lips, 100% nasal radiation), `[chuckle]`, and `[laugh]` all come from the same lungs, folds, throat, and nose.

```bash
zoe-voice body "Hello Nicholas, I am Zoe." --play               # speaks + ASCII throat/lung X-ray
zoe-voice body --vowels -o demos/11_body_vowels.wav             # cardinal vowel triangle + F1/F2 check
zoe-voice body --breathe -o demos/11_body_breathe.wav           # long sentence with real inhales
zoe-voice body --vocals -o demos/11_body_vocals.wav             # body-made breath/hmm/chuckle/sigh/gasp/laugh
zoe-voice audition new --engine body -n 8 --moods --session body-r1
zoe-voice audition new --engine body --zoo -n 4 --session body-zoo
```

## Zoe's native voice and the randomize button

`zoe-native` is Zoe's own formant synthesizer from the zoe-monorepo, ported so that every physical constant is a **gene**. With default genes it reproduces the original synthesis exactly (max difference 3e-8). It is mood-driven too: excitement widens the melody, boredom adds breath, irritation presses the glottis.

```bash
zoe-voice audition genes                         # the 17 genes + 2 accent toggles
zoe-voice audition new -n 8 --seed 1 --moods     # Zoe's native voice + 8 random rolls (each also excited + bored)
zoe-voice audition play                          # listen through the latest round
zoe-voice audition evolve --pick 3 5             # keep your favourites, breed mutations + crossovers
zoe-voice audition evolve --pick 2 --amount 0.15 # finer steps as you close in
zoe-voice audition ask-zoe                       # Zoe's local model picks from the written descriptions
zoe-voice audition keep --pick 4 --name zoe-v1   # save it; now `-v zoe-v1` works everywhere
```

Use `--lock pitch_hz rhotic` to hold genes at Zoe's native values while everything else rolls. Each saved voice records its full **lineage** (session, round, parents) and contains no recording of anyone.

## The eight voice options

| # | Option | How |
|---|---|---|
| 1 | Designed voice | `zoe`: a warm, measured, dry-humored blend of synthetic Kokoro voices. Not a clone of anyone. |
| 2 | Stock voices | `stock:af_heart`, `stock:bf_emma`, … (`zoe-voice voices`) |
| 3 | Engine only | Use `Zoe.perform`, `--midi` and the score/policy JSON with any TTS you like |
| 4 | Blends / breeding | `zoe-voice blend bf_emma:0.5 af_nicole:0.3 af_sarah:0.2 --save` · `zoe-voice breed --seed 42 --accent uk --mutate 0.04 --save` |
| 5 | Voice actor | `actor` slot. Blocked until `voices/actor/consent.json` passes the gate (see below) |
| 6 | Your own voice | `self` slot for cloning, plus `zoe-voice record laugh` to record your *real* laughs/sighs into the sample bank right now |
| 7 | Retro chip | `zoe-chip` (8 kHz, 6-bit), `zoe-dectalk` (Klatt), and `zoe-sam` (clean-room 1982 SAM 4-bit DAC 3-formant chip with throat/mouth knobs). All get full mood prosody. |
| 8 | Described voice | `zoe-voice design "warm British woman, thoughtful, wry" --say "Hello" --play` |

### Sample bank ("SoundFont")

The built-in laughs and sighs come from a small formant synthesizer, so they sound charmingly synthetic. For human-sounding ones, put **consented** recordings in `samples/<voice>/laugh_01.wav`, `sigh_01.wav`, …, together with a `consent.json`; those then replace the synth sounds. `zoe-voice record <vocal>` does this for your own voice and writes the self-consent record for you.

### Reference (cloned) voices and the consent gate

Options 5 and 6 run any zero-shot TTS engine (F5-TTS, Chatterbox, XTTS, …) through a command template in `voices/<actor|self>/voice.json`:

```json
{"engine_cmd": "f5-tts_infer-cli --ref_audio {ref_audio} --ref_text {ref_text} --gen_text {text} --output_file {out}"}
```

Those engines need Python 3.10–3.12 in their own environment. The gate in [`consent.py`](zoe_voice/consent.py) refuses to run unless all of these hold:

- the speaker agreed in writing, and the evidence file is on disk;
- the purpose is within the agreed scope;
- consent hasn't been revoked or expired;
- the reference audio is byte-for-byte what was agreed to.

Recordings scraped from public videos are refused even if copied elsewhere (checked by hash), unless the speaker explicitly allowed that use. `~/Downloads/Amanda_Askell_Audio` is on that protected list.

- `zoe-voice consent template` prints a plain-language request letter.
- `zoe-voice record-script` prints the recording script.
- `zoe-voice consent revoke --record …` marks consent as withdrawn.

## Layout

```
zoe_voice/   score.py (ZoeScore)  mood.py (appraisal, policy)  prosody.py (controls -> sound)
             engine.py (sequencer + Zoe)  vocalizer.py (formant synth + sample bank)
             backends.py (kokoro / espeak / reference)  voices.py  consent.py  midi_io.py  tracker.py  cli.py
models/      kokoro-v1.0.int8.onnx, voices-v1.0.bin   (Kokoro-82M, Apache-2.0)
voices/      saved voice specs (*.json), actor/ and self/ reference folders
samples/     consented vocal sample banks
consent/     request template + recording script
demos/       rendered gallery
```

## Setup (already done on this machine)

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -e . python-rtmidi
cd models && curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx \
          && curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

To play Zoe from a hardware controller (CC 20-24 knobs, channel-10 pads), run `zoe-voice live --port "<name>" --lines script.txt`.

## Local Loopback Qwen2.5 & Behavioral Tomography Live X-Ray (`zoe_local_llm_server.py`)

`zoe_local_llm_server.py` runs strictly on `127.0.0.1:8080` (`$0.00` cloud cost), serving:
- `POST /v1/chat/completions` (with `metacognition=true`): evaluates all 7 Operational Metacognition and Behavioral Tomography equations on real local PyTorch tensors (`t_attr = 0.05` non-saturated Eq. 5 token attribution, optional `sever_user_token_idx` causal attention-mask ablation, 2D bipartite `NMK` with partial trace `Tr_z`, rival-attractor `conflict_alert`, deterministic `receipt_sha256`, and optional `scan_sentence=true` KV-cached multi-token trajectory scanning calibrated at `0.686` 2D `NMK`).
- `GET /v1/models` and `POST /v1/models/select` (plus `--model` startup flag): safely switches between locally cached allowlisted open-weight models (`Qwen/Qwen2.5-0.5B-Instruct`, `HuggingFaceTB/SmolLM2-135M-Instruct`, and `Qwen/Qwen2.5-1.5B-Instruct`) with clean memory release and lock protection.
- `GET /xray`: zero-CDN dark-luxury Interactive Live X-Ray browser UI (`http://127.0.0.1:8080/xray`) featuring live model switching, Whole-Sentence 12-Step Timeline, Side-by-Side A/B Prompt Diff, Click-to-Unplug attention wires, and one-click SHA-256 JSON/Markdown receipt downloads.
