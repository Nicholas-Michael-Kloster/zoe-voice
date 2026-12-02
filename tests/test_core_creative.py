"""Comprehensive M1 unit tests for zoe-voice core-creative features (F3.1, F3.4, F3.5, F3.6, F5.1)."""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import uuid

import numpy as np

from zoe_voice import Performance, Renderer, Zoe, parse, to_markup
from zoe_voice import _phonetics, anatomy, backends, consent, cymatics, native, paths, score, singing, synth, tracker, voices

REPO_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"


class TestPhoneticsAndOffline(unittest.TestCase):
    def test_inventory_counts_and_aliases(self):
        self.assertEqual(len(_phonetics.VOWEL_PHONEMES), 20)
        self.assertEqual(len(_phonetics.CONSONANT_PHONEMES), 24)
        self.assertEqual(len(_phonetics.PHONEME_INVENTORY), 44)
        self.assertIs(_phonetics.PHONEMES, _phonetics.PHONEME_INVENTORY)
        self.assertEqual(len(_phonetics.GRAPHEME_RULES), 332)
        self.assertEqual(len(_phonetics.CORE_LEXICON), 272)
        self.assertEqual(
            _phonetics.grapheme_rules_sha256(),
            "9ed0807a59e28aeb56d8e69489e42ee6da5ec6193b6b9a6dab19cfb79d9ae167",
        )

    def test_dialect_toggles_and_syllabification(self):
        rhotic_car, _ = _phonetics.word_to_phonemes("car", rhotic=True)
        non_rhotic_car, _ = _phonetics.word_to_phonemes("car", rhotic=False)
        self.assertIn("R", rhotic_car)
        self.assertNotIn("R", non_rhotic_car)

        unmerged = _phonetics.text_to_phonemes("caught", cot_caught_merger=False)["phonemes_only"]
        merged = _phonetics.text_to_phonemes("caught", cot_caught_merger=True)["phonemes_only"]
        self.assertIn("AO", unmerged)
        self.assertNotIn("AO", merged)
        self.assertIn("AA", merged)

        self.assertEqual(_phonetics.syllabify_phonemes([]), [])
        self.assertEqual(_phonetics.syllabify_phonemes(["S", "K"]), [["S", "K"]])
        self.assertEqual(len(_phonetics.syllabify_phonemes(["HH", "EH", "L", "OW"])), 2)

    def test_offline_zoe_monorepo_nonexistent(self):
        env = dict(os.environ)
        env["ZOE_MONOREPO"] = "/nonexistent"
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "from zoe_voice import native, Zoe; "
                "p = native.phonetics(); "
                "assert len(p.PHONEMES) == 44; "
                "perf = Zoe('zoe-native').perform('[excitement=110] Hello.'); "
                "assert round(perf.state['excitement']) == 110; "
                "assert len(perf.audio) > 1000",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.returncode, 0)


class TestCymatics(unittest.TestCase):
    def test_chladni_modes_and_kloster_metrics(self):
        self.assertEqual(cymatics.CYMATICS_CONTRACT, "zoe-voice-cymatics/v1")
        modes = cymatics.phoneme_to_chladni_modes("IY", f0_hz=232.0)
        self.assertEqual(modes, (3, 8, 2, 8))
        spec = _phonetics.PHONEMES["AA"]
        self.assertEqual(len(cymatics.phoneme_to_chladni_modes(spec)), 4)
        with self.assertRaises(KeyError):
            cymatics.phoneme_to_chladni_modes("NOT_A_PHONEME")

        res = cymatics.render_phoneme_cymatics("IY", f0_hz=232.0, grid_size=64)
        self.assertEqual(res["modes"], (3, 8, 2, 8))
        self.assertEqual(res["kloster_a_tau"], 1468)
        self.assertEqual(res["plate"].shape, (64, 64))
        self.assertGreater(res["kloster_fill_fraction"], 0.0)
        self.assertGreater(res["kloster_h2"], 0.0)

        # Exact natural-log Renyi H_2 check on uniform distribution
        u = np.ones(16, dtype=np.float64) / 16.0
        self.assertAlmostEqual(cymatics.kloster_renyi_entropy(u, alpha=2.0), math.log(16.0), places=6)

    def test_gem_3bitplane_roundtrip_and_errors(self):
        plate = cymatics.chladni_sand_plate(3, 8, 2, 8, grid_size=64)
        enc = cymatics.encode_gem_3bitplane_raster(plate, formant_strength=0.65)
        self.assertEqual(len(enc["raster_sha256"]), 64)
        self.assertEqual(enc["bitplanes"], 3)
        self.assertEqual(enc["words_per_row"], 4)

        dec = cymatics.decode_gem_3bitplane_raster(enc)
        self.assertIsInstance(dec, np.ndarray)
        self.assertEqual(dec.dtype, np.uint8)
        self.assertEqual(dec.shape, (3, 64, 64))
        p1, p2, p3 = dec
        self.assertTrue(np.array_equal(p1, (plate > 0.52).astype(np.uint8)))
        self.assertTrue(np.array_equal(p2, ((plate > 0.26) & (plate <= 0.72)).astype(np.uint8)))
        self.assertTrue(np.any(p3 > 0))

        # Re-encoding decoded/original matches SHA-256 deterministically
        enc2 = cymatics.encode_gem_3bitplane_raster(plate, formant_strength=0.65)
        self.assertEqual(enc["raster_sha256"], enc2["raster_sha256"])

        with self.assertRaises(ValueError):
            cymatics.encode_gem_3bitplane_raster(np.zeros((60, 60)))
        with self.assertRaises(ValueError):
            cymatics.encode_gem_3bitplane_raster(np.zeros((64, 32)))

        # Tampered SHA-256 or tampered plane raises ValueError; omitted hash still decodes
        bad_sha = dict(enc, raster_sha256="0" * 64)
        with self.assertRaises(ValueError):
            cymatics.decode_gem_3bitplane_raster(bad_sha)
        bad_planes = json.loads(json.dumps(enc))
        bad_planes["planes"][0][0] ^= 1
        with self.assertRaises(ValueError):
            cymatics.decode_gem_3bitplane_raster(bad_planes)
        no_sha = {k: v for k, v in enc.items() if k != "raster_sha256"}
        self.assertTrue(np.array_equal(cymatics.decode_gem_3bitplane_raster(no_sha), dec))

    def test_formant_waterfall(self):
        t = np.linspace(0.0, 0.5, 12000, endpoint=False)
        sig = 0.5 * np.sin(2.0 * math.pi * 800.0 * t)
        wf = cymatics.compute_formant_waterfall(sig, sr=24000, max_hz=4200.0)
        self.assertEqual(wf["db_matrix"].shape[0], len(wf["times"]))
        self.assertEqual(wf["db_matrix"].shape[1], len(wf["freqs"]))
        self.assertTrue(np.all(wf["freqs"] <= 4200.0))
        self.assertTrue(np.all(np.isfinite(wf["db_matrix"])))

        # Short audio padding check
        wf_short = cymatics.compute_formant_waterfall(np.zeros(256), sr=24000)
        self.assertEqual(wf_short["db_matrix"].shape[0], 1)
        self.assertTrue(np.all(np.isfinite(wf_short["db_matrix"])))


class TestSingingAndBinaural(unittest.TestCase):
    def test_builtin_songs_and_consonant_cap(self):
        for k in ("zoe", "daisy", "vowels"):
            self.assertIn(k, singing.BUILT_IN_SONGS)

        parts = singing.partition_note_phonemes(["S", "T", "R", "AE", "N", "D", "Z"], total_dur=0.30)
        c_dur = sum(d for _, d, is_v in parts if not is_v)
        v_dur = sum(d for _, d, is_v in parts if is_v)
        self.assertLessEqual(c_dur, 0.38 * 0.30 + 1e-6)
        self.assertGreaterEqual(v_dur, 0.08 - 1e-6)

        # Consonant-only input preserves total_dur cleanly
        c_only = singing.partition_note_phonemes(["S", "T", "R", "SH"], total_dur=0.30)
        self.assertAlmostEqual(sum(d for _, d, _ in c_only), 0.30, places=5)
        self.assertTrue(all(not is_v for _, _, is_v in c_only))

    def test_sing_song_custom_lyrics_anatomy_preserves_words(self):
        res = singing.sing_song("twinkle twinkle little star", backend="anatomy", sr=24000, harmony=False, seed=0)
        self.assertEqual(res["sr"], 24000)
        self.assertGreater(len(res["audio"]), 24000)
        self.assertTrue(np.all(np.isfinite(res["audio"])))
        self.assertLessEqual(float(np.max(np.abs(res["audio"]))), 1.0)
        self.assertGreater(float(np.max(np.abs(res["audio"]))), 0.05)
        self.assertEqual(len(res["events"]), 1)
        self.assertEqual(res["events"][0]["text"], "twinkle twinkle little star")
        self.assertTrue(all(not ev["lyric"].startswith("_syl_") for ev in res["midi_notes"]))
        self.assertIn("twinkle", [ev["lyric"] for ev in res["midi_notes"]])
        self.assertIn("star", [ev["lyric"] for ev in res["midi_notes"]])

    def test_sing_song_native_and_anatomy_sample_rates(self):
        for sr in (24000, 44100):
            res_nat = singing.sing_song("vowels", backend="native", sr=sr, harmony=True, spatial_3d=True, seed=1)
            self.assertEqual(res_nat["sr"], sr)
            self.assertEqual(res_nat["audio"].ndim, 1)
            self.assertEqual(res_nat["stereo"].ndim, 2)
            self.assertEqual(res_nat["stereo"].shape[1], 2)
            self.assertTrue(np.all(np.isfinite(res_nat["audio"])))
            self.assertTrue(np.all(np.isfinite(res_nat["stereo"])))
            self.assertLessEqual(float(np.max(np.abs(res_nat["audio"]))), 1.0)
            self.assertLessEqual(float(np.max(np.abs(res_nat["stereo"]))), 1.0)
            self.assertGreater(len(res_nat["midi_notes"]), 0)
            self.assertGreater(len(res_nat["cymatics_preview"]), 0)

        res_body = singing.sing_song("vowels", backend="anatomy", sr=24000, harmony=False, spatial_3d=True, seed=2)
        self.assertEqual(res_body["sr"], 24000)
        self.assertGreater(len(res_body["audio"]), 12000)
        self.assertTrue(np.all(np.isfinite(res_body["audio"])))
        self.assertLessEqual(float(np.max(np.abs(res_body["stereo"]))), 1.0)

    def test_spatialize_binaural_3d_itd_ild(self):
        for sr in (24000, 44100):
            t = np.linspace(0.0, 0.4, int(0.4 * sr), endpoint=False)
            mono = 0.4 * np.sin(2.0 * math.pi * 600.0 * t) * np.hanning(len(t))

            # Right azimuth (+45 deg): right ear louder and leads
            st_r, meta_r = singing.spatialize_binaural_3d(mono, sr=sr, azimuth_deg=45.0, elevation_deg=15.0, return_meta=True)
            self.assertEqual(st_r.shape, (len(mono), 2))
            self.assertGreater(meta_r["itd_ms"], 0.2)
            self.assertGreater(meta_r["ild_db"], 1.0)
            rms_l = float(np.sqrt(np.mean(st_r[:, 0] ** 2)))
            rms_r = float(np.sqrt(np.mean(st_r[:, 1] ** 2)))
            self.assertGreater(rms_r, rms_l)

            # Left azimuth (-45 deg): left ear louder and leads
            st_l, meta_l = singing.spatialize_binaural_3d(mono, sr=sr, azimuth_deg=-45.0, elevation_deg=15.0, return_meta=True)
            self.assertLess(meta_l["itd_ms"], -0.2)
            self.assertLess(meta_l["ild_db"], -1.0)

            # spatial_3d=False returns exact dual mono ndarray
            st_flat = singing.spatialize_binaural_3d(mono, sr=sr, spatial_3d=False)
            self.assertIsInstance(st_flat, np.ndarray)
            self.assertTrue(np.allclose(st_flat[:, 0], st_flat[:, 1]))

    def test_synthesize_choral_satb(self):
        for sr in (24000, 44100):
            res = singing.synthesize_choral(phrase="starlight", chord="Cmaj7", sr=sr, seed=3)
            audio = res["audio"]
            self.assertEqual(res["sr"], sr)
            self.assertEqual(audio.ndim, 2)
            self.assertEqual(audio.shape[1], 2)
            self.assertGreater(audio.shape[0], sr)
            self.assertGreater(res["kloster_h2"], 0.0)
            self.assertTrue(np.all(np.isfinite(audio)))
            self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)
            # True stereo separation (L != R)
            self.assertGreater(float(np.max(np.abs(audio[:, 0] - audio[:, 1]))), 1e-3)


class TestSynthAndAnatomyAndScoreAndEngine(unittest.TestCase):
    def test_atari_psg_pitch_accuracy_and_empty(self):
        empty = synth.synthesize_atari_psg([], sr=24000)
        self.assertEqual(len(empty), int(0.25 * 24000))
        self.assertEqual(float(np.max(np.abs(empty))), 0.0)

        sr = 24000
        a4 = synth.synthesize_atari_psg([{"start_sec": 0.0, "duration_sec": 0.6, "midi_note": 69, "velocity": 110}], sr=sr)
        self.assertTrue(np.all(np.isfinite(a4)))
        self.assertLessEqual(float(np.max(np.abs(a4))), 1.0)
        spec = np.abs(np.fft.rfft(a4 * np.hanning(len(a4))))
        freqs = np.fft.rfftfreq(len(a4), 1.0 / sr)
        peak_hz = float(freqs[int(np.argmax(spec))])
        self.assertLess(abs(peak_hz - 440.0), 3.0)

    def test_glass_harmonica_vocoder_hybrid_and_presets(self):
        self.assertEqual(synth.SYNTH_PRESETS, ("atari-psg", "glass-harmonica", "vocoder-choir", "hybrid-creature"))
        gh = synth.synthesize_glass_harmonica(modes=[(2, 5, "AA"), (3, 4, "IY"), (1, 3, "OW")], duration_s=1.0, sr=24000)
        self.assertEqual(gh.ndim, 1)
        self.assertTrue(np.all(np.isfinite(gh)))
        self.assertLessEqual(float(np.max(np.abs(gh))), 1.0)
        self.assertGreater(float(np.max(np.abs(gh))), 0.05)

        for preset in synth.SYNTH_PRESETS:
            out = synth.render_creative_preset(preset, "Hello Zoe", sr=24000, seed=5)
            audio = out["audio"]
            self.assertEqual(out["preset"], preset)
            self.assertEqual(out["sr"], 24000)
            self.assertGreater(len(audio), 2000)
            self.assertTrue(np.all(np.isfinite(audio)))
            self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)

        with self.assertRaises(ValueError):
            synth.render_creative_preset("does-not-exist", "hi")

        hyb_nat = synth.crossbreed_animals("cat", "songbird", ratio=0.4, backend="native", seed=7)
        self.assertIn("hybrid:catxsongbird", hyb_nat["lineage"])
        hyb_body = synth.crossbreed_animals("wolf", "whale", ratio=0.6, backend="anatomy", seed=7)
        self.assertEqual(hyb_body["backend"], "anatomy")

    def test_anatomy_singing_contour_and_json_telemetry(self):
        contour = np.linspace(220.0, 330.0, 40)
        audio, tel = anatomy.synthesize(
            "ah",
            sr=24000,
            seed=11,
            return_telemetry=True,
            pitch_contour_hz=contour,
            target_duration_s=0.45,
        )
        self.assertTrue(np.all(np.isfinite(audio)))
        self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)
        self.assertGreater(float(tel.f0_hz[-1]), float(tel.f0_hz[0]) + 40.0)

        td = anatomy.telemetry_to_dict(tel, max_frames=50)
        self.assertLessEqual(len(td["diam_oral"]), 50)
        self.assertEqual(len(td["diam_oral"][0]), 44)
        self.assertIn("formants_hz", td)
        self.assertIn("snapshots", td)
        self.assertGreater(len(td["snapshots"]), 0)
        self.assertIn("formants_hz", td["snapshots"][0])
        serialized = json.dumps(td, allow_nan=False)
        self.assertIn("diam_oral", serialized)
        self.assertEqual(anatomy.telemetry_to_dict(None), {})

    def test_score_sing_roundtrip_and_unknown_tag(self):
        events = [
            score.CC("excitement", 105),
            score.Sing("hello world", note=67, beats=1.5, bpm=120.0),
            score.Sing("I'm Zoe", note=72, beats=1.0, bpm=104.0),
            score.Vocal("chuckle", 80),
            score.Rest(250, "breath"),
        ]
        markup = to_markup(events)
        parsed = parse(markup)
        self.assertEqual(parsed, events)

        with self.assertRaises(ValueError):
            parse("[totally_unknown_tag 123]")

    def test_engine_post_cc_state_fix_and_sing_performance(self):
        z = Zoe("zoe-native", seed=0)
        perf = z.perform("[excitement=110, warmth=95] Hello there.")
        self.assertEqual(round(perf.state["excitement"]), 110)
        self.assertEqual(round(perf.state["warmth"]), 95)
        self.assertTrue(np.all(np.isfinite(perf.audio)))
        self.assertLessEqual(float(np.max(np.abs(perf.audio))), 1.0)

        for vname in ("zoe-native", "zoe-body"):
            zv = Zoe(vname, seed=1)
            sp = zv.perform("[sing note=64 beats=0.5 bpm=120 hello] [sing note=67 beats=0.5 bpm=120 zoe]")
            self.assertIsInstance(sp, Performance)
            self.assertGreater(sp.duration, 0.3)
            self.assertTrue(np.all(np.isfinite(sp.audio)))
            self.assertLessEqual(float(np.max(np.abs(sp.audio))), 1.0)
            txt = tracker.render(sp.timeline, f"voice={vname}")
            self.assertIn("hello", txt)
            if vname == "zoe-body":
                self.assertIsNotNone(sp.body_telemetry)

    def test_voices_presets_and_prefixes(self):
        for orig in ("zoe-body", "zoe-native", "zoe", "zoe-chip", "zoe-dectalk", "actor", "self"):
            self.assertIn(orig, voices.BUILTIN)
        for preset in synth.SYNTH_PRESETS:
            self.assertIn(preset, voices.BUILTIN)
            perf = Zoe(preset, seed=0).perform("Hello.")
            self.assertGreater(len(perf.audio), 1000)
            self.assertTrue(np.all(np.isfinite(perf.audio)))
            self.assertLessEqual(float(np.max(np.abs(perf.audio))), 1.0)

        self.assertEqual(voices.load("animal:cat")["backend"], "native")
        self.assertEqual(voices.load("body-animal:owl")["backend"], "anatomy")
        self.assertEqual(voices.load("synth:atari-psg")["backend"], "synth")
        hyb_plus = voices.load("animal:cat+whale")
        self.assertEqual(hyb_plus["name"], "animal:cat+whale")
        self.assertEqual(hyb_plus["backend"], "native")
        hyb_x = voices.load("animal:catxowl")
        self.assertEqual(hyb_x["name"], "animal:catxowl")
        hyb_body = voices.load("body-animal:wolf+whale")
        self.assertEqual(hyb_body["name"], "body-animal:wolf+whale")
        self.assertEqual(hyb_body["backend"], "anatomy")

    def test_anatomy_consonant_cap_on_dense_cluster(self):
        g = anatomy.complete(None)
        for td in (0.50, 0.30, 0.22, 0.15):
            frames, _ = anatomy._plan_utterance("strengths", g, 224.0, 1.0, 0.0, 2.5, target_duration_s=td)
            c_dur = sum(f["dur"] for f in frames if f["kind"] not in ("sil", "gap", "inhale", "vowel"))
            v_dur = sum(f["dur"] for f in frames if f["kind"] == "vowel")
            self.assertGreater(v_dur, 0.0)
            self.assertLessEqual(c_dur / (v_dur + c_dur), 0.38 + 1e-6)

    def test_score_sing_edge_cases_and_roundtrip(self):
        self.assertEqual(
            parse('[sing note=64 "2 + 2 = 4"]'),
            [score.Sing(text="2 + 2 = 4", note=64, beats=1.0, bpm=104.0)],
        )
        self.assertEqual(
            parse(to_markup([score.Sing("x=1", note=64)])),
            [score.Sing(text="x=1", note=64, beats=1.0, bpm=104.0)],
        )
        self.assertEqual(
            parse('[sing 69 2 "hello"]'),
            [score.Sing(text="hello", note=69, beats=2.0, bpm=104.0)],
        )
        self.assertEqual(
            parse(to_markup([score.Sing("42", note=64)])),
            [score.Sing(text="42", note=64, beats=1.0, bpm=104.0)],
        )
        self.assertEqual(
            parse('[sing note=64 text="2 + 2 = 4"]'),
            [score.Sing(text="2 + 2 = 4", note=64, beats=1.0, bpm=104.0)],
        )
        with self.assertRaises(ValueError):
            parse('[sing bogus=1 "hello"]')

    def test_score_and_mood_reject_nonfinite_while_preserving_finite_clamping(self):
        from zoe_voice import mood

        # Finite out-of-range clamping still works
        self.assertEqual(parse("[cc excitement=200 boredom=-5]"), [score.CC("excitement", 127), score.CC("boredom", 0)])
        self.assertEqual(score.clamp(200), 127)
        self.assertEqual(score.clamp(-5), 0)

        # Non-finite ZoeScore values raise ValueError (never OverflowError or silent acceptance)
        bad_markups = [
            "[cc excitement=1e999] hi",
            "[cc excitement=inf] hi",
            "[excitement=-inf] hi",
            "[excitement=nan] hi",
            "[laugh inf]",
            "[laugh nan]",
            "[rest inf]",
            "[rest nan]",
            "[sing beats=inf hello]",
            "[sing bpm=inf hello]",
            "[sing note=nan hello]",
            "[sing 1e999 hello]",
            "[sing 64 inf hello]",
        ]
        for markup in bad_markups:
            with self.subTest(markup=markup):
                with self.assertRaises(ValueError):
                    parse(markup)

        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                score.clamp(bad_val)
            with self.assertRaises(ValueError):
                score.CC("excitement", bad_val)
            with self.assertRaises(ValueError):
                score.Vocal("laugh", bad_val)
            with self.assertRaises(ValueError):
                score.Rest(bad_val)
            with self.assertRaises(ValueError):
                score.Sing("hi", beats=bad_val)
            with self.assertRaises(ValueError):
                score.Sing("hi", bpm=bad_val)

        m = mood.Mood()
        m.set("excitement", 999)
        self.assertEqual(m.state["excitement"], 127.0)
        m.bump("irritation", -50)
        self.assertEqual(m.state["irritation"], 0.0)
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                m.set("excitement", bad_val)
            with self.assertRaises(ValueError):
                m.bump("excitement", bad_val)

    def test_zero_phoneme_synth_fallback_and_rest_telemetry_reset(self):
        for preset in ("vocoder-choir", "hybrid-creature"):
            out = synth.render_creative_preset(preset, "...", sr=24000, seed=0)
            audio = out["audio"]
            self.assertTrue(np.all(np.isfinite(audio)))
            self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)
            self.assertGreater(float(np.max(np.abs(audio))), 0.01)

        zb = Zoe("zoe-body", seed=0)
        p1 = zb.perform("Hello.")
        self.assertIsNotNone(p1.body_telemetry)
        p2 = zb.perform("[rest 300]")
        self.assertIsNone(p2.body_telemetry)


class TestConsentGuardrails(unittest.TestCase):
    def setUp(self):
        self.scratch = REPO_ROOT / "tests" / f"_tmp_consent_{uuid.uuid4().hex[:8]}"
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(self.scratch, ignore_errors=True))

    def test_protected_dirs_intact(self):
        joined = [str(p) for p in paths.PROTECTED_DIRS]
        self.assertTrue(any("Amanda_Askell_Audio" in s for s in joined))

    def test_reference_backend_blocks_unconsented_actor(self):
        with self.assertRaises(consent.ConsentError):
            voices.make_backend(voices.load("actor"))

    def test_consent_verify_enforces_integrity_revoked_expired_and_scope(self):
        folder = self.scratch / "actor_test"
        folder.mkdir()
        ev_file = folder / "signed.txt"
        ev_file.write_text("I consent to tts_clone testing.")
        ref_wav = folder / "ref.wav"
        ref_wav.write_bytes(b"RIFF....synthetic-test-bytes")

        rec_path = consent.init(
            folder,
            speaker="Test Actor",
            relationship="voice_actor",
            granted_by="Test Actor",
            scope=["tts_clone"],
            evidence="signed.txt",
            refs=[("ref.wav", "hello")],
            expires=(_dt.date.today() + _dt.timedelta(days=30)).isoformat(),
        )
        # Valid record passes
        rec = consent.verify(rec_path, "tts_clone")
        self.assertEqual(rec["speaker"], "Test Actor")

        # Wrong scope fails
        with self.assertRaises(consent.ConsentError):
            consent.verify(rec_path, "commercial")

        # Tampered audio fails SHA-256 check
        ref_wav.write_bytes(b"RIFF....tampered-bytes")
        with self.assertRaises(consent.ConsentError):
            consent.verify(rec_path, "tts_clone")
        ref_wav.write_bytes(b"RIFF....synthetic-test-bytes")

        # Expired fails
        data = json.loads(rec_path.read_text())
        data["expires"] = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
        rec_path.write_text(json.dumps(data))
        with self.assertRaises(consent.ConsentError):
            consent.verify(rec_path, "tts_clone")

        # Revoked fails
        data["expires"] = None
        rec_path.write_text(json.dumps(data))
        consent.revoke(rec_path)
        with self.assertRaises(consent.ConsentError):
            consent.verify(rec_path, "tts_clone")

        # Missing record fails
        with self.assertRaises(consent.ConsentError):
            consent.verify(self.scratch / "missing.json", "tts_clone")


class TestTier3CrossFeatureRegressions(unittest.TestCase):
    def test_sing_song_harmony_without_spatial_3d_preserves_harmony_in_mono(self):
        dry = singing.sing_song("zoe", backend="native", spatial_3d=False, harmony=False, seed=0)
        harm = singing.sing_song("zoe", backend="native", spatial_3d=False, harmony=True, seed=0)
        self.assertEqual(dry["audio"].ndim, 1)
        self.assertEqual(harm["audio"].ndim, 1)
        self.assertTrue(np.all(np.isfinite(harm["audio"])))
        self.assertLessEqual(float(np.max(np.abs(harm["audio"]))), 1.0)
        n = min(len(dry["audio"]), len(harm["audio"]))
        self.assertGreater(float(np.max(np.abs(harm["audio"][:n] - dry["audio"][:n]))), 1e-3)

        # Stereo with spatial_3d=True and harmony=True must NOT double-add the harmony bed
        sp_dry = singing.sing_song("zoe", backend="native", spatial_3d=True, harmony=False, seed=0)
        sp_harm = singing.sing_song("zoe", backend="native", spatial_3d=True, harmony=True, seed=0)
        diff_stereo = float(np.max(np.abs(sp_harm["stereo"] - sp_dry["stereo"])))
        self.assertGreater(diff_stereo, 1e-3)
        self.assertLess(diff_stereo, 0.35)

    def test_tracker_render_supports_kind_sing_with_and_without_state(self):
        from zoe_voice.mood import DEFAULT_BASELINE
        tl_with_state = [
            {"kind": "sing", "t0": 0.0, "t1": 0.5, "text": "la", "note": 64, "state": dict(DEFAULT_BASELINE)}
        ]
        out1 = tracker.render(tl_with_state, "sing_test")
        self.assertIn("SING", out1)
        self.assertIn("la", out1)
        self.assertIn("64", out1)

        tl_no_state = [{"kind": "sing", "t0": 0.25, "t1": 0.75, "text": "sol", "note": 67}]
        out2 = tracker.render(tl_no_state, "sing_no_state")
        self.assertIn("SING", out2)
        self.assertIn("sol", out2)

    def test_performance_save_never_writes_zero_frame_wav_on_terse_or_cc_only(self):
        import tempfile
        import wave

        with tempfile.TemporaryDirectory() as td:
            p_cc = Path(td) / "cc_only.wav"
            perf_cc = Zoe("zoe-native", seed=0).perform("[excitement=110]")
            self.assertEqual(perf_cc.duration, 0.0)
            perf_cc.save(p_cc)
            with wave.open(str(p_cc), "rb") as wf:
                self.assertGreaterEqual(wf.getnframes(), 1)

            z = Zoe("zoe-native", seed=0)
            z.hear("you are stupid")
            z.hear("you are useless")
            self.assertEqual(z.mood.policy()[0], "terse")

            for idx, markup in enumerate(("[sing note=64 beats=1.0 hello]", "[laugh 90]")):
                p_terse = Path(td) / f"terse_{idx}.wav"
                perf = z.respond(markup)
                self.assertEqual(perf.policy, "terse")
                perf.save(p_terse)
                with wave.open(str(p_terse), "rb") as wf:
                    self.assertGreaterEqual(wf.getnframes(), 1)

    def test_nonfinite_inputs_raise_value_error_in_crossbreed_and_spatialize(self):
        for bad in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                synth.crossbreed_animals("cat", "songbird", ratio=bad)  # type: ignore[arg-type]

        mono = np.ones(2400, dtype=np.float32) * 0.1
        for bad in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                singing.spatialize_binaural_3d(mono, azimuth_deg=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                singing.spatialize_binaural_3d(mono, elevation_deg=bad)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                singing.spatialize_binaural_3d(mono, wet=bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
