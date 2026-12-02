"""Opaque-box E2E tests for core creative DSP, phonetics, cymatics, singing, and anatomy."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess

import numpy as np
import pytest

from zoe_voice import anatomy, native, score
from zoe_voice.dsp import SR
from zoe_voice.engine import Zoe

from .helpers import REPO_ROOT, VENV_PYTHON


def _assert_finite_audio(audio: np.ndarray, *, min_len: int = 100, max_peak: float = 1.05, allow_silent: bool = False) -> None:
    arr = np.asarray(audio)
    assert arr.ndim in (1, 2)
    assert arr.shape[0] >= min_len
    assert np.all(np.isfinite(arr)), "Audio contains NaN or Inf"
    peak = float(np.max(np.abs(arr)))
    assert peak <= max_peak, f"Audio peak {peak:.4f} exceeds {max_peak}"
    if not allow_silent:
        rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
        assert rms > 1e-4, f"Audio unexpectedly silent (rms={rms})"


# ---------------------------------------------------------------------------
# Tier 1: Baseline Native & Anatomy + M1 Creative DSP Contracts
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.baseline
@pytest.mark.m1
def test_native_synthesize_baseline_and_dialects() -> None:
    audio_us = native.synthesize("Park the car near the hot coffee pot.")
    _assert_finite_audio(audio_us, min_len=SR // 3)
    assert audio_us.dtype == np.float32

    uk_genome = native.complete({"rhotic": False, "cot_caught_merger": True})
    audio_uk = native.synthesize("Park the car near the hot coffee pot.", uk_genome)
    _assert_finite_audio(audio_uk, min_len=SR // 3)


@pytest.mark.tier1
@pytest.mark.baseline
@pytest.mark.m1
def test_anatomy_synthesize_and_render_xray_baseline() -> None:
    audio, tel = anatomy.synthesize(
        "Hello Nicholas, my lungs and vocal folds are working.",
        return_telemetry=True,
    )
    _assert_finite_audio(audio, min_len=SR // 2)
    assert tel.diam_oral.ndim == 2 and tel.diam_oral.shape[1] == 44
    assert tel.end_lung_l < tel.start_lung_l
    xray = anatomy.render_xray(tel)
    assert "ZOE PHYSICAL ANATOMY" in xray
    assert "VOCAL TRACT CROSS-SECTION" in xray


@pytest.mark.tier1
@pytest.mark.m1
def test_vendored_phonetics_counts_dialects_and_no_monorepo_runtime() -> None:
    from zoe_voice import _phonetics

    assert len(_phonetics.PHONEME_INVENTORY) == 44
    assert _phonetics.PHONEMES is _phonetics.PHONEME_INVENTORY
    assert len(_phonetics.GRAPHEME_RULES) == 332
    assert len(_phonetics.CORE_LEXICON) == 272

    rhotic_car = _phonetics.text_to_phonemes("car", rhotic=True)["phonemes_only"]
    nonrhotic_car = _phonetics.text_to_phonemes("car", rhotic=False)["phonemes_only"]
    assert "R" in rhotic_car
    assert "R" not in nonrhotic_car

    unmerged_caught = _phonetics.text_to_phonemes("caught", cot_caught_merger=False)["phonemes_only"]
    merged_caught = _phonetics.text_to_phonemes("caught", cot_caught_merger=True)["phonemes_only"]
    assert "AO" in unmerged_caught
    assert "AO" not in merged_caught
    assert "AA" in merged_caught

    # Verify native synthesis succeeds in a subprocess with ZOE_MONOREPO pointing to a nonexistent path
    env = os.environ.copy()
    env["ZOE_MONOREPO"] = "/nonexistent/monorepo"
    proc = subprocess.run(
        [
            str(VENV_PYTHON),
            "-c",
            "from zoe_voice import native; a = native.synthesize('Hello offline world.'); print(len(a), a.dtype)",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "float32" in proc.stdout


@pytest.mark.tier1
@pytest.mark.m1
def test_cymatics_chladni_kloster_gem_roundtrip_and_waterfall() -> None:
    from zoe_voice import cymatics

    modes = cymatics.phoneme_to_chladni_modes("IY", f0_hz=232.0)
    assert len(modes) == 4
    n1, m1, n2, m2 = modes
    assert (n1, m1) != (n2, m2)

    plate = cymatics.chladni_sand_plate(n1, m1, n2, m2, grid_size=64)
    assert plate.shape == (64, 64)
    assert np.all(np.isfinite(plate))
    assert float(plate.min()) >= 0.0 and float(plate.max()) <= 1.0 + 1e-9

    rendered = cymatics.render_phoneme_cymatics("AA", f0_hz=232.0, grid_size=64)
    assert rendered["plate"].shape == (64, 64)
    assert rendered["kloster_a_tau"] > 0
    assert 0.0 < rendered["kloster_fill_fraction"] <= 1.0
    assert rendered["kloster_h2"] > 0.0

    raster = cymatics.encode_gem_3bitplane_raster(plate, formant_strength=0.65)
    assert raster["width"] == 64 and raster["height"] == 64
    assert raster["bitplanes"] == 3 and raster["words_per_row"] == 4
    assert len(raster["planes"]) == 3
    assert all(len(p) == 64 * 4 for p in raster["planes"])

    canonical_body = {k: v for k, v in raster.items() if k != "raster_sha256"}
    expected_sha = hashlib.sha256(
        json.dumps(canonical_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert raster["raster_sha256"] == expected_sha

    decoded = cymatics.decode_gem_3bitplane_raster(raster)
    assert decoded.shape == (3, 64, 64)
    assert decoded.dtype == np.uint8
    np.testing.assert_array_equal(decoded[0], (plate > 0.52).astype(np.uint8))
    np.testing.assert_array_equal(decoded[1], ((plate > 0.26) & (plate <= 0.72)).astype(np.uint8))

    # Re-pack decoded planes into 16-bit MSB-first words and verify bit-exact SHA-256 match
    repacked_planes = []
    for plane in decoded:
        words = []
        for row in range(64):
            for w_idx in range(4):
                val = 0
                for b in plane[row, w_idx * 16 : (w_idx + 1) * 16]:
                    val = (val << 1) | int(b)
                words.append(val)
        repacked_planes.append(words)
    assert repacked_planes == raster["planes"]

    audio = native.synthesize("See Zoe sing.")
    wf = cymatics.compute_formant_waterfall(audio, sr=SR)
    assert wf["db_matrix"].ndim == 2
    assert wf["db_matrix"].shape == (len(wf["times"]), len(wf["freqs"]))
    assert np.all(np.isfinite(wf["db_matrix"]))


@pytest.mark.tier1
@pytest.mark.m1
def test_singing_builtin_songs_on_native_and_body() -> None:
    from zoe_voice import singing

    assert {"zoe", "daisy", "vowels"}.issubset(set(singing.BUILT_IN_SONGS))

    res_native = singing.sing_song("zoe", backend="native", spatial_3d=True, harmony=True)
    assert res_native["sr"] == SR
    _assert_finite_audio(res_native["audio"], min_len=SR)
    _assert_finite_audio(res_native["stereo"], min_len=SR)
    assert res_native["stereo"].ndim == 2 and res_native["stereo"].shape[1] == 2
    assert len(res_native["midi_notes"]) > 0
    assert len(res_native["cymatics_preview"]) > 0

    res_body = singing.sing_song("vowels", backend="body", spatial_3d=True, harmony=False)
    assert res_body["sr"] == SR
    _assert_finite_audio(res_body["audio"], min_len=SR // 2)
    assert res_body["stereo"].shape[1] == 2


@pytest.mark.tier1
@pytest.mark.m1
def test_singing_choral_satb_and_binaural_3d() -> None:
    from zoe_voice import singing

    choral = singing.synthesize_choral(phrase="zoe", chord="Cmaj7", parts=("soprano", "alto", "tenor", "bass"))
    assert choral["sr"] == SR
    assert tuple(choral["parts"]) == ("soprano", "alto", "tenor", "bass")
    assert choral["kloster_h2"] > 0.0
    _assert_finite_audio(choral["audio"], min_len=SR)
    assert choral["audio"].ndim == 2 and choral["audio"].shape[1] == 2

    mono = native.synthesize("Spatial test.")
    stereo_right = singing.spatialize_binaural_3d(mono, sr=SR, azimuth_deg=45.0, elevation_deg=15.0)
    assert stereo_right.ndim == 2 and stereo_right.shape == (len(mono), 2)
    _assert_finite_audio(stereo_right)
    rms_l = float(np.sqrt(np.mean(np.square(stereo_right[:, 0]))))
    rms_r = float(np.sqrt(np.mean(np.square(stereo_right[:, 1]))))
    assert rms_r > rms_l


@pytest.mark.tier1
@pytest.mark.m1
@pytest.mark.parametrize("preset", ["atari-psg", "glass-harmonica", "vocoder-choir", "hybrid-creature"])
def test_synth_creative_presets(preset: str) -> None:
    from zoe_voice import synth

    for expected in ("atari-psg", "glass-harmonica", "vocoder-choir", "hybrid-creature"):
        assert expected in synth.SYNTH_PRESETS

    res = synth.render_creative_preset(preset, "Hello geometry.", sr=SR, seed=0)
    assert res["sr"] == SR
    _assert_finite_audio(res["audio"], min_len=SR // 4)


@pytest.mark.tier1
@pytest.mark.m1
def test_anatomy_telemetry_json_and_pitch_contour() -> None:
    n_pts = 80
    contour = np.linspace(196.0, 294.0, n_pts, dtype=np.float64)
    audio, tel = anatomy.synthesize(
        "Hello song.",
        pitch_contour_hz=contour,
        return_telemetry=True,
    )
    _assert_finite_audio(audio, min_len=SR // 4)
    td = anatomy.telemetry_to_dict(tel, max_frames=120)
    assert td["n_tract"] == 44
    assert len(td["diam_oral"]) > 0
    assert all(len(row) == 44 for row in td["diam_oral"])
    assert len(td["formants_hz"]) >= 1
    dumped = json.dumps(td, allow_nan=False)
    assert len(dumped) > 100


@pytest.mark.tier1
@pytest.mark.m1
def test_zoe_perform_post_cc_state_snapshot_updated() -> None:
    z = Zoe("zoe-native")
    perf = z.perform("[excitement=115 warmth=98] Oh, that is brilliant!")
    _assert_finite_audio(perf.audio, min_len=SR // 4)
    assert perf.state["excitement"] == 115.0
    assert perf.state["warmth"] == 98.0
    assert z.mood.state["excitement"] == 115.0


# ---------------------------------------------------------------------------
# Tier 2: Boundary, Corner & Error Cases for Creative DSP
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.m1
def test_cymatics_invalid_raster_dimensions_and_unknown_phoneme() -> None:
    from zoe_voice import cymatics

    with pytest.raises(ValueError):
        cymatics.encode_gem_3bitplane_raster(np.zeros((32, 64), dtype=np.float64))

    with pytest.raises(ValueError):
        cymatics.encode_gem_3bitplane_raster(np.zeros((50, 50), dtype=np.float64))

    with pytest.raises(KeyError):
        cymatics.render_phoneme_cymatics("ZZZ_UNKNOWN_PHONEME")


@pytest.mark.tier2
@pytest.mark.m1
def test_score_invalid_sing_and_unknown_tags_raise_value_error() -> None:
    with pytest.raises(ValueError):
        score.parse("[sing note=not_a_note hello]")

    with pytest.raises(ValueError):
        score.parse("[sing unknown_param=1 hello]")

    with pytest.raises(ValueError):
        score.parse("[nonexistent_control=50]")


@pytest.mark.tier2
@pytest.mark.m1
def test_singing_consonant_heavy_short_note_clamps_ratio_and_is_finite() -> None:
    from zoe_voice import singing

    # Heavy consonant cluster "strengths" in a short 0.25s note: consonants must be <= 38%
    phs = ("S", "T", "R", "EH", "NG", "TH", "S")
    total_dur = 0.25
    parts = singing.partition_note_phonemes(phs, total_dur)
    cons_dur = sum(dur for _, dur, is_v in parts if not is_v)
    assert cons_dur <= 0.38 * total_dur + 1e-6

    res = singing.sing_song("strengths scripts", backend="native", bpm=180.0)
    _assert_finite_audio(res["audio"], min_len=SR // 5)
    _assert_finite_audio(res["stereo"], min_len=SR // 5)


@pytest.mark.tier2
@pytest.mark.m1
@pytest.mark.parametrize(
    ("az", "el"),
    [(-180.0, -90.0), (180.0, 90.0), (-999.0, 999.0)],
)
def test_binaural_3d_extreme_angles_clamp_cleanly(az: float, el: float) -> None:
    from zoe_voice import singing

    mono = native.synthesize("Angle test.")
    stereo = singing.spatialize_binaural_3d(mono, sr=SR, azimuth_deg=az, elevation_deg=el)
    assert stereo.shape == (len(mono), 2)
    _assert_finite_audio(stereo)


@pytest.mark.tier2
@pytest.mark.m1
@pytest.mark.parametrize("animal_name", ["cat", "songbird", "whale"])
def test_extreme_animal_genes_and_whitespace_boundary(animal_name: str) -> None:
    g_nat = native.animal(animal_name)
    a_nat = native.synthesize("Hello creature.", g_nat)
    _assert_finite_audio(a_nat, min_len=SR // 4)

    g_body = anatomy.animal(animal_name)
    a_body = anatomy.synthesize("Hello creature.", g_body)
    _assert_finite_audio(a_body, min_len=SR // 4)

    # Whitespace-only boundary input must produce finite, non-crashing output
    a_empty_nat = native.synthesize("   ", g_nat)
    assert a_empty_nat.dtype == np.float32
    assert np.all(np.isfinite(a_empty_nat))

    a_empty_body = anatomy.synthesize("   ", g_body)
    assert a_empty_body.dtype == np.float32
    assert np.all(np.isfinite(a_empty_body))
