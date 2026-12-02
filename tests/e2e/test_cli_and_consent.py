"""Opaque-box E2E tests for zoe-voice CLI, mood/rudeness escalation, and consent gates."""
from __future__ import annotations

import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from zoe_voice import consent, mood, score
from zoe_voice.backends import ReferenceBackend
from zoe_voice.dsp import SR
from zoe_voice.vocalizer import VocalBank

from .helpers import (
    PROTECTED_AUDIO_DIR,
    REPO_ROOT,
    VENV_PYTHON,
    assert_valid_midi,
    assert_valid_wav,
    run_cli,
    snapshot_dir_stat,
)


def _write_synthetic_wav(path: Path, freq_hz: float = 220.0, duration_s: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_s, int(SR * duration_s), endpoint=False, dtype=np.float32)
    wave = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), wave, SR)
    return path


# ---------------------------------------------------------------------------
# Tier 1: Primary CLI & Consent Lifecycles
# ---------------------------------------------------------------------------


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_help_lists_core_subcommands(isolated_zoe_home: Path) -> None:
    res = run_cli(["--help"], zoe_home=isolated_zoe_home)
    assert res.returncode == 0, res.stderr
    for cmd in (
        "say",
        "react",
        "voices",
        "design",
        "blend",
        "breed",
        "midi-export",
        "midi-render",
        "consent",
        "record-script",
        "record",
        "repl",
        "live",
        "audition",
        "body",
        "vocode",
        "demo",
    ):
        assert cmd in res.stdout


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_voices_lists_builtin_and_stock(isolated_zoe_home: Path) -> None:
    res = run_cli(["voices"], zoe_home=isolated_zoe_home)
    assert res.returncode == 0, res.stderr
    for expected in ("zoe-body", "zoe-native", "zoe", "zoe-chip", "zoe-dectalk", "actor", "self"):
        assert expected in res.stdout


@pytest.mark.tier1
@pytest.mark.baseline
@pytest.mark.parametrize("voice", ["zoe-native", "zoe-body"])
def test_cli_say_outputs_valid_wav_midi_and_json(isolated_zoe_home: Path, tmp_path: Path, voice: str) -> None:
    wav_path = tmp_path / f"{voice}.wav"
    mid_path = tmp_path / f"{voice}.mid"
    res = run_cli(
        [
            "say",
            "[warmth=95] Hello Nicholas. [hmm 80]",
            "-v",
            voice,
            "-o",
            str(wav_path),
            "--midi",
            str(mid_path),
            "--json",
        ],
        zoe_home=isolated_zoe_home,
    )
    assert res.returncode == 0, res.stderr
    assert_valid_wav(wav_path, min_duration_s=0.2)
    assert_valid_midi(mid_path, expected_fmt=1, expected_tpb=480)
    json_line = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")][-1]
    payload = json.loads(json_line)
    assert payload["policy"] == "speak"
    assert payload["duration_s"] > 0.2
    assert payload["wav"] == str(wav_path)
    assert set(payload["mood"]) == {"excitement", "boredom", "warmth", "amusement", "irritation"}


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_react_multiturn_state_persistence(isolated_zoe_home: Path, tmp_path: Path) -> None:
    state_file = tmp_path / "zoe_mood_state.json"
    wav1 = tmp_path / "turn1.wav"
    wav2 = tmp_path / "turn2.wav"

    r1 = run_cli(
        [
            "react",
            "--user",
            "Thank you, this philosophy of music and synth math is amazing!",
            "--reply",
            "That connects so many wonderful ideas.",
            "-v",
            "zoe-native",
            "--state",
            str(state_file),
            "-o",
            str(wav1),
            "--json",
        ],
        zoe_home=isolated_zoe_home,
    )
    assert r1.returncode == 0, r1.stderr
    assert state_file.is_file()
    assert_valid_wav(wav1)
    saved1 = json.loads(state_file.read_text())
    assert len(saved1["history"]) == 1
    assert saved1["state"]["warmth"] > 80.0
    assert saved1["state"]["excitement"] > 45.0

    r2 = run_cli(
        [
            "react",
            "--user",
            "haha that joke was funny lol",
            "--reply",
            "I am glad that landed.",
            "-v",
            "zoe-native",
            "--state",
            str(state_file),
            "-o",
            str(wav2),
            "--json",
        ],
        zoe_home=isolated_zoe_home,
    )
    assert r2.returncode == 0, r2.stderr
    assert_valid_wav(wav2)
    saved2 = json.loads(state_file.read_text())
    assert len(saved2["history"]) == 2
    assert saved2["state"]["amusement"] > 40.0


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_body_and_say_xray_json(isolated_zoe_home: Path, tmp_path: Path) -> None:
    body_wav = tmp_path / "body.wav"
    res_body = run_cli(
        ["body", "Testing vocal tract geometry.", "-o", str(body_wav), "--json"],
        zoe_home=isolated_zoe_home,
    )
    assert res_body.returncode == 0, res_body.stderr
    assert "ZOE PHYSICAL ANATOMY" in res_body.stdout
    assert "VOCAL TRACT CROSS-SECTION" in res_body.stdout
    assert_valid_wav(body_wav)
    body_json = json.loads([ln for ln in res_body.stdout.splitlines() if ln.strip().startswith("{")][-1])
    assert body_json["policy"] == "speak"

    say_wav = tmp_path / "say_body.wav"
    res_say = run_cli(
        ["say", "Hello physical body.", "-v", "zoe-body", "--xray", "--json", "-o", str(say_wav)],
        zoe_home=isolated_zoe_home,
    )
    assert res_say.returncode == 0, res_say.stderr
    assert "ZOE PHYSICAL ANATOMY" in res_say.stdout
    assert_valid_wav(say_wav)


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_audition_genes_and_animals_body(isolated_zoe_home: Path) -> None:
    res_genes = run_cli(["audition", "genes"], zoe_home=isolated_zoe_home)
    assert res_genes.returncode == 0, res_genes.stderr
    assert "pitch_hz" in res_genes.stdout
    assert "cot_caught_merger" in res_genes.stdout

    res_animals = run_cli(["audition", "animals", "--engine", "body"], zoe_home=isolated_zoe_home)
    assert res_animals.returncode == 0, res_animals.stderr
    for animal in ("cat", "songbird", "dolphin", "whale"):
        assert animal in res_animals.stdout


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_midi_export_and_midi_render(isolated_zoe_home: Path, tmp_path: Path) -> None:
    exported_mid = tmp_path / "exported.mid"
    exported_wav = tmp_path / "exported.wav"
    r_exp = run_cli(
        [
            "midi-export",
            "[excitement=105] Atari MIDI export works! [chuckle 80]",
            "-v",
            "zoe-native",
            "-o",
            str(exported_mid),
            "--wav",
            str(exported_wav),
        ],
        zoe_home=isolated_zoe_home,
    )
    assert r_exp.returncode == 0, r_exp.stderr
    assert_valid_midi(exported_mid)
    assert_valid_wav(exported_wav)

    demo_mid = REPO_ROOT / "demos" / "03_engine_score.mid"
    rendered_wav = tmp_path / "demo_rendered.wav"
    r_ren = run_cli(
        ["midi-render", str(demo_mid), "-v", "zoe-native", "-o", str(rendered_wav)],
        zoe_home=isolated_zoe_home,
    )
    assert r_ren.returncode == 0, r_ren.stderr
    assert "score:" in r_ren.stdout
    assert_valid_wav(rendered_wav, min_duration_s=0.3)


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_design_blend_breed_in_isolated_home(isolated_zoe_home: Path) -> None:
    r_des = run_cli(
        ["design", "warm british woman thoughtful measured", "--name", "e2e-designed", "--save"],
        zoe_home=isolated_zoe_home,
    )
    assert r_des.returncode == 0, r_des.stderr
    assert (isolated_zoe_home / "voices" / "e2e-designed.json").is_file()

    r_blend = run_cli(
        ["blend", "bf_emma:0.6", "af_heart:0.4", "--name", "e2e-blended", "--save"],
        zoe_home=isolated_zoe_home,
    )
    assert r_blend.returncode == 0, r_blend.stderr
    assert (isolated_zoe_home / "voices" / "e2e-blended.json").is_file()

    r_breed = run_cli(
        ["breed", "--seed", "7", "--gender", "f", "--accent", "uk", "--name", "e2e-bred", "--save"],
        zoe_home=isolated_zoe_home,
    )
    assert r_breed.returncode == 0, r_breed.stderr
    assert (isolated_zoe_home / "voices" / "e2e-bred.json").is_file()
    assert not (REPO_ROOT / "voices" / "e2e-designed.json").exists()
    assert not (REPO_ROOT / "voices" / "e2e-blended.json").exists()
    assert not (REPO_ROOT / "voices" / "e2e-bred.json").exists()


@pytest.mark.tier1
@pytest.mark.baseline
def test_cli_consent_init_verify_revoke_lifecycle(isolated_zoe_home: Path, tmp_path: Path) -> None:
    actor_dir = isolated_zoe_home / "voices" / "actor_e2e"
    actor_dir.mkdir(parents=True, exist_ok=True)
    record_path = actor_dir / "consent.json"

    # Blocked when consent record does not exist
    r_missing = run_cli(
        ["consent", "verify", "--record", str(record_path), "--purpose", "tts_clone"],
        zoe_home=isolated_zoe_home,
    )
    assert r_missing.returncode != 0
    assert "BLOCKED" in (r_missing.stderr + r_missing.stdout)

    # Create synthetic non-protected dummy wav + signed evidence in tmp/isolated dir
    ev_path = actor_dir / "signed_agreement.txt"
    ev_path.write_text("I agree to synthetic E2E testing of my synthetic sine wave.")
    dummy_wav = _write_synthetic_wav(actor_dir / "sample_01.wav")

    r_init = run_cli(
        [
            "consent",
            "init",
            "--voice",
            "actor_e2e",
            "--folder",
            str(actor_dir),
            "--speaker",
            "Test Actor",
            "--relationship",
            "voice_actor",
            "--scope",
            "tts_clone",
            "vocal_samples",
            "--evidence",
            ev_path.name,
            "--ref",
            f"{dummy_wav.name}::hello synthetic test",
        ],
        zoe_home=isolated_zoe_home,
    )
    assert r_init.returncode == 0, r_init.stderr
    assert record_path.is_file()

    r_ok = run_cli(
        ["consent", "verify", "--record", str(record_path), "--purpose", "tts_clone"],
        zoe_home=isolated_zoe_home,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    assert "OK:" in r_ok.stdout

    r_rev = run_cli(
        ["consent", "revoke", "--record", str(record_path)],
        zoe_home=isolated_zoe_home,
    )
    assert r_rev.returncode == 0, r_rev.stderr

    r_blocked_rev = run_cli(
        ["consent", "verify", "--record", str(record_path), "--purpose", "tts_clone"],
        zoe_home=isolated_zoe_home,
    )
    assert r_blocked_rev.returncode != 0
    assert "BLOCKED" in (r_blocked_rev.stderr + r_blocked_rev.stdout)


@pytest.mark.tier1
@pytest.mark.m4
@pytest.mark.parametrize("subcmd", ["sing", "cymatics", "atari-midi", "studio", "mcp"])
def test_cli_new_m4_subcommands_help(isolated_zoe_home: Path, subcmd: str) -> None:
    res = run_cli([subcmd, "--help"], zoe_home=isolated_zoe_home)
    assert res.returncode == 0, res.stderr
    assert subcmd in res.stdout


# ---------------------------------------------------------------------------
# Tier 2: Consent Edge Cases, CLI Errors, CC Clamping & Mood Escalation
# ---------------------------------------------------------------------------


@pytest.mark.tier2
@pytest.mark.baseline
def test_consent_edge_cases_and_protected_dir_guard(tmp_path: Path) -> None:
    # 1. Missing consent file
    with pytest.raises(consent.ConsentError, match="no consent record"):
        consent.verify(tmp_path / "missing" / "consent.json", "tts_clone")

    # Prepare synthetic base folder
    folder = tmp_path / "ref_voice"
    folder.mkdir(parents=True, exist_ok=True)
    ev = folder / "evidence.txt"
    ev.write_text("Written consent on file.")
    ref_wav = _write_synthetic_wav(folder / "ref.wav")
    rec_path = consent.init(
        folder,
        speaker="Synthetic Speaker",
        relationship="self",
        granted_by="Synthetic Speaker",
        scope=["vocal_samples"],
        evidence=ev.name,
        refs=[(ref_wav.name, "synthetic sine")],
        expires="2099-12-31",
    )

    # 2. Wrong purpose
    with pytest.raises(consent.ConsentError, match="did not agree"):
        consent.verify(rec_path, "tts_clone")

    # 3. Empty evidence file
    ev.write_text("")
    with pytest.raises(consent.ConsentError, match="evidence file"):
        consent.verify(rec_path, "vocal_samples")
    ev.write_text("Written consent on file.")

    # 4. Past expiration date
    rec = json.loads(rec_path.read_text())
    rec["expires"] = "2020-01-01"
    rec_path.write_text(json.dumps(rec))
    with pytest.raises(consent.ConsentError, match="expired"):
        consent.verify(rec_path, "vocal_samples")
    rec["expires"] = "2099-12-31"
    rec_path.write_text(json.dumps(rec))

    # 5. Revoked flag
    consent.revoke(rec_path)
    with pytest.raises(consent.ConsentError, match="revoked"):
        consent.verify(rec_path, "vocal_samples")
    rec = json.loads(rec_path.read_text())
    rec["revoked"] = False
    rec_path.write_text(json.dumps(rec))

    # 6. Tampered reference audio sha256
    _write_synthetic_wav(ref_wav, freq_hz=440.0)
    with pytest.raises(consent.ConsentError, match="changed since consent"):
        consent.verify(rec_path, "vocal_samples")

    # 7. Protected directory guard (path string & symlink to non-opened probe path)
    if PROTECTED_AUDIO_DIR.exists():
        before_stat = snapshot_dir_stat(PROTECTED_AUDIO_DIR)
        probe_path = PROTECTED_AUDIO_DIR / "__synthetic_e2e_probe_do_not_open__.wav"
        assert consent._is_protected(probe_path) is True
        symlink_probe = tmp_path / "symlink_probe.wav"
        symlink_probe.symlink_to(probe_path)
        assert consent._is_protected(symlink_probe) is True
        assert snapshot_dir_stat(PROTECTED_AUDIO_DIR) == before_stat

    # 8. ReferenceBackend blocks missing/invalid consent
    unconsented_dir = tmp_path / "unconsented_ref"
    unconsented_dir.mkdir()
    with pytest.raises(consent.ConsentError):
        ReferenceBackend({"engine_cmd": "echo {text}"}, unconsented_dir)

    # 9. VocalBank falls back cleanly to procedural synthesis when consent is missing
    bank_dir = tmp_path / "bad_samples"
    _write_synthetic_wav(bank_dir / "laugh_01.wav")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bank = VocalBank(bank_dir)
    assert not bank.samples
    assert any("ignoring vocal samples" in str(w.message) for w in caught)
    fallback_audio = bank.get("laugh", 90, 220.0, np.random.default_rng(0))
    assert fallback_audio.size > 0
    assert np.all(np.isfinite(fallback_audio))


@pytest.mark.tier2
@pytest.mark.baseline
def test_cli_unknown_voice_invalid_tag_and_empty_text(isolated_zoe_home: Path) -> None:
    r_unknown = run_cli(["say", "Hello", "-v", "no_such_voice_xyz"], zoe_home=isolated_zoe_home)
    assert r_unknown.returncode != 0

    with pytest.raises(ValueError, match="unknown ZoeScore tag"):
        score.parse("[definitely_not_a_tag 42]")

    r_bad_tag = run_cli(["say", "[definitely_not_a_tag 42]", "-v", "zoe-native"], zoe_home=isolated_zoe_home)
    assert r_bad_tag.returncode != 0

    r_empty = run_cli(["say", "   ", "-v", "zoe-native", "--json"], zoe_home=isolated_zoe_home)
    assert r_empty.returncode == 0, r_empty.stderr
    payload = json.loads([ln for ln in r_empty.stdout.splitlines() if ln.strip().startswith("{")][-1])
    assert payload["policy"] == "speak"
    assert payload["duration_s"] == 0.0


@pytest.mark.tier2
@pytest.mark.baseline
def test_cc_clamping_bounds() -> None:
    events = score.parse("[excitement=-25 irritation=999 warmth=64]")
    cc_map = {ev.name: ev.value for ev in events if isinstance(ev, score.CC)}
    assert cc_map == {"excitement": 0, "irritation": 127, "warmth": 64}

    m = mood.Mood()
    m.set("excitement", -50)
    m.set("irritation", 500)
    assert m.state["excitement"] == 0.0
    assert m.state["irritation"] == 127.0
    m.bump("warmth", 500)
    m.bump("amusement", -500)
    assert m.state["warmth"] == 127.0
    assert m.state["amusement"] == 0.0


@pytest.mark.tier2
@pytest.mark.baseline
def test_mood_and_cli_react_rudeness_escalation_and_recovery(isolated_zoe_home: Path, tmp_path: Path) -> None:
    # Direct Mood state machine verification
    m = mood.Mood()
    assert m.policy()[0] == "speak"

    m.hear("You are an idiot")
    p1, _ = m.policy()
    assert p1 == "boundary"

    m.hear("Shut up")
    p2, _ = m.policy()
    assert p2 == "terse"

    m.hear("Go to hell")
    p3, reason3 = m.policy()
    assert p3 == "silent"
    assert "rudeness" in reason3

    m.hear("I am really sorry, please forgive me")
    p4, _ = m.policy()
    assert p4 == "speak"

    # End-to-end CLI `react --state` escalation + recovery
    state_file = tmp_path / "escalation_state.json"

    def react_turn(user_msg: str) -> dict:
        res = run_cli(
            [
                "react",
                "--user",
                user_msg,
                "--reply",
                "First sentence. Second sentence.",
                "-v",
                "zoe-native",
                "--state",
                str(state_file),
                "--json",
            ],
            zoe_home=isolated_zoe_home,
        )
        assert res.returncode == 0, res.stderr
        return json.loads([ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")][-1])

    assert react_turn("You are an idiot")["policy"] == "boundary"
    assert react_turn("Shut up")["policy"] == "terse"
    silent_turn = react_turn("Go to hell")
    assert silent_turn["policy"] == "silent"
    assert "rudeness" in silent_turn["reason"]
    recovered_turn = react_turn("I am sorry, I didn't mean that")
    assert recovered_turn["policy"] == "speak"


@pytest.mark.tier2
@pytest.mark.baseline
def test_cli_invalid_cc_and_consent_init_invalid_scope(isolated_zoe_home: Path, tmp_path: Path) -> None:
    r_bad_cc = run_cli(["say", "Hello", "--cc", "bogus=10"], zoe_home=isolated_zoe_home)
    assert r_bad_cc.returncode != 0
    assert "unknown control" in (r_bad_cc.stderr + r_bad_cc.stdout).lower()

    bad_folder = tmp_path / "bad_consent_dir"
    bad_folder.mkdir(parents=True, exist_ok=True)
    (bad_folder / "ev.txt").write_text("Synthetic evidence.")
    r_bad_scope = run_cli(
        [
            "consent",
            "init",
            "--folder",
            str(bad_folder),
            "--speaker",
            "Test Actor",
            "--relationship",
            "self",
            "--scope",
            "bogus_scope",
            "--evidence",
            "ev.txt",
        ],
        zoe_home=isolated_zoe_home,
    )
    assert r_bad_scope.returncode != 0
    assert "unknown scope" in (r_bad_scope.stderr + r_bad_scope.stdout).lower()
    assert not (bad_folder / "consent.json").exists()


@pytest.mark.tier2
@pytest.mark.baseline
def test_cli_midi_render_and_vocode_missing_inputs_fail_cleanly(isolated_zoe_home: Path, tmp_path: Path) -> None:
    missing_mid = tmp_path / "does_not_exist.mid"
    r_mid = run_cli(["midi-render", str(missing_mid)], zoe_home=isolated_zoe_home)
    assert r_mid.returncode != 0

    missing_wav = tmp_path / "missing_carrier.wav"
    out_wav = tmp_path / "never_created.wav"
    r_voc = run_cli(
        ["vocode", "hi", "--carrier", str(missing_wav), "-o", str(out_wav)],
        zoe_home=isolated_zoe_home,
    )
    assert r_voc.returncode != 0
    assert not out_wav.exists()


@pytest.mark.tier2
@pytest.mark.baseline
def test_copied_renamed_protected_opus_blocked_across_all_surfaces(
    isolated_zoe_home: Path,
    studio_server: str,
    mcp_client,
    tmp_path: Path,
) -> None:
    import shutil
    import urllib.error
    import urllib.request

    opus_files = sorted(PROTECTED_AUDIO_DIR.rglob("*.opus"))
    assert opus_files, f"Expected .opus files in {PROTECTED_AUDIO_DIR}"
    src_opus = opus_files[0]
    before_stat = snapshot_dir_stat(PROTECTED_AUDIO_DIR)

    voice_dir = isolated_zoe_home / "voices" / "copied_opus_ref"
    voice_dir.mkdir(parents=True, exist_ok=True)
    voice_spec = isolated_zoe_home / "voices" / "copied_opus_ref.json"
    copied_opus = voice_dir / "innocent_renamed.opus"

    bank_dir_listed = tmp_path / "bank_listed_opus"
    bank_dir_listed.mkdir(parents=True, exist_ok=True)
    copied_bank_opus = bank_dir_listed / "clip.opus"

    bank_dir_unlisted = tmp_path / "bank_unlisted_renamed"
    bank_dir_unlisted.mkdir(parents=True, exist_ok=True)
    unlisted_wav = bank_dir_unlisted / "laugh_01.wav"

    try:
        shutil.copyfile(src_opus, copied_opus)
        shutil.copyfile(src_opus, copied_bank_opus)
        shutil.copyfile(src_opus, unlisted_wav)

        (voice_dir / "evidence.txt").write_text("Written evidence.", encoding="utf-8")
        consent_rec = consent.init(
            voice_dir,
            speaker="Renamed Copy Test",
            relationship="voice_actor",
            granted_by="Renamed Copy Test",
            scope=["tts_clone"],
            evidence="evidence.txt",
            refs=[(copied_opus.name, "copied clip")],
            expires="2099-12-31",
        )
        voice_spec.write_text(
            json.dumps(
                {
                    "name": "copied_opus_ref",
                    "backend": "reference",
                    "dir": "copied_opus_ref",
                    "engine_cmd": "echo {text}",
                }
            ),
            encoding="utf-8",
        )

        # 1. consent.verify blocks byte-identical copied & renamed .opus
        with pytest.raises(consent.ConsentError, match="publicly scraped"):
            consent.verify(consent_rec, "tts_clone")

        # 2. ReferenceBackend blocks copied & renamed .opus
        with pytest.raises(consent.ConsentError, match="publicly scraped"):
            ReferenceBackend({"engine_cmd": "echo {text}"}, voice_dir)

        # 3. VocalBank blocks both listed .opus ref and unlisted byte-identical renamed copy
        (bank_dir_listed / "evidence.txt").write_text("Written evidence.", encoding="utf-8")
        consent.init(
            bank_dir_listed,
            speaker="Bank Copy Test",
            relationship="self",
            granted_by="Bank Copy Test",
            scope=["vocal_samples"],
            evidence="evidence.txt",
            refs=[(copied_bank_opus.name, "copied clip")],
            expires="2099-12-31",
        )
        _write_synthetic_wav(bank_dir_listed / "laugh_01.wav")
        with warnings.catch_warnings(record=True) as w_listed:
            warnings.simplefilter("always")
            vb_listed = VocalBank(bank_dir_listed)
        assert not vb_listed.samples
        assert any("ignoring vocal samples" in str(w.message) for w in w_listed)

        (bank_dir_unlisted / "evidence.txt").write_text("Written evidence.", encoding="utf-8")
        consent.init(
            bank_dir_unlisted,
            speaker="Unlisted Copy Test",
            relationship="self",
            granted_by="Unlisted Copy Test",
            scope=["vocal_samples"],
            evidence="evidence.txt",
            refs=[],
            expires="2099-12-31",
        )
        with warnings.catch_warnings(record=True) as w_unlisted:
            warnings.simplefilter("always")
            vb_unlisted = VocalBank(bank_dir_unlisted)
        assert not vb_unlisted.samples
        assert any("protected" in str(w.message).lower() for w in w_unlisted)

        # 4. CLI consent verify & say block copied_opus_ref
        r_cv = run_cli(
            ["consent", "verify", "--record", str(consent_rec), "--purpose", "tts_clone"],
            zoe_home=isolated_zoe_home,
        )
        assert r_cv.returncode != 0
        assert "blocked" in (r_cv.stdout + r_cv.stderr).lower()

        r_say = run_cli(
            ["say", "Should be blocked", "-v", "copied_opus_ref"],
            zoe_home=isolated_zoe_home,
        )
        assert r_say.returncode != 0

        # 5. Studio /api/perform returns HTTP 403
        req = urllib.request.Request(
            f"{studio_server}/api/perform",
            data=json.dumps({"voice": "copied_opus_ref", "text": "Blocked"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 403
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert "consent" in err_body["error"].lower()

        # 6. MCP zoe_voice_speak & zoe_voice_consent_status block copied_opus_ref
        sp_res = mcp_client.call_tool(
            "zoe_voice_speak",
            {"text": "Blocked", "voice": "copied_opus_ref"},
        )
        assert sp_res["isError"] is True
        assert "publicly scraped" in sp_res["structuredContent"]["error"].lower() or "consent" in sp_res["structuredContent"]["error"].lower()

        cs_res = mcp_client.call_tool(
            "zoe_voice_consent_status",
            {"voice": "copied_opus_ref", "record_path": str(consent_rec)},
        )
        assert cs_res["isError"] is False
        sc = cs_res["structuredContent"]
        assert sc["record_check"]["consented"] is False
        assert sc["reference_voices"]["copied_opus_ref"]["consented"] is False
    finally:
        for p in (copied_opus, copied_bank_opus, unlisted_wav):
            p.unlink(missing_ok=True)
        assert snapshot_dir_stat(PROTECTED_AUDIO_DIR) == before_stat
