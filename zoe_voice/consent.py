"""Consent gate for any voice built from a real person's recordings.

A reference voice (voice actor, yourself, or anyone who agrees) needs a
consent.json next to it. The gate checks: who agreed, for what purposes,
evidence on file, not revoked/expired, and that the reference audio is exactly
the audio that was agreed to (SHA-256). Publicly scraped recordings (see
paths.PROTECTED_DIRS) are refused unless the speaker explicitly allowed that use.

This is an honor system that makes the right process the easy one. It is not DRM.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from . import paths

PURPOSES = ("tts_clone", "vocal_samples", "public_release", "commercial", "use_existing_public_recordings",
            "voice_template")  # voice_template: may seed a genome that is then randomized away from the speaker
RELATIONSHIPS = ("self", "voice_actor", "licensor")


class ConsentError(Exception):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def _protected_hashes_for(dirs_tuple: tuple[str, ...]) -> frozenset:
    out = set()
    for d_str in dirs_tuple:
        d = Path(d_str)
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".opus", ".webm", ".m4a", ".mp3", ".wav", ".flac", ".ogg"):
                    out.add(sha256(p))
    return frozenset(out)


def _protected_hashes() -> frozenset:
    return _protected_hashes_for(tuple(str(d) for d in paths.PROTECTED_DIRS))


_protected_hashes.cache_clear = _protected_hashes_for.cache_clear  # type: ignore[attr-defined]
_protected_hashes.cache_info = _protected_hashes_for.cache_info  # type: ignore[attr-defined]


def _assert_not_in_protected_dirs(raw_path: Path | str, label: str = "evidence") -> Path:
    """Reject paths lexically or via resolution inside PROTECTED_DIRS before any stat/open."""
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise ConsentError(f"consent {label} path must not be empty")
    expanded = Path(raw_str).expanduser()
    lexical_abs = Path(os.path.abspath(str(expanded)))
    for prot in paths.PROTECTED_DIRS:
        prot_abs = Path(os.path.abspath(str(Path(prot).expanduser())))
        if lexical_abs == prot_abs or prot_abs in lexical_abs.parents:
            raise ConsentError(
                f"consent {label} cannot point inside protected audio directory '{prot}'"
            )
    resolved = expanded.resolve(strict=False)
    for prot in paths.PROTECTED_DIRS:
        prot_res = Path(prot).expanduser().resolve(strict=False)
        if resolved == prot_res or prot_res in resolved.parents:
            raise ConsentError(
                f"consent {label} cannot resolve inside protected audio directory '{prot}'"
            )
    return resolved


def _is_protected(p: Path) -> bool:
    rp = p.resolve()
    if any(Path(d).resolve() in rp.parents for d in paths.PROTECTED_DIRS if Path(d).exists()):
        return True
    return sha256(rp) in _protected_hashes()


def verify(record_path: Path | str, purpose: str) -> dict:
    _assert_not_in_protected_dirs(record_path, "consent record")
    record_path = Path(record_path)
    if not record_path.exists():
        raise ConsentError(f"no consent record at {record_path}. Run `zoe-voice consent init ...` "
                           f"after the speaker has agreed in writing.")
    try:
        rec = json.loads(record_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ConsentError(f"invalid consent record at {record_path}: {exc}") from exc
    if not isinstance(rec, dict):
        raise ConsentError(f"consent record must be a JSON object, got {type(rec).__name__}")
    base = record_path.parent
    missing = [k for k in ("speaker", "relationship", "granted_by", "date", "scope", "evidence") if not rec.get(k)]
    if missing:
        raise ConsentError(f"consent record missing: {', '.join(missing)}")
    for fld in ("speaker", "relationship", "granted_by", "date", "evidence"):
        if not isinstance(rec[fld], str) or not rec[fld].strip():
            raise ConsentError(f"consent record '{fld}' must be a non-empty string")
    if rec["relationship"] not in RELATIONSHIPS:
        raise ConsentError(f"relationship must be one of {RELATIONSHIPS}")
    if rec.get("revoked"):
        raise ConsentError(f"consent from {rec['speaker']} was revoked - delete derived models/audio")
    if "expires" in rec and rec["expires"] is not None:
        exp_raw = rec["expires"]
        if not isinstance(exp_raw, str) or not exp_raw.strip():
            raise ConsentError(f"consent record 'expires' must be an ISO date string or null, got {exp_raw!r}")
        try:
            exp_date = _dt.date.fromisoformat(exp_raw.strip())
        except (TypeError, ValueError) as exc:
            raise ConsentError(f"invalid consent expires date: {exp_raw!r}") from exc
        if exp_date < _dt.date.today():
            raise ConsentError(f"consent from {rec['speaker']} expired on {exp_raw}")
    scope = rec["scope"]
    if not isinstance(scope, list) or not all(isinstance(s, str) and s.strip() for s in scope):
        raise ConsentError("consent record 'scope' must be a list of non-empty scope strings")
    if purpose not in scope:
        raise ConsentError(f"{rec['speaker']} did not agree to '{purpose}' (scope: {', '.join(scope)})")
    ev_str = rec["evidence"].strip()
    if ev_str.startswith("~"):
        _assert_not_in_protected_dirs(ev_str, "evidence")
    ev = _assert_not_in_protected_dirs(base / ev_str, "evidence")
    if not ev.is_file() or ev.stat().st_size == 0:
        raise ConsentError(f"evidence file not found: {ev} (signed form, email, or recorded statement)")
    allow_public = "use_existing_public_recordings" in scope
    if "reference_audio" in rec:
        refs = rec["reference_audio"]
        if not isinstance(refs, list):
            raise ConsentError("consent record 'reference_audio' must be a list")
    else:
        refs = []
    for ref in refs:
        if not isinstance(ref, dict):
            raise ConsentError("each reference_audio entry must be an object")
        ref_path_val = ref.get("path")
        if not isinstance(ref_path_val, str) or not ref_path_val.strip():
            raise ConsentError("each reference_audio entry must have a non-empty string 'path'")
        ref_raw = ref_path_val.strip()
        if not allow_public:
            if ref_raw.startswith("~"):
                _assert_not_in_protected_dirs(ref_raw, "reference_audio")
            _assert_not_in_protected_dirs(base / ref_raw, "reference_audio")
        p = (base / ref_raw).resolve()
        if not p.is_file():
            raise ConsentError(f"reference audio missing: {p}")
        if not isinstance(ref.get("sha256"), str) or sha256(p) != ref.get("sha256"):
            raise ConsentError(f"reference audio changed since consent was recorded: {p}")
        if _is_protected(p) and not allow_public:
            raise ConsentError(f"{p.name} is a publicly scraped recording; it needs the speaker's explicit "
                               f"'use_existing_public_recordings' permission (better: ask them for fresh recordings)")
    return rec


def init(folder: Path, speaker: str, relationship: str, granted_by: str, scope: list[str],
         evidence: str, refs: list[tuple[str, str]] = (), expires: str | None = None, notes: str = "") -> Path:
    _assert_not_in_protected_dirs(folder, "folder")
    folder = Path(folder)
    bad = [s for s in scope if s not in PURPOSES]
    if bad:
        raise ConsentError(f"unknown scope {bad}; choose from {PURPOSES}")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ConsentError("consent evidence must be a non-empty string")
    ev_str = evidence.strip()
    if ev_str.startswith("~") or Path(ev_str).is_absolute():
        _assert_not_in_protected_dirs(ev_str, "evidence")
    _assert_not_in_protected_dirs(folder / ev_str, "evidence")
    allow_public = "use_existing_public_recordings" in scope
    ref_entries: list[dict[str, str]] = []
    for p, t in refs:
        if not isinstance(p, (str, Path)) or not str(p).strip():
            raise ConsentError("each reference_audio path must be non-empty")
        ref_raw = str(p).strip()
        if not allow_public:
            if ref_raw.startswith("~") or Path(ref_raw).is_absolute():
                _assert_not_in_protected_dirs(ref_raw, "reference_audio")
            _assert_not_in_protected_dirs(folder / ref_raw, "reference_audio")
        ref_path = (folder / ref_raw).resolve()
        ref_entries.append({"path": str(Path(p)), "transcript": t, "sha256": sha256(ref_path)})
    folder.mkdir(parents=True, exist_ok=True)
    rec = {
        "speaker": speaker, "relationship": relationship, "granted_by": granted_by,
        "date": _dt.date.today().isoformat(), "expires": expires, "scope": list(scope),
        "evidence": evidence, "revoked": False, "notes": notes,
        "reference_audio": ref_entries,
    }
    out = folder / "consent.json"
    out.write_text(json.dumps(rec, indent=2))
    return out


def revoke(record_path: Path | str) -> None:
    _assert_not_in_protected_dirs(record_path, "consent record")
    record_path = Path(record_path)
    if not record_path.is_file():
        raise ConsentError(f"no consent record at {record_path}")
    try:
        rec = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConsentError(f"invalid consent record at {record_path}: {exc}") from exc
    if not isinstance(rec, dict):
        raise ConsentError(f"consent record must be a JSON object, got {type(rec).__name__}")
    rec["revoked"] = True
    rec["revoked_on"] = _dt.date.today().isoformat()
    record_path.write_text(json.dumps(rec, indent=2))
