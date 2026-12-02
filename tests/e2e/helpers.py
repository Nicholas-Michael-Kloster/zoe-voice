"""Reusable opaque-box E2E clients and validation helpers for zoe-voice."""
from __future__ import annotations

import io
import json
import os
import re
import select
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf

REPO_ROOT = Path("/home/cowboy/zoe-voice")
VENV_PYTHON = Path("/home/cowboy/zoe-voice/.venv/bin/python")
VENV_CLI = Path("/home/cowboy/zoe-voice/.venv/bin/zoe-voice")
MONOREPO_DIR = Path("/media/cowboy/research/zoe-monorepo")
def _resolve_atari_midi_dir() -> Path:
    env_dir = os.environ.get("ZOE_ATARI_MIDI_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    for candidate in (
        Path.home() / "Zoe Sing" / "Atari-ST-MIDI",
        Path.home() / "Desktop" / "Zoe Sing" / "Atari-ST-MIDI",
    ):
        if candidate.exists():
            return candidate
    return Path.home() / "Zoe Sing" / "Atari-ST-MIDI"


ATARI_MIDI_DIR = _resolve_atari_midi_dir()
PROTECTED_AUDIO_DIR = Path("/home/cowboy/Downloads/Amanda_Askell_Audio")


def run_cli(
    args: list[str],
    zoe_home: Path | None = None,
    env_extra: dict[str, str] | None = None,
    stdin_text: str | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess:
    """Invoke the zoe-voice CLI in a clean subprocess."""
    cmd = [str(VENV_CLI), *args] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli", *args]
    env = os.environ.copy()
    if zoe_home is not None:
        env["ZOE_VOICE_HOME"] = str(zoe_home)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=env,
    )


_STRACE_LINE_RE = re.compile(r"^\s*(?:\[pid\s+\d+\]\s+|\d+\s+)?([a-zA-Z0-9_]+)\((.*)$")
_STRACE_DIRFD_RE = re.compile(r"^(?:AT_FDCWD|\d+)<(.+)>$")
_STRACE_QUOTED_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"$')
_MUTATING_OPEN_FLAGS_RE = re.compile(r"\b(?:O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND)\b")
_OPEN_SYSCALLS = frozenset({"open", "openat", "openat2"})
_MUTATING_SYSCALLS = frozenset({
    "creat",
    "unlink",
    "unlinkat",
    "rename",
    "renameat",
    "renameat2",
    "mkdir",
    "mkdirat",
    "rmdir",
    "symlink",
    "symlinkat",
    "link",
    "linkat",
    "chmod",
    "fchmod",
    "fchmodat",
    "fchmodat2",
    "truncate",
    "ftruncate",
})
_BENIGN_DEVICE_NODES = frozenset({"/dev/null", "/dev/tty", "/dev/urandom", "/dev/zero"})


def _split_strace_args(args_str: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_quote = False
    escaped = False
    angle_depth = 0
    brace_depth = 0
    for ch in args_str:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quote:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch == "<":
            angle_depth += 1
            buf.append(ch)
        elif ch == ">" and angle_depth > 0:
            angle_depth -= 1
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
            buf.append(ch)
        elif ch == "," and angle_depth == 0 and brace_depth == 0:
            parts.append("".join(buf).strip())
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_strace_dirfd(arg: str) -> Path | None:
    m = _STRACE_DIRFD_RE.match(arg.strip())
    if not m:
        return None
    val = m.group(1)
    if not val.startswith("/"):
        return None
    return Path(val)


def _parse_strace_quoted(arg: str) -> str | None:
    m = _STRACE_QUOTED_RE.match(arg.strip())
    if not m:
        return None
    return m.group(1).replace('\\"', '"').replace("\\\\", "\\")


def _resolve_strace_target(path_str: str, base_dir: Path | None) -> Path:
    if path_str.startswith("/"):
        return Path(os.path.normpath(path_str))
    root = base_dir if base_dir is not None else REPO_ROOT
    return Path(os.path.normpath(str(root / path_str)))


def _extract_mutated_targets(syscall_name: str, args_str: str) -> list[Path]:
    args = _split_strace_args(args_str)
    targets: list[Path] = []
    if syscall_name == "open":
        p = _parse_strace_quoted(args[0]) if args else None
        if p:
            targets.append(_resolve_strace_target(p, None))
    elif syscall_name in ("openat", "openat2", "mkdirat", "unlinkat", "fchmodat", "fchmodat2"):
        if len(args) >= 2:
            dfd = _parse_strace_dirfd(args[0])
            p = _parse_strace_quoted(args[1])
            if p:
                targets.append(_resolve_strace_target(p, dfd))
    elif syscall_name in ("creat", "mkdir", "rmdir", "unlink", "chmod", "truncate"):
        p = _parse_strace_quoted(args[0]) if args else None
        if p:
            targets.append(_resolve_strace_target(p, None))
    elif syscall_name in ("rename", "link"):
        for idx in (0, 1):
            if idx < len(args):
                p = _parse_strace_quoted(args[idx])
                if p:
                    targets.append(_resolve_strace_target(p, None))
    elif syscall_name in ("renameat", "renameat2", "linkat"):
        for d_idx, p_idx in ((0, 1), (2, 3)):
            if p_idx < len(args):
                dfd = _parse_strace_dirfd(args[d_idx])
                p = _parse_strace_quoted(args[p_idx])
                if p:
                    targets.append(_resolve_strace_target(p, dfd))
    elif syscall_name == "symlink":
        if len(args) >= 2:
            p = _parse_strace_quoted(args[1])
            if p:
                targets.append(_resolve_strace_target(p, None))
    elif syscall_name == "symlinkat":
        if len(args) >= 3:
            dfd = _parse_strace_dirfd(args[1])
            p = _parse_strace_quoted(args[2])
            if p:
                targets.append(_resolve_strace_target(p, dfd))
    elif syscall_name in ("ftruncate", "fchmod"):
        if args:
            m = _STRACE_DIRFD_RE.match(args[0].strip())
            if m and not m.group(1).startswith("/"):
                return []
            dfd = _parse_strace_dirfd(args[0])
            if dfd is not None:
                targets.append(Path(os.path.normpath(str(dfd))))
    return targets


def run_cli_traced(
    args: list[str],
    *,
    trace_path: Path,
    zoe_home: Path | None = None,
    env_extra: dict[str, str | None] | None = None,
    stdin_text: str | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess:
    """Invoke the unmodified zoe-voice CLI wrapped in `strace -f -y -e trace=%file`."""
    strace_bin = shutil.which("strace")
    assert strace_bin, "strace is required for process-scoped kernel syscall boundary tracing"
    cmd = [str(VENV_CLI), *args] if VENV_CLI.exists() else [str(VENV_PYTHON), "-m", "zoe_voice.cli", *args]
    env = os.environ.copy()
    if zoe_home is not None:
        env["ZOE_VOICE_HOME"] = str(zoe_home)
    if env_extra:
        for key, val in env_extra.items():
            if val is None:
                env.pop(key, None)
            else:
                env[key] = val
    traced_cmd = [strace_bin, "-f", "-y", "-e", "trace=%file", "-o", str(trace_path), *cmd]
    return subprocess.run(
        traced_cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=timeout,
        cwd=str(REPO_ROOT),
        env=env,
    )


def assert_strace_boundary(
    trace_path: Path,
    *,
    witness_path: Path,
    forbidden_dirs: tuple[Path, ...],
    allowed_write_roots: tuple[Path, ...],
) -> None:
    """Verify positive trace witness, zero forbidden-dir access, and strict write containment."""
    assert trace_path.is_file(), f"Missing strace output file: {trace_path}"
    trace_text = trace_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in trace_text.splitlines() if ln.strip()]
    assert len(lines) >= 10, f"Strace log unexpectedly short ({len(lines)} lines) — tracing may have failed"

    witness_candidates = {str(witness_path), str(witness_path.resolve(strict=False))}
    assert any(w in trace_text for w in witness_candidates), (
        f"Positive witness {witness_path} not observed in strace output {trace_path}"
    )

    forbidden_tokens: list[str] = []
    forbidden_resolved: list[Path] = []
    for d in forbidden_dirs:
        s = str(d)
        if s not in forbidden_tokens:
            forbidden_tokens.append(s)
        res_d = d.resolve(strict=False)
        forbidden_resolved.append(res_d)
        res_s = str(res_d)
        if res_s not in forbidden_tokens:
            forbidden_tokens.append(res_s)

    resolved_allowed_roots = [r.resolve(strict=False) for r in allowed_write_roots]

    for lineno, line in enumerate(lines, start=1):
        for tok in forbidden_tokens:
            assert tok not in line, (
                f"Forbidden path {tok!r} referenced in traced syscall (line {lineno}): {line}"
            )

        m = _STRACE_LINE_RE.match(line)
        if not m:
            continue
        syscall_name, raw_rest = m.group(1), m.group(2)
        if raw_rest.endswith("<unfinished ...>"):
            args_str = raw_rest[: -len("<unfinished ...>")].strip()
        else:
            args_str = re.sub(r"\)\s*=\s*(?:-?\d+|\?).*$", "", raw_rest)

        # Also check resolved quoted paths in non-mutating file syscalls against forbidden_dirs
        args_list = _split_strace_args(args_str)
        if args_list:
            first_dfd = _parse_strace_dirfd(args_list[0])
            for idx, arg in enumerate(args_list):
                qp = _parse_strace_quoted(arg)
                if qp is None:
                    continue
                prev_dfd = _parse_strace_dirfd(args_list[idx - 1]) if idx > 0 else None
                cand = _resolve_strace_target(qp, prev_dfd or first_dfd).resolve(strict=False)
                for fdir in forbidden_resolved:
                    assert cand != fdir and fdir not in cand.parents, (
                        f"Forbidden path {cand} resolved in syscall (line {lineno}): {line}"
                    )

        is_mutating = syscall_name in _MUTATING_SYSCALLS or (
            syscall_name in _OPEN_SYSCALLS and _MUTATING_OPEN_FLAGS_RE.search(args_str) is not None
        )
        if not is_mutating:
            continue

        targets = _extract_mutated_targets(syscall_name, args_str)
        assert targets, f"Could not extract mutated target path from line {lineno}: {line}"
        for target in targets:
            if str(target) in _BENIGN_DEVICE_NODES:
                continue
            resolved_target = target.resolve(strict=False)
            if str(resolved_target) in _BENIGN_DEVICE_NODES:
                continue
            allowed = any(
                resolved_target == root or root in resolved_target.parents
                for root in resolved_allowed_roots
            )
            assert allowed, (
                f"Mutating syscall outside allowed_write_roots ({resolved_target}) at line {lineno}: {line}"
            )


class McpStdioClient:
    """Line-delimited JSON-RPC 2.0 stdio client for `python -u -m zoe_voice.mcp_server`."""

    def __init__(
        self,
        zoe_home: Path | None = None,
        env_extra: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.zoe_home = zoe_home
        self.env_extra = env_extra or {}
        self.timeout = timeout
        self._next_id = 1
        self._stderr_chunks: list[str] = []
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        self._rx_buf = bytearray()
        self._eof = False
        self.notifications: list[dict[str, Any]] = []
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> McpStdioClient:
        env = os.environ.copy()
        if self.zoe_home is not None:
            env["ZOE_VOICE_HOME"] = str(self.zoe_home)
        env.update(self.env_extra)
        self._rx_buf = bytearray()
        self._eof = False
        self.notifications = []
        self.proc = subprocess.Popen(
            [str(VENV_PYTHON), "-u", "-m", "zoe_voice.mcp_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            cwd=str(REPO_ROOT),
            env=env,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        return self

    def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        try:
            for raw_line in self.proc.stderr:
                line = raw_line.decode("utf-8", errors="replace")
                with self._stderr_lock:
                    self._stderr_chunks.append(line)
        except Exception:
            pass

    def __enter__(self) -> McpStdioClient:
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _read_stdout_line(self, timeout: float | None = None) -> str | None:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while True:
            nl_idx = self._rx_buf.find(b"\n")
            if nl_idx != -1:
                raw_line = bytes(self._rx_buf[:nl_idx])
                del self._rx_buf[: nl_idx + 1]
                stripped = raw_line.decode("utf-8", errors="replace").strip()
                if stripped:
                    return stripped
                continue
            if self._eof:
                if self._rx_buf:
                    raw_line = bytes(self._rx_buf)
                    self._rx_buf.clear()
                    stripped = raw_line.decode("utf-8", errors="replace").strip()
                    if stripped:
                        return stripped
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                return None
            chunk = os.read(fd, 4096)
            if not chunk:
                self._eof = True
                continue
            self._rx_buf.extend(chunk)

    def request(self, method: str, params: dict | None = None, req_id: int | str | None = None) -> dict:
        assert self.proc is not None and self.proc.stdin is not None
        if req_id is None:
            req_id = self._next_id
            self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        try:
            self.proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise EOFError(
                f"MCP server closed stdin (broken pipe) sending {method!r} (id={req_id!r}); "
                f"stderr={self.stderr_text()!r}"
            ) from exc
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for MCP response to {method!r}; stderr={self.stderr_text()!r}"
                )
            line = self._read_stdout_line(timeout=remaining)
            if line is None:
                if self._eof:
                    raise EOFError(
                        f"MCP server closed stdout (EOF) before response to {method!r} (id={req_id!r}); "
                        f"stderr={self.stderr_text()!r}"
                    )
                raise TimeoutError(
                    f"Timed out waiting for MCP response to {method!r}; stderr={self.stderr_text()!r}"
                )
            msg = json.loads(line)
            if isinstance(msg, dict):
                if "id" not in msg or msg.get("id") is None:
                    self.notifications.append(msg)
                    continue
                if msg.get("id") == req_id:
                    return msg

    def notify(self, method: str, params: dict | None = None) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def raw_line(self, line: str, timeout: float = 2.0) -> str | None:
        assert self.proc is not None and self.proc.stdin is not None
        text = line if line.endswith("\n") else line + "\n"
        self.proc.stdin.write(text.encode("utf-8"))
        self.proc.stdin.flush()
        return self._read_stdout_line(timeout=timeout)

    def call_tool(self, name: str, arguments: dict | None = None) -> dict:
        resp = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        if "error" in resp:
            raise RuntimeError(f"MCP protocol error for tool {name!r}: {resp['error']}")
        return resp["result"]

    def stderr_text(self) -> str:
        with self._stderr_lock:
            return "".join(self._stderr_chunks)

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
        for stream in (self.proc.stdout, self.proc.stderr):
            try:
                if stream and not stream.closed:
                    stream.close()
            except Exception:
                pass
        self.proc = None


class StudioHttpClient:
    """Pure-stdlib HTTP/REST/SSE client for the zoe-voice Studio server."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return f"{self.base_url}{path if path.startswith('/') else '/' + path}"

    def get_json(self, path: str) -> dict:
        req = urllib.request.Request(self._url(path), method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def post_json(self, path: str, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._url(path),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_bytes(self, path: str) -> bytes:
        req = urllib.request.Request(self._url(path), method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def read_sse_first_event(self, path: str = "/api/events", timeout: float = 5.0) -> str:
        req = urllib.request.Request(
            self._url(path),
            headers={"Accept": "text/event-stream"},
            method="GET",
        )
        lines: list[str] = []
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    if any(l.startswith("data:") for l in lines):
                        break
                    lines.clear()
                    continue
                if line.startswith(":"):
                    continue
                lines.append(line)
        return "\n".join(lines)


def assert_valid_wav(
    path_or_bytes: Path | bytes,
    min_duration_s: float = 0.05,
    max_peak: float = 1.05,
    expected_channels: int | None = None,
    allow_dc: bool = False,
    min_rms: float = 1e-4,
) -> dict:
    """Read a WAV file or bytes via soundfile and assert audio integrity."""
    src: Any = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else str(path_or_bytes)
    data, sr = sf.read(src, dtype="float32", always_2d=True)
    frames, channels = int(data.shape[0]), int(data.shape[1])
    assert sr > 0, f"Invalid sample rate: {sr}"
    assert frames > 0, "WAV has zero frames"
    assert np.all(np.isfinite(data)), "WAV contains NaN or Inf"
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
    std = float(np.std(data, dtype=np.float64))
    duration_s = float(frames) / float(sr)
    assert peak <= max_peak, f"Peak {peak:.4f} exceeds max_peak {max_peak}"
    if max_peak <= 1.05:
        clipped_frac = float(np.mean(np.abs(data) >= 0.999))
        assert clipped_frac <= 0.05, (
            f"Sustained hard-clipping detected: {clipped_frac:.2%} of samples >= 0.999"
        )
    assert rms > min_rms, f"WAV RMS {rms:.6g} <= min_rms {min_rms} (silence or click)"
    if not allow_dc:
        assert std > 1e-4, f"WAV std {std:.6g} <= 1e-4 (pure DC)"
    assert duration_s >= min_duration_s, f"Duration {duration_s:.4f}s < {min_duration_s}s"
    if expected_channels is not None:
        assert channels == expected_channels, f"Expected {expected_channels} channels, got {channels}"
    return {
        "sr": int(sr),
        "frames": frames,
        "channels": channels,
        "duration_s": duration_s,
        "peak": peak,
        "rms": rms,
    }


def assert_valid_midi(
    path: Path,
    expected_fmt: int | None = None,
    expected_tpb: int | None = None,
    allow_empty: bool = False,
) -> mido.MidiFile:
    """Validate a Standard MIDI file via mido and return the parsed MidiFile."""
    assert path.is_file(), f"Missing MIDI file: {path}"
    assert path.stat().st_size > 0, f"Empty MIDI file: {path}"
    mid = mido.MidiFile(str(path))
    assert len(mid.tracks) >= 1, "MIDI file has no tracks"
    if not allow_empty:
        meaningful = [
            m
            for tr in mid.tracks
            for m in tr
            if (not m.is_meta)
            or m.type in ("set_tempo", "lyrics", "text", "marker", "time_signature", "key_signature")
        ]
        assert len(meaningful) >= 1, "MIDI file has no note/CC/lyric/marker/tempo events (empty track)"
    if expected_fmt is not None:
        assert mid.type == expected_fmt, f"Expected SMF format {expected_fmt}, got {mid.type}"
    if expected_tpb is not None:
        assert mid.ticks_per_beat == expected_tpb, f"Expected TPB {expected_tpb}, got {mid.ticks_per_beat}"
    return mid


def snapshot_dir_stat(
    root: Path, *, ignore_dirs: tuple[str, ...] = ()
) -> dict[str, tuple[int, int]]:
    """Record relative paths and (st_mtime_ns, st_size) using stat only (never opening files)."""
    snap: dict[str, tuple[int, int]] = {}
    if not root.exists():
        return snap
    ignore_set = set(ignore_dirs)
    for cur_root, dirnames, filenames in os.walk(root, followlinks=False):
        if ignore_set:
            dirnames[:] = [d for d in dirnames if d not in ignore_set]
        cur_root_p = Path(cur_root)
        for name in sorted(dirnames) + sorted(filenames):
            p = cur_root_p / name
            st = p.lstat()
            snap[str(p.relative_to(root))] = (int(st.st_mtime_ns), int(st.st_size))
    return snap
