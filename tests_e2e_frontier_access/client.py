"""Pure-stdlib HTTP client, scratch isolation, and cleanup helpers for E2E tests."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

COWBOY_HOME = Path("/home/cowboy")
CHROME_EXECUTABLE = "/usr/bin/google-chrome"
SCRATCH_PREFIX = ".zoe_e2e_scratch_"
MOCK_PREFIX = ".zoe_e2e_mock_"

DEFAULT_VOICE_URL = "http://127.0.0.1:8767"
DEFAULT_FRONTIER_URL = "http://127.0.0.1:8780"
DEFAULT_FAST_TIMEOUT = 20.0
DEFAULT_SLOW_TIMEOUT = 210.0


@dataclass(frozen=True)
class E2EConfig:
    voice_url: str
    frontier_url: str
    fast_timeout: float
    slow_timeout: float


def get_config() -> E2EConfig:
    """Read live or --self-test endpoint configuration dynamically from environment."""
    voice_url = os.environ.get("ZOE_VOICE_URL", DEFAULT_VOICE_URL).rstrip("/")
    frontier_url = os.environ.get("ZOE_FRONTIER_URL", DEFAULT_FRONTIER_URL).rstrip("/")
    slow_timeout = float(os.environ.get("ZOE_E2E_TIMEOUT", str(DEFAULT_SLOW_TIMEOUT)))
    fast_timeout = float(os.environ.get("ZOE_E2E_FAST_TIMEOUT", str(DEFAULT_FAST_TIMEOUT)))
    return E2EConfig(
        voice_url=voice_url,
        frontier_url=frontier_url,
        fast_timeout=fast_timeout,
        slow_timeout=slow_timeout,
    )


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    text: str
    json_data: Any


def _decode_response(status: int, raw_headers: Any, body: bytes) -> HttpResponse:
    headers = {str(k).lower(): str(v) for k, v in dict(raw_headers).items()}
    text = body.decode("utf-8", errors="replace")
    json_data: Any = None
    if text.strip():
        try:
            json_data = json.loads(text)
        except json.JSONDecodeError:
            json_data = None
    return HttpResponse(
        status=int(status),
        headers=headers,
        body=body,
        text=text,
        json_data=json_data,
    )


class FrontierHttpClient:
    """Pure-stdlib HTTP client built on urllib.request and raw sockets."""

    def __init__(self, base_url: str, default_timeout: float = DEFAULT_FAST_TIMEOUT) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_timeout = float(default_timeout)

    def _full_url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        if not path.startswith("/"):
            path = "/" + path
        return self.base_url + path

    def get(self, path: str, timeout: float | None = None) -> HttpResponse:
        url = self._full_url(path)
        req = urllib.request.Request(url, method="GET")
        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                return _decode_response(resp.status, resp.headers, resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read()
            return _decode_response(exc.code, exc.headers, body)

    def post_json(
        self,
        path: str,
        payload: Any,
        timeout: float | None = None,
    ) -> HttpResponse:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self.post_raw(
            path,
            raw,
            headers={"Content-Type": "application/json; charset=utf-8"},
            timeout=timeout,
        )

    def post_raw(
        self,
        path: str,
        raw_bytes: bytes,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        url = self._full_url(path)
        req_headers = dict(headers or {})
        req = urllib.request.Request(url, data=raw_bytes, headers=req_headers, method="POST")
        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                return _decode_response(resp.status, resp.headers, resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read()
            return _decode_response(exc.code, exc.headers, body)
        except http.client.HTTPException as exc:
            raise AssertionError(f"Malformed HTTP response from {url}: {exc}") from exc

    def raw_socket_post(
        self,
        path: str,
        raw_http_headers: list[str],
        body: bytes = b"",
        timeout: float | None = None,
    ) -> HttpResponse:
        """Send a raw HTTP/1.1 POST request (e.g. missing Content-Length) over TCP."""
        parsed = urllib.parse.urlparse(self._full_url(path))
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        target = parsed.path or "/"
        if parsed.query:
            target = f"{target}?{parsed.query}"

        lines = [f"POST {target} HTTP/1.1", f"Host: {host}:{port}"]
        lines.extend(raw_http_headers)
        lines.append("Connection: close")
        wire = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body

        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        chunks: list[bytes] = []
        with socket.create_connection((host, port), timeout=effective_timeout) as sock:
            sock.settimeout(effective_timeout)
            sock.sendall(wire)
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)

        raw_resp = b"".join(chunks)
        sep = raw_resp.find(b"\r\n\r\n")
        if sep == -1:
            raise AssertionError(f"Invalid raw HTTP response from {host}:{port}: {raw_resp!r}")
        head_bytes = raw_resp[:sep]
        resp_body = raw_resp[sep + 4 :]

        head_lines = head_bytes.decode("iso-8859-1").split("\r\n")
        status_parts = head_lines[0].split(" ", 2)
        status_code = int(status_parts[1])
        resp_headers: dict[str, str] = {}
        for line in head_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        if resp_headers.get("transfer-encoding", "").lower() == "chunked":
            resp_body = _decode_chunked(resp_body)

        return _decode_response(status_code, resp_headers, resp_body)


def _decode_chunked(data: bytes) -> bytes:
    out = bytearray()
    idx = 0
    while idx < len(data):
        crlf = data.find(b"\r\n", idx)
        if crlf == -1:
            break
        size_token = data[idx:crlf].split(b";", 1)[0].strip()
        if not size_token:
            break
        chunk_len = int(size_token, 16)
        idx = crlf + 2
        if chunk_len == 0:
            break
        out.extend(data[idx : idx + chunk_len])
        idx += chunk_len + 2
    return bytes(out)


class EphemeralCowboyScratch:
    """Isolated scratch directory under /home/cowboy/ (strictly outside /tmp)."""

    def __init__(self) -> None:
        token = f"{SCRATCH_PREFIX}{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.root = (COWBOY_HOME / token).resolve()
        if str(self.root).startswith("/tmp"):
            raise RuntimeError(f"Scratch root must be outside /tmp: {self.root}")
        self.root.mkdir(parents=True, exist_ok=False)

    def path(self, *parts: str) -> Path:
        candidate = (self.root.joinpath(*parts)).resolve()
        if self.root != candidate and self.root not in candidate.parents:
            raise ValueError(f"Path escapes scratch root: {candidate}")
        return candidate

    def tilde_path(self, *parts: str) -> str:
        target = self.path(*parts)
        rel = target.relative_to(COWBOY_HOME)
        return f"~/{rel.as_posix()}"

    def cleanup(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=False)
        if self.root.exists():
            raise AssertionError(f"Failed to remove scratch directory: {self.root}")


def terminate_pid_if_alive(pid: int | None) -> None:
    """Terminate a spawned desktop/browser PID if still alive."""
    if not isinstance(pid, int) or pid <= 0:
        return
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    except PermissionError:
        return

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)

    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def find_leftover_e2e_artifacts() -> list[Path]:
    """Check /home/cowboy top-level for any leftover .zoe_e2e_scratch_* or .zoe_e2e_mock_* dirs."""
    leftovers: list[Path] = []
    if not COWBOY_HOME.exists():
        return leftovers
    for entry in COWBOY_HOME.iterdir():
        name = entry.name
        if name.startswith(SCRATCH_PREFIX) or name.startswith(MOCK_PREFIX):
            leftovers.append(entry)
    return sorted(leftovers)


class FrontierTestCase(unittest.TestCase):
    """Base TestCase providing HTTP clients, scratch fixtures, and PID cleanup."""

    def setUp(self) -> None:
        super().setUp()
        self.cfg = get_config()
        self.voice_client = FrontierHttpClient(
            self.cfg.voice_url,
            default_timeout=self.cfg.fast_timeout,
        )
        self.frontier_client = FrontierHttpClient(
            self.cfg.frontier_url,
            default_timeout=self.cfg.fast_timeout,
        )

    def make_scratch(self) -> EphemeralCowboyScratch:
        scratch = EphemeralCowboyScratch()
        self.addCleanup(scratch.cleanup)
        return scratch

    def track_pid(self, pid: int | None) -> None:
        if isinstance(pid, int) and pid > 0:
            self.addCleanup(terminate_pid_if_alive, pid)

    def assert_valid_spoken_field(self, data: dict[str, Any]) -> str:
        spoken = data.get("spoken_reply")
        if not isinstance(spoken, str) or not spoken.strip():
            spoken = data.get("spoken_text")
        self.assertIsInstance(
            spoken,
            str,
            f"Expected string 'spoken_reply' or 'spoken_text' in {data!r}",
        )
        assert isinstance(spoken, str)
        return spoken

    def assert_error_json(
        self,
        resp: HttpResponse,
        allowed_statuses: tuple[int, ...],
        require_ok_false: bool = True,
    ) -> dict[str, Any]:
        self.assertIn(
            resp.status,
            allowed_statuses,
            f"Unexpected HTTP status {resp.status}, expected {allowed_statuses}; body={resp.text!r}",
        )
        self.assertIsInstance(
            resp.json_data,
            dict,
            f"Expected JSON object error response, got {resp.text!r}",
        )
        data: dict[str, Any] = resp.json_data
        if require_ok_false:
            self.assertIs(data.get("ok"), False, f"Expected ok=False in {data!r}")
        err = data.get("error")
        stderr = data.get("stderr")
        result = data.get("result")
        has_err_str = isinstance(err, str) and len(err.strip()) > 0
        has_err_dict = (
            isinstance(err, dict)
            and len(err) > 0
            and (
                (isinstance(err.get("message"), str) and len(err["message"].strip()) > 0)
                if ("code" in err or "message" in err)
                else any(isinstance(v, str) and len(v.strip()) > 0 for v in err.values())
            )
        )
        has_stderr_str = isinstance(stderr, str) and len(stderr.strip()) > 0
        has_mcp_is_error = isinstance(result, dict) and result.get("isError") is True
        self.assertTrue(
            has_err_str or has_err_dict or has_stderr_str or has_mcp_is_error,
            f"Expected non-empty error/stderr string, JSON-RPC error dict, or result.isError=True in {data!r}",
        )
        return data

    def build_playwright_check_script(self, target_url: str) -> str:
        """Build a headless Google Chrome Playwright script matching host constraints."""
        url_json = json.dumps(target_url)
        chrome_json = json.dumps(CHROME_EXECUTABLE)
        return (
            "const { chromium } = require('playwright');\n"
            "(async () => {\n"
            "  const browser = await chromium.launch({\n"
            f"    executablePath: {chrome_json},\n"
            "    headless: true,\n"
            "    args: ['--no-sandbox']\n"
            "  });\n"
            "  try {\n"
            "    const page = await browser.newPage();\n"
            f"    await page.goto({url_json}, {{ waitUntil: 'domcontentloaded' }});\n"
            "    const title = await page.title();\n"
            "    const text = await page.evaluate(() => document.body ? document.body.innerText : '');\n"
            "    console.log(JSON.stringify({ ok: true, title, snippet: text.slice(0, 400) }));\n"
            "  } finally {\n"
            "    await browser.close();\n"
            "  }\n"
            "})();\n"
        )
