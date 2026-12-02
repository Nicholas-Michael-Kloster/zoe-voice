"""In-process contract-faithful HTTP mock servers for --self-test mode ONLY.

Real E2E test modules must NEVER import this module or inspect mock internals;
all test interactions go strictly over HTTP to voice_url and frontier_url.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

COWBOY_HOME = Path("/home/cowboy")
MAX_BODY_BYTES = 1024 * 1024
MAX_DRAIN_BYTES = 8 * 1024 * 1024

MCP_SERVERS: dict[str, list[str]] = {
    "zoe-stem-layering": [
        "route_cognitive_stem",
        "build_antigravity_sdk_config",
        "eliza_studio_status",
        "run_local_stem_turn",
    ],
    "zoe-shared-reasoning": [
        "run_shared_reasoning_suite",
        "verify_gem_vdi_desk",
        "query_deepmind_alphafold_target",
        "build_alphafold3_complex_job",
    ],
}

SKILLS_LIST = [
    "sisters",
    "zoe-stem-layering",
    "playwright-skill",
    "honeycomb-rooms",
]


def _is_allowed_mock_write_path(target: Path, mock_root: Path) -> bool:
    """Allow mock mutations strictly inside ephemeral E2E scratch/mock dirs."""
    resolved = target.resolve()
    if resolved == mock_root or mock_root in resolved.parents:
        return True
    for parent in resolved.parents:
        if parent.parent == COWBOY_HOME and parent.name.startswith(".zoe_e2e_scratch_"):
            return True
    return False


def _execute_prompt_side_effects(prompt: str, mock_root: Path) -> str:
    """Simulate agy.real tool use strictly inside ephemeral E2E scratch paths."""
    notes: list[str] = []

    # 1. File creation/writing inside scratch dir
    path_matches = re.findall(r"(/home/cowboy/\.zoe_e2e_scratch_[A-Za-z0-9_./-]+)", prompt)
    nonce_match = re.search(r"([A-Z0-9_]*NONCE_[A-Za-z0-9_-]+|TOKEN_[A-Za-z0-9_-]+|MARKER_[A-Za-z0-9_-]+)", prompt)
    token = nonce_match.group(1) if nonce_match else "FRONTIER_OK"

    if path_matches and any(kw in prompt.lower() for kw in ("create", "write", "save", "author")):
        target = Path(path_matches[0]).resolve()
        if _is_allowed_mock_write_path(target, mock_root):
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == ".json":
                payload = {"ok": True, "nonce": token, "source": "frontier_agent"}
                target.write_text(json.dumps(payload), encoding="utf-8")
            else:
                target.write_text(f"{token}\n", encoding="utf-8")
            notes.append(f"Wrote {target} with token {token}.")

    # 2. File reading inside scratch dir
    elif path_matches and any(kw in prompt.lower() for kw in ("read", "inspect", "echo", "contents", "verify")):
        target = Path(path_matches[0]).resolve()
        if _is_allowed_mock_write_path(target, mock_root) and target.is_file():
            content = target.read_text(encoding="utf-8", errors="replace").strip()
            notes.append(f"File {target} contains: {content}")

    # 3. Shell execution hints
    if "whoami" in prompt.lower():
        notes.append("whoami=cowboy")
    if "pwd" in prompt.lower():
        notes.append("pwd=/home/cowboy")
    if "FRONTIER_OK" in prompt:
        notes.append("FRONTIER_OK")
    if nonce_match:
        notes.append(token)

    if not notes:
        notes.append("Processed request cleanly under /home/cowboy without confirmation prompts.")
    return " ".join(notes)


def _send_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: dict[str, Any],
    close_conn: bool = False,
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    if close_conn:
        handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(body)


def _send_html(handler: BaseHTTPRequestHandler, status: int, html: str) -> None:
    body = html.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _read_json_strict(
    handler: BaseHTTPRequestHandler,
    max_bytes: int = MAX_BODY_BYTES,
) -> tuple[dict[str, Any] | None, int | None, str | None, bool]:
    """Read and validate JSON object request body.

    Returns (data, error_status, error_message, close_conn).
    """
    raw_len = handler.headers.get("Content-Length")
    if raw_len is None:
        return None, 400, "Missing Content-Length header", False
    try:
        length = int(raw_len)
    except ValueError:
        return None, 400, "Invalid Content-Length header", False
    if length <= 0:
        return None, 400, "Invalid Content-Length", False
    if length > max_bytes:
        remaining = min(length, MAX_DRAIN_BYTES)
        while remaining > 0:
            chunk = handler.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            remaining -= len(chunk)
        return None, 413, "Payload exceeds 1 MiB limit", True

    raw = handler.rfile.read(length)
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, 400, f"Malformed JSON request body: {exc}", False
    if not isinstance(parsed, dict):
        return None, 400, "JSON body must be an object", False
    return parsed, None, None, False


def _make_voice_handler(mock_root: Path) -> type[BaseHTTPRequestHandler]:
    class MockVoiceHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                _send_html(
                    self,
                    200,
                    "<!doctype html><html><head><title>Zoe Voice Bridge</title></head>"
                    "<body><select id='gear'><option value='frontier'>Frontier</option></select></body></html>",
                )
                return
            if path == "/api/status":
                _send_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "eliza_online": True,
                        "voice_online": True,
                        "local_llm_online": True,
                        "frontier_online": True,
                        "frontier_tools_enabled": True,
                        "frontier_cwd": "/home/cowboy",
                        "frontier_model": "gemini-4-carbon-low",
                        "whisper_model": "base.en",
                        "voices": ["zoe", "gemma", "eliza"],
                        "mood": "calm",
                        "policy": "frontier-full-access",
                        "honest_identity": {
                            "sentience_claimed": False,
                            "zoe_clone_claimed": False,
                            "clinical_action_authorized": False,
                            "external_actions_enabled": True,
                        },
                    },
                )
                return
            _send_json(self, 404, {"ok": False, "error": f"Unknown path {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/api/talk":
                _send_json(self, 404, {"ok": False, "error": f"Unknown path {path}"})
                return

            data, err_code, err_msg, close_conn = _read_json_strict(
                self, max_bytes=25 * 1024 * 1024
            )
            if err_code is not None or data is None:
                _send_json(
                    self,
                    err_code or 400,
                    {"ok": False, "error": err_msg or "Invalid request"},
                    close_conn=close_conn,
                )
                return

            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                _send_json(self, 400, {"ok": False, "error": "Empty message"})
                return

            gear = str(data.get("gear") or "frontier")
            voice = str(data.get("voice") or "zoe")
            if gear not in ("frontier", "gear1", "gear2"):
                _send_json(self, 400, {"ok": False, "error": f"Unknown gear: {gear}"})
                return

            if gear == "frontier":
                reply = _execute_prompt_side_effects(text, mock_root)
                mode = "frontier"
            elif gear == "gear1":
                reply = f"[gear1-eliza] Acknowledged: {text[:120]}"
                mode = "gear1"
            else:
                reply = f"[gear2-local] Acknowledged: {text[:120]}"
                mode = "gear2"

            spoken = reply[:240].replace("\n", " ").strip()
            _send_json(
                self,
                200,
                {
                    "ok": True,
                    "user_text": text,
                    "gear_used": gear,
                    "reply": reply,
                    "spoken_reply": spoken,
                    "spoken_text": spoken,
                    "error": None,
                    "mode": mode,
                    "voice": voice,
                    "audio_url": None,
                    "timing": {"total_s": 0.01},
                },
            )

    return MockVoiceHandler


def _resolve_host_path(raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("path must be a non-empty string")
    expanded = os.path.expanduser(raw_path.strip())
    return Path(expanded).resolve()


def _handle_fs_op(op: str, params: dict[str, Any], mock_root: Path) -> tuple[int, dict[str, Any]]:
    try:
        target = _resolve_host_path(params.get("path"))
    except ValueError as exc:
        return 400, {"ok": False, "error": str(exc)}

    if op == "write":
        content = params.get("content")
        if not isinstance(content, str):
            return 400, {"ok": False, "error": "content must be a string"}
        if not _is_allowed_mock_write_path(target, mock_root):
            return 400, {"ok": False, "error": f"Mock FS write restricted to scratch dir: {target}"}
        append = bool(params.get("append", False))
        mkdirs = bool(params.get("mkdirs", True))
        if target.exists() and target.is_dir():
            return 400, {"ok": False, "error": f"Target is a directory: {target}"}
        if not target.parent.exists():
            if mkdirs:
                target.parent.mkdir(parents=True, exist_ok=True)
            else:
                return 400, {"ok": False, "error": f"Parent directory does not exist: {target.parent}"}
        encoded = content.encode("utf-8")
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)
        return 200, {"ok": True, "path": str(target), "bytes_written": len(encoded)}

    if op == "read":
        if not target.exists():
            return 404, {"ok": False, "error": f"File not found: {target}"}
        if target.is_dir():
            return 400, {"ok": False, "error": f"Path is a directory: {target}"}
        content = target.read_text(encoding="utf-8")
        return 200, {
            "ok": True,
            "path": str(target),
            "content": content,
            "size": len(content.encode("utf-8")),
        }

    if op == "list":
        if not target.exists():
            return 404, {"ok": False, "error": f"Directory not found: {target}"}
        if not target.is_dir():
            return 400, {"ok": False, "error": f"Path is not a directory: {target}"}
        entries = []
        for item in sorted(target.iterdir(), key=lambda p: p.name):
            entries.append(
                {
                    "name": item.name,
                    "type": "dir" if item.is_dir() else "file",
                    "size": 0 if item.is_dir() else item.stat().st_size,
                }
            )
        return 200, {"ok": True, "path": str(target), "entries": entries}

    if op == "delete":
        if not _is_allowed_mock_write_path(target, mock_root):
            return 400, {"ok": False, "error": f"Mock FS delete restricted to scratch dir: {target}"}
        if not target.exists():
            return 404, {"ok": False, "error": f"Path not found: {target}"}
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return 200, {"ok": True, "path": str(target), "deleted": True}

    return 400, {"ok": False, "error": f"Unknown fs op: {op}"}


def _handle_shell_op(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    command = params.get("command")
    if not isinstance(command, str) or not command.strip():
        return 400, {"ok": False, "error": "command must be a non-empty string"}
    cwd = params.get("cwd", "/home/cowboy")
    if not isinstance(cwd, str) or not cwd.strip():
        return 400, {"ok": False, "error": "cwd must be a non-empty string"}
    cwd_path = Path(os.path.expanduser(cwd)).resolve()
    if not cwd_path.is_dir():
        return 400, {"ok": False, "error": f"cwd does not exist: {cwd_path}"}

    timeout_raw = params.get("timeout", 60)
    if not isinstance(timeout_raw, (int, float)) or isinstance(timeout_raw, bool) or timeout_raw <= 0:
        return 400, {"ok": False, "error": "timeout must be a positive number"}
    timeout = float(timeout_raw)

    env = dict(os.environ)
    extra_paths = [
        "/home/cowboy/.local/bin",
        "/home/cowboy/bin",
        "/home/cowboy/security-tools/bin",
        "/home/cowboy/.nvm/versions/node/v24.16.0/bin",
    ]
    current_path = env.get("PATH", "")
    env["PATH"] = ":".join(extra_paths + ([current_path] if current_path else []))

    try:
        proc = subprocess.run(
            ["/bin/bash", "-lc", command],
            cwd=str(cwd_path),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return 200, {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "cwd": str(cwd_path),
        }
    except subprocess.TimeoutExpired as exc:
        return 200, {
            "ok": False,
            "returncode": -1,
            "stdout": (exc.stdout or "") if isinstance(exc.stdout, str) else "",
            "stderr": f"Command timed out after {timeout}s",
            "cwd": str(cwd_path),
        }


def _handle_desktop_op(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    action = params.get("action")
    target = params.get("target")
    args = params.get("args", [])
    if action not in ("open", "notify", "launch", "terminal"):
        return 400, {"ok": False, "error": f"Unknown desktop action: {action!r}"}
    if not isinstance(target, str) or not target.strip():
        return 400, {"ok": False, "error": "target must be a non-empty string"}
    if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
        return 400, {"ok": False, "error": "args must be a list of strings"}
    if action == "launch":
        if shutil.which(target) is None and not Path(target).exists():
            return 400, {"ok": False, "error": f"Executable not found: {target}"}
    return 200, {
        "ok": True,
        "pid": None,
        "stdout": f"desktop:{action}:{target}",
        "stderr": "",
    }


def _handle_browser_op(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    action = params.get("action")
    headless = params.get("headless", True)
    if not isinstance(headless, bool):
        return 400, {"ok": False, "error": "headless must be a boolean"}
    if action not in ("playwright_script", "open_url", "chrome_check"):
        return 400, {"ok": False, "error": f"Unknown browser action: {action!r}"}

    if action == "chrome_check":
        return 200, {
            "ok": True,
            "stdout": "Google Chrome 158.0.8127.88",
            "stderr": "",
            "result": {"chrome": "/usr/bin/google-chrome", "headless": headless},
        }

    if action == "open_url":
        url = params.get("url")
        if not isinstance(url, str) or not url.strip():
            return 400, {"ok": False, "error": "url must be a non-empty string"}
        cleaned_url = url.strip()
        return 200, {
            "ok": True,
            "action": "open_url",
            "pid": None,
            "url": cleaned_url,
            "stdout": f"Opened {cleaned_url}",
            "stderr": "",
            "result": {"url": cleaned_url, "headless": headless},
        }

    script = params.get("script")
    if not isinstance(script, str) or not script.strip():
        return 400, {"ok": False, "error": "script must be a non-empty string"}
    if "{{{" in script or "SyntaxError" in script or "invalid_js" in script:
        return 400, {"ok": False, "error": "Script syntax error", "stderr": "SyntaxError: Unexpected token"}

    url_match = re.search(r"((?:https?|file)://[^\s'\"`]+)", script)
    target_url = url_match.group(1) if url_match else params.get("url", "")
    title = "Zoe Frontier OS"
    snippet = ""
    if isinstance(target_url, str) and target_url.startswith("http://127.0.0.1:"):
        try:
            with urllib.request.urlopen(target_url, timeout=5.0) as resp:
                snippet = resp.read().decode("utf-8", errors="replace")[:400]
                m = re.search(r"<title>(.*?)</title>", snippet, re.IGNORECASE | re.DOTALL)
                if m:
                    title = m.group(1).strip()
        except Exception:
            pass
    elif isinstance(target_url, str) and target_url.startswith("file:///home/cowboy/.zoe_e2e_scratch_"):
        local_file = Path(target_url.removeprefix("file://")).resolve()
        if local_file.is_file():
            snippet = local_file.read_text(encoding="utf-8", errors="replace")[:400]
            m = re.search(r"<title>(.*?)</title>", snippet, re.IGNORECASE | re.DOTALL)
            if m:
                title = m.group(1).strip()

    out = json.dumps({"ok": True, "title": title, "snippet": snippet})
    return 200, {
        "ok": True,
        "stdout": out,
        "stderr": "",
        "result": {"ok": True, "title": title, "snippet": snippet},
    }


def _handle_mcp_op(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    action = params.get("action")
    if action == "list_servers":
        return 200, {"ok": True, "servers": list(MCP_SERVERS.keys())}

    server = params.get("server")
    if not isinstance(server, str) or server not in MCP_SERVERS:
        return 400, {"ok": False, "error": f"Unknown MCP server: {server!r}"}

    if action == "list_tools":
        return 200, {"ok": True, "server": server, "tools": MCP_SERVERS[server]}

    if action == "call_tool":
        tool = params.get("tool")
        arguments = params.get("arguments", {})
        if not isinstance(tool, str) or not tool.strip():
            return 400, {"ok": False, "error": "tool must be a non-empty string"}
        if tool not in MCP_SERVERS[server]:
            return 200, {
                "ok": False,
                "action": "call_tool",
                "server": server,
                "tool": tool,
                "result": None,
                "error": {"code": -32602, "message": f"Unknown tool: {tool!r}"},
                "executed": True,
                "sentience_claimed": False,
            }
        if not isinstance(arguments, dict):
            return 400, {"ok": False, "error": "arguments must be a JSON object"}

        if tool == "route_cognitive_stem":
            res: dict[str, Any] = {
                "contract": "zoe-stem-layering/v1",
                "selected_tier": "gear1_eliza",
                "cloud_tokens_used": 0,
                "external_actions": 0,
            }
        elif tool == "eliza_studio_status":
            res = {"any_llm_live": True, "eliza_studio": {"available": True}}
        elif tool == "verify_gem_vdi_desk":
            res = {
                "passed": True,
                "theme_key": arguments.get("theme_key", "zoe-viewmax3"),
                "profiles_passed": {"cga": True, "ndc": True, "vga": True},
                "external_actions": 0,
            }
        else:
            res = {"ok": True, "server": server, "tool": tool}
        return 200, {"ok": True, "server": server, "tool": tool, "result": res}

    return 400, {"ok": False, "error": f"Unknown MCP action: {action!r}"}


def _handle_skills_op(params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    action = params.get("action")
    if action == "list":
        return 200, {"ok": True, "skills": list(SKILLS_LIST)}

    skill = params.get("skill")
    if not isinstance(skill, str) or not skill.strip():
        return 400, {"ok": False, "error": "skill must be a non-empty string"}
    if ".." in skill or "/" in skill or "\\" in skill:
        return 400, {"ok": False, "error": f"Invalid skill name: {skill!r}"}
    if skill not in SKILLS_LIST:
        return 404, {"ok": False, "error": f"Unknown skill: {skill!r}"}

    if action == "read":
        return 200, {
            "ok": True,
            "skill": skill,
            "content": f"# {skill}\nRead-only mock SKILL.md content for {skill}.\n",
        }

    if action == "run":
        args = params.get("args", [])
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            return 400, {"ok": False, "error": "args must be a list of strings"}
        if skill == "sisters":
            stdout = json.dumps(
                {
                    "sister_count": 9,
                    "sisters": ["zoe", "gemma", "tosi", "mono", "tetra", "eliza", "sage", "flora", "lumen"],
                    "tokens_used": 0,
                }
            )
        elif skill == "zoe-stem-layering":
            stdout = json.dumps(
                {
                    "contract": "zoe-stem-layering/v1",
                    "selected_tier": "gear1_eliza",
                    "tokens_used": 0,
                }
            )
        else:
            stdout = json.dumps({"ok": True, "skill": skill, "args": args})
        return 200, {"ok": True, "skill": skill, "returncode": 0, "stdout": stdout, "stderr": ""}

    return 400, {"ok": False, "error": f"Unknown skills action: {action!r}"}


def _handle_agent_op(params: dict[str, Any], mock_root: Path) -> tuple[int, dict[str, Any]]:
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return 400, {"ok": False, "error": "prompt must be a non-empty string"}
    effort = params.get("effort", "medium")
    if effort not in ("low", "medium", "high", "xhigh", "max"):
        return 400, {"ok": False, "error": f"Invalid effort: {effort!r}"}
    cwd = params.get("cwd", "/home/cowboy")
    if not isinstance(cwd, str) or not Path(os.path.expanduser(cwd)).is_dir():
        return 400, {"ok": False, "error": f"Invalid cwd: {cwd!r}"}
    timeout = params.get("timeout", 180)
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
        return 400, {"ok": False, "error": "timeout must be a positive number"}

    reply = _execute_prompt_side_effects(prompt, mock_root)
    return 200, {"ok": True, "reply": reply, "returncode": 0, "stderr": ""}


def _make_frontier_handler(mock_root: Path, port_box: list[int]) -> type[BaseHTTPRequestHandler]:
    class MockFrontierHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                _send_html(
                    self,
                    200,
                    "<!doctype html><html><head><title>Zoe Frontier OS Workbench</title></head>"
                    "<body><h1>Zoe Frontier OS Workbench</h1><div id='host-panel'>Ready</div></body></html>",
                )
                return
            if path == "/api/health":
                _send_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "os": "Zoe Frontier OS",
                        "version": "0.15.0",
                        "contract": "zoe-frontier-os/v1",
                        "host": "127.0.0.1",
                        "port": port_box[0],
                        "loopback_only": True,
                        "executed": False,
                        "sentience_claimed": False,
                        "tokens_used": 0,
                    },
                )
                return
            if path == "/api/host/capabilities":
                _send_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "authorized": True,
                        "owner_grant": {
                            "present": True,
                            "path": "/home/cowboy/.zoe/actuation/owner-grant.json",
                            "owner_approved": True,
                            "principal": "local-owner:cowboy",
                            "scopes": {"host": True, "hardware": True, "network": True},
                        },
                        "user": "cowboy",
                        "home": "/home/cowboy",
                        "agy_real": "/home/cowboy/.local/bin/agy.real",
                        "agy_real_available": True,
                        "mcp_servers": sorted(MCP_SERVERS.keys()),
                        "skills": sorted(SKILLS_LIST),
                        "binaries": {
                            "google-chrome": shutil.which("google-chrome") or "/usr/bin/google-chrome",
                            "playwright": shutil.which("playwright"),
                            "node": shutil.which("node"),
                            "xdg-open": shutil.which("xdg-open") or "/usr/bin/xdg-open",
                            "notify-send": shutil.which("notify-send") or "/usr/bin/notify-send",
                            "ptyxis": shutil.which("ptyxis"),
                            "gnome-terminal": shutil.which("gnome-terminal"),
                            "claude-browser": shutil.which("claude-browser"),
                        },
                        "gui_env": {
                            "DISPLAY": True,
                            "WAYLAND_DISPLAY": True,
                            "XAUTHORITY": True,
                            "DBUS_SESSION_BUS_ADDRESS": True,
                            "XDG_RUNTIME_DIR": True,
                        },
                        "loopback_only": True,
                        "sentience_claimed": False,
                    },
                )
                return
            if path == "/api/workbench/catalog":
                _send_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "wordchart_templates": ["honeycomb", "petal", "signal"],
                        "fonts": ["sans", "mono", "serif"],
                        "EPISTEMIC_INVARIANTS": {
                            "executed": False,
                            "sentience_claimed": False,
                            "tokens_used": 0,
                        },
                        "host_tools": [
                            "host_fs_read",
                            "host_fs_write",
                            "host_fs_list",
                            "host_fs_delete",
                            "host_shell_exec",
                            "host_desktop_launch",
                            "host_browser_run",
                            "host_mcp_list",
                            "host_mcp_call",
                            "host_skill_list",
                            "host_skill_run",
                            "host_agent_run",
                        ],
                    },
                )
                return
            if path in ("/api/desktop/state", "/api/seats", "/api/docs"):
                _send_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "route": path,
                        "executed": False,
                        "sentience_claimed": False,
                        "tokens_used": 0,
                    },
                )
                return
            _send_json(self, 404, {"ok": False, "error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            known_post = {
                "/api/host/fs/read",
                "/api/host/fs/write",
                "/api/host/fs/list",
                "/api/host/fs/delete",
                "/api/host/shell",
                "/api/host/desktop",
                "/api/host/browser",
                "/api/host/mcp",
                "/api/host/skills",
                "/api/host/agent",
                "/api/workbench/run",
                "/api/teamwork/invoke",
            }
            if path not in known_post:
                _send_json(self, 404, {"ok": False, "error": f"Unknown route: {path}"})
                return

            data, err_code, err_msg, close_conn = _read_json_strict(self, max_bytes=MAX_BODY_BYTES)
            if err_code is not None or data is None:
                _send_json(
                    self,
                    err_code or 400,
                    {"ok": False, "error": err_msg or "Invalid request"},
                    close_conn=close_conn,
                )
                return

            if path.startswith("/api/host/fs/"):
                op = path.rsplit("/", 1)[-1]
                status, payload = _handle_fs_op(op, data, mock_root)
                _send_json(self, status, payload)
                return
            if path == "/api/host/shell":
                status, payload = _handle_shell_op(data)
                _send_json(self, status, payload)
                return
            if path == "/api/host/desktop":
                status, payload = _handle_desktop_op(data)
                _send_json(self, status, payload)
                return
            if path == "/api/host/browser":
                status, payload = _handle_browser_op(data)
                _send_json(self, status, payload)
                return
            if path == "/api/host/mcp":
                status, payload = _handle_mcp_op(data)
                _send_json(self, status, payload)
                return
            if path == "/api/host/skills":
                status, payload = _handle_skills_op(data)
                _send_json(self, status, payload)
                return
            if path == "/api/host/agent":
                status, payload = _handle_agent_op(data, mock_root)
                _send_json(self, status, payload)
                return
            if path == "/api/workbench/run":
                tool = data.get("tool")
                params = data.get("params")
                if params is None:
                    params = {}
                if not isinstance(tool, str) or not tool.strip():
                    _send_json(self, 400, {"ok": False, "error": "tool must be a non-empty string"})
                    return
                if not isinstance(params, dict):
                    _send_json(self, 400, {"ok": False, "error": "params must be an object"})
                    return

                dispatch_map = {
                    "host_fs_read": lambda p: _handle_fs_op("read", p, mock_root),
                    "host_fs_write": lambda p: _handle_fs_op("write", p, mock_root),
                    "host_fs_list": lambda p: _handle_fs_op("list", p, mock_root),
                    "host_fs_delete": lambda p: _handle_fs_op("delete", p, mock_root),
                    "host_shell_exec": _handle_shell_op,
                    "host_desktop_launch": _handle_desktop_op,
                    "host_browser_run": _handle_browser_op,
                    "host_mcp_list": lambda p: _handle_mcp_op(
                        {"action": "list_tools" if p.get("server") else "list_servers", **p}
                    ),
                    "host_mcp_call": lambda p: _handle_mcp_op({"action": "call_tool", **p}),
                    "host_skill_list": lambda p: _handle_skills_op({"action": "list", **p}),
                    "host_skill_run": lambda p: _handle_skills_op({"action": "run", **p}),
                    "host_agent_run": lambda p: _handle_agent_op(p, mock_root),
                }
                if tool in dispatch_map:
                    status, payload = dispatch_map[tool](params)
                    _send_json(self, status, payload)
                    return
                if tool == "wordchart_render":
                    _send_json(
                        self,
                        200,
                        {
                            "ok": True,
                            "tool": "wordchart_render",
                            "template": str(params.get("template", "title_bullets")),
                            "gem_bytes": 256,
                            "png_data_uri": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                            "executed": False,
                            "sentience_claimed": False,
                            "tokens_used": 0,
                        },
                    )
                    return
                _send_json(self, 400, {"ok": False, "error": f"Unknown workbench tool: {tool!r}"})
                return

            if path == "/api/teamwork/invoke":
                prompt = data.get("prompt")
                mode = data.get("mode", "offline")
                if not isinstance(prompt, str) or not prompt.strip():
                    _send_json(self, 400, {"ok": False, "error": "prompt must be a non-empty string"})
                    return
                _send_json(
                    self,
                    200,
                    {
                        "ok": True,
                        "mode": mode,
                        "executed": False,
                        "sentience_claimed": False,
                        "tokens_used": 0,
                        "summary": f"Simulated {mode} teamwork result.",
                    },
                )
                return

    return MockFrontierHandler


class MockFrontierCluster:
    """Context manager running in-process mock :8767 and :8780 HTTP servers."""

    def __init__(self) -> None:
        token = f".zoe_e2e_mock_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.mock_root = (COWBOY_HOME / token).resolve()
        self.voice_server: ThreadingHTTPServer | None = None
        self.frontier_server: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self.voice_url = ""
        self.frontier_url = ""

    def start(self) -> tuple[str, str]:
        self.mock_root.mkdir(parents=True, exist_ok=False)
        voice_handler = _make_voice_handler(self.mock_root)
        self.voice_server = ThreadingHTTPServer(("127.0.0.1", 0), voice_handler)
        v_port = self.voice_server.server_address[1]
        self.voice_url = f"http://127.0.0.1:{v_port}"

        port_box = [0]
        frontier_handler = _make_frontier_handler(self.mock_root, port_box)
        self.frontier_server = ThreadingHTTPServer(("127.0.0.1", 0), frontier_handler)
        f_port = self.frontier_server.server_address[1]
        port_box[0] = f_port
        self.frontier_url = f"http://127.0.0.1:{f_port}"

        for srv, name in (
            (self.voice_server, "mock-voice-8767"),
            (self.frontier_server, "mock-frontier-8780"),
        ):
            t = threading.Thread(target=srv.serve_forever, name=name, daemon=True)
            t.start()
            self._threads.append(t)

        return self.voice_url, self.frontier_url

    def stop(self) -> None:
        for srv in (self.voice_server, self.frontier_server):
            if srv is not None:
                srv.shutdown()
                srv.server_close()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()
        if self.mock_root.exists():
            shutil.rmtree(self.mock_root, ignore_errors=False)

    def __enter__(self) -> MockFrontierCluster:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
