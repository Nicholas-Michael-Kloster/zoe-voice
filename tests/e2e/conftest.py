"""Shared pytest configuration and opaque-box E2E fixtures for zoe-voice."""
from __future__ import annotations

import threading
from pathlib import Path

import pytest

from .helpers import McpStdioClient, REPO_ROOT


def pytest_configure(config: pytest.Config) -> None:
    markers = [
        "tier1: Primary happy-path E2E checks",
        "tier2: Boundary, edge-case, and error-handling E2E checks",
        "tier3: Pairwise cross-feature E2E checks",
        "tier4: Real-world end-to-end scenario tests",
        "baseline: Pre-existing baseline functionality before M1-M4",
        "m1: Milestone 1 core creative DSP and phonetics",
        "m2: Milestone 2 Atari ST and Standard MIDI workflows",
        "m3: Milestone 3 stdio JSON-RPC 2.0 MCP server",
        "m4: Milestone 4 interactive Studio UI/API and CLI subcommands",
        "playwright: Headless Chrome browser UI tests",
    ]
    for marker in markers:
        config.addinivalue_line("markers", marker)


@pytest.fixture
def isolated_zoe_home(tmp_path: Path) -> Path:
    """Create an isolated ZOE_VOICE_HOME directory that never touches REPO_ROOT."""
    home = tmp_path / "zoe_home"
    for sub in ("voices", "samples", "demos"):
        (home / sub).mkdir(parents=True, exist_ok=True)
    for ro_sub in ("models", "consent"):
        src = REPO_ROOT / ro_sub
        dst = home / ro_sub
        if src.exists() and not dst.exists():
            dst.symlink_to(src, target_is_directory=True)
    return home


@pytest.fixture
def studio_server(isolated_zoe_home: Path):
    """Start the Studio HTTP server on an ephemeral 127.0.0.1 port and yield its base URL."""
    from zoe_voice.studio import create_studio_server

    srv = create_studio_server(host="127.0.0.1", port=0, state_dir=isolated_zoe_home)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


@pytest.fixture
def mcp_client(isolated_zoe_home: Path):
    """Yield an open McpStdioClient bound to an isolated ZOE_VOICE_HOME."""
    with McpStdioClient(zoe_home=isolated_zoe_home) as client:
        yield client
