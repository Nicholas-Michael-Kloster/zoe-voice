"""Tier 2 E2E Tests: Boundary, Negative & Corner Cases (36 tests = 6 per E1-E6)."""

from __future__ import annotations

import json
import uuid

from tests_e2e_frontier_access.client import FrontierTestCase


class TestTier2E1ProtocolAndValidationBoundaries(FrontierTestCase):
    """E1: Routing, JSON framing, payload limit, & catalog error boundaries (6 tests)."""

    def test_T2_E1_01_unknown_get_routes_return_404(self) -> None:
        f_resp = self.frontier_client.get("/api/nonexistent_route_xyz")
        self.assert_error_json(f_resp, (404,), require_ok_false=True)

        v_resp = self.voice_client.get("/api/nonexistent_route_xyz")
        self.assert_error_json(v_resp, (404,), require_ok_false=False)

    def test_T2_E1_02_unknown_post_routes_return_404(self) -> None:
        f_resp = self.frontier_client.post_json("/api/host/unknown_endpoint_xyz", {"a": 1})
        self.assert_error_json(f_resp, (404,), require_ok_false=True)

        v_resp = self.voice_client.post_json("/api/unknown_endpoint_xyz", {"a": 1})
        self.assert_error_json(v_resp, (404,), require_ok_false=False)

    def test_T2_E1_03_malformed_json_and_missing_content_length(self) -> None:
        bad_json = self.frontier_client.post_raw(
            "/api/host/fs/read",
            b"{not_json",
            headers={"Content-Type": "application/json"},
        )
        self.assert_error_json(bad_json, (400,), require_ok_false=True)

        no_cl = self.frontier_client.raw_socket_post(
            "/api/host/fs/read",
            ["Content-Type: application/json"],
            body=b"",
        )
        self.assert_error_json(no_cl, (400,), require_ok_false=True)

        health = self.frontier_client.get("/api/health")
        self.assertEqual(health.status, 200)

    def test_T2_E1_04_non_object_json_body_rejected(self) -> None:
        for raw_body in (b"[1, 2, 3]", b'"just-a-string"'):
            resp = self.frontier_client.post_raw(
                "/api/host/fs/write",
                raw_body,
                headers={"Content-Type": "application/json"},
            )
            self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E1_05_oversized_payload_returns_413(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("too_big.txt")
        huge = json.dumps({"path": str(target), "content": "A" * (1024 * 1024 + 4096)}).encode(
            "utf-8"
        )
        resp = self.frontier_client.post_raw(
            "/api/host/fs/write",
            huge,
            headers={"Content-Type": "application/json"},
            timeout=30.0,
        )
        self.assert_error_json(resp, (413,), require_ok_false=True)
        self.assertFalse(target.exists())

        health = self.frontier_client.get("/api/health")
        self.assertEqual(health.status, 200)

    def test_T2_E1_06_workbench_unknown_tool_and_bad_params(self) -> None:
        r1 = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "nonexistent_host_tool_xyz", "params": {}},
        )
        self.assert_error_json(r1, (400,), require_ok_false=True)

        r2 = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_list", "params": "not-an-object"},
        )
        self.assert_error_json(r2, (400,), require_ok_false=True)


class TestTier2E2HostFilesystemBoundaries(FrontierTestCase):
    """E2: Host filesystem error handling & Unicode/empty edge cases (6 tests)."""

    def test_T2_E2_01_fs_read_nonexistent_file(self) -> None:
        scratch = self.make_scratch()
        missing = scratch.path("does_not_exist_xyz.txt")
        resp = self.frontier_client.post_json("/api/host/fs/read", {"path": str(missing)})
        self.assert_error_json(resp, (400, 404), require_ok_false=True)

    def test_T2_E2_02_fs_read_directory_path_rejected(self) -> None:
        scratch = self.make_scratch()
        resp = self.frontier_client.post_json("/api/host/fs/read", {"path": str(scratch.root)})
        self.assert_error_json(resp, (400, 404), require_ok_false=True)

    def test_T2_E2_03_fs_write_empty_path_and_non_string_content(self) -> None:
        scratch = self.make_scratch()
        r1 = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": "", "content": "abc"},
        )
        self.assert_error_json(r1, (400,), require_ok_false=True)

        r2 = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(scratch.path("bad.txt")), "content": 12345},
        )
        self.assert_error_json(r2, (400,), require_ok_false=True)

    def test_T2_E2_04_fs_write_mkdirs_false_missing_parent(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("missing_parent", "child.txt")
        resp = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": "hello", "mkdirs": False},
        )
        self.assert_error_json(resp, (400, 404), require_ok_false=True)
        self.assertFalse(target.exists())

    def test_T2_E2_05_fs_write_empty_and_multiscript_unicode_roundtrip(self) -> None:
        scratch = self.make_scratch()

        empty_file = scratch.path("empty.txt")
        w_empty = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(empty_file), "content": ""},
        )
        self.assertEqual(w_empty.status, 200, w_empty.text)
        self.assertEqual(w_empty.json_data.get("bytes_written"), 0)
        r_empty = self.frontier_client.post_json("/api/host/fs/read", {"path": str(empty_file)})
        self.assertEqual(r_empty.status, 200, r_empty.text)
        self.assertEqual(r_empty.json_data.get("content"), "")

        uni_payload = "Zoe 🌸 café 日本語 λ\n\t\\quotes\"and'apostrophes"
        uni_file = scratch.path("unicode.txt")
        w_uni = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(uni_file), "content": uni_payload},
        )
        self.assertEqual(w_uni.status, 200, w_uni.text)
        self.assertEqual(w_uni.json_data.get("bytes_written"), len(uni_payload.encode("utf-8")))
        r_uni = self.frontier_client.post_json("/api/host/fs/read", {"path": str(uni_file)})
        self.assertEqual(r_uni.status, 200, r_uni.text)
        self.assertEqual(r_uni.json_data.get("content"), uni_payload)

    def test_T2_E2_06_fs_list_on_file_and_delete_missing(self) -> None:
        scratch = self.make_scratch()
        regular = scratch.path("regular.txt")
        self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(regular), "content": "abc"},
        )

        l_resp = self.frontier_client.post_json("/api/host/fs/list", {"path": str(regular)})
        self.assert_error_json(l_resp, (400, 404), require_ok_false=True)

        missing = scratch.path("never_existed.txt")
        d_resp = self.frontier_client.post_json("/api/host/fs/delete", {"path": str(missing)})
        self.assert_error_json(d_resp, (400, 404), require_ok_false=True)


class TestTier2E3HostShellBoundaries(FrontierTestCase):
    """E3: Host shell invalid inputs, nonzero exits, timeouts, & large stdout (6 tests)."""

    def test_T2_E3_01_shell_empty_or_whitespace_command(self) -> None:
        for cmd in ("", "   \t  "):
            resp = self.frontier_client.post_json("/api/host/shell", {"command": cmd})
            self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E3_02_shell_nonzero_exit_code(self) -> None:
        resp = self.frontier_client.post_json("/api/host/shell", {"command": "exit 7"})
        self.assertIn(resp.status, (200, 400), resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        self.assertIs(data.get("ok"), False)
        self.assertEqual(data.get("returncode"), 7)

    def test_T2_E3_03_shell_stderr_capture_on_failure(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "python3 -c \"import sys; sys.stderr.write('ERR_MARK\\n'); sys.exit(2)\""},
        )
        self.assertIn(resp.status, (200, 400), resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        self.assertIs(data.get("ok"), False)
        self.assertEqual(data.get("returncode"), 2)
        self.assertIn("ERR_MARK", data.get("stderr", ""))

    def test_T2_E3_04_shell_nonexistent_cwd(self) -> None:
        bad_cwd = f"/home/cowboy/.nonexistent_dir_e2e_{uuid.uuid4().hex[:8]}"
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "pwd", "cwd": bad_cwd},
        )
        self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E3_05_shell_timeout_exceeded(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "sleep 3", "timeout": 0.2},
            timeout=10.0,
        )
        self.assertIn(resp.status, (200, 400, 408, 500), resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        self.assertIs(data.get("ok"), False)

    def test_T2_E3_06_shell_invalid_timeout_and_large_stdout(self) -> None:
        for bad_to in (-1, 0):
            r_bad = self.frontier_client.post_json(
                "/api/host/shell",
                {"command": "echo hi", "timeout": bad_to},
            )
            self.assert_error_json(r_bad, (400,), require_ok_false=True)

        r_big = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "python3 -c \"print('x' * 65536)\""},
            timeout=30.0,
        )
        self.assertEqual(r_big.status, 200, r_big.text)
        data = r_big.json_data
        self.assertIs(data.get("ok"), True)
        self.assertGreaterEqual(len(data.get("stdout", "")), 65536)


class TestTier2E4DesktopAndBrowserBoundaries(FrontierTestCase):
    """E4: Desktop & browser invalid actions, missing targets, & script errors (6 tests)."""

    def test_T2_E4_01_desktop_unknown_action(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "explode", "target": "something"},
        )
        self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E4_02_desktop_empty_target_and_bad_args(self) -> None:
        r1 = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "notify", "target": "", "args": []},
        )
        self.assert_error_json(r1, (400,), require_ok_false=True)

        r2 = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "notify", "target": "Zoe", "args": "not-a-list"},
        )
        self.assert_error_json(r2, (400,), require_ok_false=True)

    def test_T2_E4_03_desktop_launch_nonexistent_binary(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "launch", "target": "no_such_zoe_bin_xyz_999", "args": []},
        )
        self.assert_error_json(resp, (200, 400, 404, 500), require_ok_false=True)

    def test_T2_E4_04_browser_unknown_action(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/browser",
            {"action": "bad_browser_action", "headless": True},
        )
        self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E4_05_browser_playwright_empty_or_invalid_script(self) -> None:
        r_empty = self.frontier_client.post_json(
            "/api/host/browser",
            {"action": "playwright_script", "script": "", "headless": True},
        )
        self.assert_error_json(r_empty, (200, 400), require_ok_false=True)

        r_syntax = self.frontier_client.post_json(
            "/api/host/browser",
            {"action": "playwright_script", "script": "const {{{ invalid_js =", "headless": True},
            timeout=30.0,
        )
        self.assert_error_json(r_syntax, (200, 400, 500), require_ok_false=True)

    def test_T2_E4_06_browser_open_url_invalid_url(self) -> None:
        payloads = [
            {"action": "open_url", "headless": True},
            {"action": "open_url", "url": "", "headless": True},
            {"action": "open_url", "url": "   ", "headless": True},
            {"action": "open_url", "url": 123, "headless": True},
        ]
        for payload in payloads:
            resp = self.frontier_client.post_json("/api/host/browser", payload)
            if isinstance(resp.json_data, dict):
                self.track_pid(resp.json_data.get("pid"))
            self.assert_error_json(resp, (200, 400), require_ok_false=True)


class TestTier2E5McpsAndSkillsBoundaries(FrontierTestCase):
    """E5: MCP & skill invalid names, unknown tools, & traversal protection (6 tests)."""

    def test_T2_E5_01_mcp_unknown_action(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/mcp",
            {"action": "drop_server"},
        )
        self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E5_02_mcp_unknown_server(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/mcp",
            {"action": "list_tools", "server": "nonexistent_mcp_xyz"},
        )
        self.assert_error_json(resp, (400, 404), require_ok_false=True)

    def test_T2_E5_03_mcp_unknown_tool_and_non_dict_arguments(self) -> None:
        r_tool = self.frontier_client.post_json(
            "/api/host/mcp",
            {
                "action": "call_tool",
                "server": "zoe-stem-layering",
                "tool": "nonexistent_tool_xyz",
                "arguments": {},
            },
            timeout=30.0,
        )
        self.assert_error_json(r_tool, (200, 400, 404, 500), require_ok_false=True)

        r_args = self.frontier_client.post_json(
            "/api/host/mcp",
            {
                "action": "call_tool",
                "server": "zoe-stem-layering",
                "tool": "route_cognitive_stem",
                "arguments": ["not", "a", "dict"],
            },
        )
        self.assert_error_json(r_args, (200, 400), require_ok_false=True)

    def test_T2_E5_04_skills_unknown_action(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "delete_skill", "skill": "sisters"},
        )
        self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E5_05_skills_unknown_skill(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "read", "skill": "no_such_skill_xyz_999"},
        )
        self.assert_error_json(resp, (400, 404), require_ok_false=True)

    def test_T2_E5_06_skills_path_traversal_rejected(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "read", "skill": "../../etc/passwd"},
        )
        self.assert_error_json(resp, (400, 404), require_ok_false=True)
        self.assertNotIn("root:x:0:0", resp.text)


class TestTier2E6AgentAndVoiceTalkBoundaries(FrontierTestCase):
    """E6: Host agent & :8767/api/talk validation, recovery, & long Unicode inputs (6 tests)."""

    def test_T2_E6_01_host_agent_empty_or_non_string_prompt(self) -> None:
        for bad_prompt in ("", 42):
            resp = self.frontier_client.post_json(
                "/api/host/agent",
                {"prompt": bad_prompt, "cwd": "/home/cowboy"},
            )
            self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E6_02_host_agent_invalid_effort_and_missing_cwd(self) -> None:
        r_eff = self.frontier_client.post_json(
            "/api/host/agent",
            {"prompt": "hi", "effort": "ultrawarp", "cwd": "/home/cowboy"},
        )
        self.assert_error_json(r_eff, (400,), require_ok_false=True)

        r_cwd = self.frontier_client.post_json(
            "/api/host/agent",
            {
                "prompt": "hi",
                "effort": "low",
                "cwd": f"/home/cowboy/.nonexistent_agent_cwd_{uuid.uuid4().hex[:8]}",
            },
        )
        self.assert_error_json(r_cwd, (400,), require_ok_false=True)

    def test_T2_E6_03_host_agent_non_positive_timeout(self) -> None:
        for bad_to in (0, -5):
            resp = self.frontier_client.post_json(
                "/api/host/agent",
                {"prompt": "hi", "cwd": "/home/cowboy", "timeout": bad_to},
            )
            self.assert_error_json(resp, (400,), require_ok_false=True)

    def test_T2_E6_04_voice_talk_empty_and_whitespace_text(self) -> None:
        for bad_text in ("", "   \n\t "):
            resp = self.voice_client.post_json(
                "/api/talk",
                {"text": bad_text, "gear": "frontier"},
            )
            self.assert_error_json(resp, (400, 422, 500), require_ok_false=False)

        status_resp = self.voice_client.get("/api/status")
        self.assertEqual(status_resp.status, 200, status_resp.text)

    def test_T2_E6_05_voice_talk_malformed_json_and_empty_body(self) -> None:
        bad_json = self.voice_client.post_raw(
            "/api/talk",
            b"{broken",
            headers={"Content-Type": "application/json"},
        )
        self.assert_error_json(bad_json, (400, 422, 500), require_ok_false=False)

        empty_body = self.voice_client.raw_socket_post(
            "/api/talk",
            ["Content-Type: application/json", "Content-Length: 0"],
            body=b"",
        )
        self.assert_error_json(empty_body, (400, 422, 500), require_ok_false=False)

        status_resp = self.voice_client.get("/api/status")
        self.assertEqual(status_resp.status, 200, status_resp.text)

    def test_T2_E6_06_voice_talk_long_multiline_unicode_prompt(self) -> None:
        long_prompt = (
            "Summarize briefly in one line without repeating the prompt:\n"
            + ("Zoe 🌸 café 日本語 λ — diagnostics line.\n" * 40)
        )
        self.assertGreater(len(long_prompt), 1000)

        resp = self.voice_client.post_json(
            "/api/talk",
            {
                "text": long_prompt,
                "gear": "frontier",
                "voice": "zoe",
                "spatial_3d": False,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertGreater(len(str(data.get("reply", "")).strip()), 0)
        self.assert_valid_spoken_field(data)
