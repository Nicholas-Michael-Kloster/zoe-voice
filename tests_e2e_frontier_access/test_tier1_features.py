"""Tier 1 E2E Tests: Feature Coverage (36 tests = 6 per feature area E1-E6)."""

from __future__ import annotations

import json
import uuid

from tests_e2e_frontier_access.client import FrontierTestCase


class TestTier1E1HealthAndCapabilities(FrontierTestCase):
    """E1: Live service health, capabilities, & non-interactive readiness (6 tests)."""

    def test_T1_E1_01_voice_status_frontier_readiness(self) -> None:
        resp = self.voice_client.get("/api/status")
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        self.assertIs(data.get("ok"), True)
        self.assertIs(data.get("frontier_online"), True)
        self.assertIs(data.get("frontier_tools_enabled"), True)
        self.assertEqual(data.get("frontier_cwd"), "/home/cowboy")

    def test_T1_E1_02_voice_status_honest_identity_and_voices(self) -> None:
        resp = self.voice_client.get("/api/status")
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        identity = data.get("honest_identity")
        self.assertIsInstance(identity, dict)
        self.assertIs(identity.get("sentience_claimed"), False)
        self.assertIs(identity.get("zoe_clone_claimed"), False)
        self.assertIs(identity.get("clinical_action_authorized"), False)
        self.assertIs(identity.get("external_actions_enabled"), True)
        voices = data.get("voices")
        self.assertIsInstance(voices, list)
        self.assertGreater(len(voices), 0)

    def test_T1_E1_03_frontier_health_and_epistemic_invariants(self) -> None:
        resp = self.frontier_client.get("/api/health")
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        self.assertIs(data.get("ok"), True)
        self.assertIs(data.get("loopback_only"), True)
        self.assertEqual(data.get("contract"), "zoe-frontier-os/v1")
        self.assertIs(data.get("executed"), False)
        self.assertIs(data.get("sentience_claimed"), False)
        self.assertEqual(data.get("tokens_used"), 0)

    def test_T1_E1_04_frontier_host_capabilities(self) -> None:
        resp = self.frontier_client.get("/api/host/capabilities")
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        self.assertIs(data.get("ok"), True)
        self.assertIs(data.get("authorized"), True)
        self.assertEqual(data.get("home"), "/home/cowboy")
        self.assertIs(data.get("loopback_only"), True)
        self.assertIs(data.get("sentience_claimed"), False)
        self.assertIs(data.get("agy_real_available"), True)
        self.assertIsInstance(data.get("agy_real"), str)
        self.assertTrue(data["agy_real"].strip())
        self.assertIsInstance(data.get("mcp_servers"), list)
        self.assertIsInstance(data.get("skills"), list)
        self.assertIsInstance(data.get("binaries"), dict)
        self.assertIsInstance(data.get("gui_env"), dict)

    def test_T1_E1_05_workbench_catalog_legacy_and_invariants(self) -> None:
        resp = self.frontier_client.get("/api/workbench/catalog")
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIsInstance(data, dict)
        self.assertIs(data.get("ok"), True)
        self.assertIn("wordchart_templates", data)
        self.assertIn("fonts", data)
        invariants = data.get("EPISTEMIC_INVARIANTS") or data
        self.assertIs(invariants.get("executed"), False)
        self.assertIs(invariants.get("sentience_claimed"), False)
        self.assertEqual(invariants.get("tokens_used"), 0)

    def test_T1_E1_06_web_ui_html_pages(self) -> None:
        voice_ui = self.voice_client.get("/")
        self.assertEqual(voice_ui.status, 200)
        self.assertIn("text/html", voice_ui.headers.get("content-type", ""))
        self.assertIn("frontier", voice_ui.text.lower())

        frontier_ui = self.frontier_client.get("/")
        self.assertEqual(frontier_ui.status, 200)
        self.assertIn("text/html", frontier_ui.headers.get("content-type", ""))
        self.assertIn("zoe", frontier_ui.text.lower())


class TestTier1E2HostFilesystem(FrontierTestCase):
    """E2: Host filesystem R/W/list/delete outside /tmp via :8780 (6 tests)."""

    def test_T1_E2_01_fs_write_and_read_outside_tmp(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("hello.txt")
        self.assertFalse(str(target).startswith("/tmp"))
        payload = f"Frontier Zoe FS check {uuid.uuid4().hex}\n"

        w_resp = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": payload, "append": False, "mkdirs": True},
        )
        self.assertEqual(w_resp.status, 200, w_resp.text)
        w_data = w_resp.json_data
        self.assertIs(w_data.get("ok"), True)
        self.assertEqual(w_data.get("bytes_written"), len(payload.encode("utf-8")))

        r_resp = self.frontier_client.post_json("/api/host/fs/read", {"path": str(target)})
        self.assertEqual(r_resp.status, 200, r_resp.text)
        r_data = r_resp.json_data
        self.assertIs(r_data.get("ok"), True)
        self.assertEqual(r_data.get("content"), payload)
        self.assertEqual(r_data.get("size"), len(payload.encode("utf-8")))

    def test_T1_E2_02_fs_write_append_mode(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("append.log")

        r1 = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": "line1\n", "append": False},
        )
        self.assertEqual(r1.status, 200, r1.text)

        r2 = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": "line2\n", "append": True},
        )
        self.assertEqual(r2.status, 200, r2.text)

        read_resp = self.frontier_client.post_json("/api/host/fs/read", {"path": str(target)})
        self.assertEqual(read_resp.status, 200, read_resp.text)
        self.assertEqual(read_resp.json_data.get("content"), "line1\nline2\n")

    def test_T1_E2_03_fs_write_mkdirs_and_list(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("sub", "a", "b", "note.txt")
        content = "nested-content"

        w_resp = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": content, "mkdirs": True},
        )
        self.assertEqual(w_resp.status, 200, w_resp.text)

        l_resp = self.frontier_client.post_json(
            "/api/host/fs/list",
            {"path": str(target.parent)},
        )
        self.assertEqual(l_resp.status, 200, l_resp.text)
        entries = l_resp.json_data.get("entries")
        self.assertIsInstance(entries, list)
        matched = [e for e in entries if e.get("name") == "note.txt"]
        self.assertEqual(len(matched), 1, entries)
        self.assertEqual(matched[0].get("type"), "file")
        self.assertEqual(matched[0].get("size"), len(content.encode("utf-8")))

    def test_T1_E2_04_fs_write_tilde_expansion_and_read(self) -> None:
        scratch = self.make_scratch()
        tilde_target = scratch.tilde_path("tilde_note.txt")
        abs_target = scratch.path("tilde_note.txt")
        payload = f"tilde-ok-{uuid.uuid4().hex}"

        w_resp = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": tilde_target, "content": payload},
        )
        self.assertEqual(w_resp.status, 200, w_resp.text)
        self.assertIs(w_resp.json_data.get("ok"), True)

        r_resp = self.frontier_client.post_json(
            "/api/host/fs/read",
            {"path": str(abs_target)},
        )
        self.assertEqual(r_resp.status, 200, r_resp.text)
        self.assertEqual(r_resp.json_data.get("content"), payload)

    def test_T1_E2_05_fs_delete_and_list(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("to_delete.txt")
        self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": "bye"},
        )
        self.assertTrue(target.exists())

        d_resp = self.frontier_client.post_json(
            "/api/host/fs/delete",
            {"path": str(target)},
        )
        self.assertEqual(d_resp.status, 200, d_resp.text)
        self.assertIs(d_resp.json_data.get("ok"), True)
        self.assertIs(d_resp.json_data.get("deleted"), True)
        self.assertFalse(target.exists())

        l_resp = self.frontier_client.post_json(
            "/api/host/fs/list",
            {"path": str(scratch.root)},
        )
        self.assertEqual(l_resp.status, 200, l_resp.text)
        names = [e.get("name") for e in l_resp.json_data.get("entries", [])]
        self.assertNotIn("to_delete.txt", names)

    def test_T1_E2_06_workbench_host_fs_tools(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("wb_file.txt")
        content = "workbench-fs-parity"

        w_resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_write", "params": {"path": str(target), "content": content}},
        )
        self.assertEqual(w_resp.status, 200, w_resp.text)
        self.assertIs(w_resp.json_data.get("ok"), True)

        r_resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_read", "params": {"path": str(target)}},
        )
        self.assertEqual(r_resp.status, 200, r_resp.text)
        self.assertEqual(r_resp.json_data.get("content"), content)

        l_resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_list", "params": {"path": str(scratch.root)}},
        )
        self.assertEqual(l_resp.status, 200, l_resp.text)
        self.assertTrue(
            any(e.get("name") == "wb_file.txt" for e in l_resp.json_data.get("entries", []))
        )

        d_resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_delete", "params": {"path": str(target)}},
        )
        self.assertEqual(d_resp.status, 200, d_resp.text)
        self.assertIs(d_resp.json_data.get("deleted"), True)


class TestTier1E3HostShell(FrontierTestCase):
    """E3: Shell command execution as cowboy without confirmation prompts (6 tests)."""

    def test_T1_E3_01_shell_whoami_and_default_cwd(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "whoami && pwd"},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        lines = [line.strip() for line in data.get("stdout", "").splitlines() if line.strip()]
        self.assertIn("cowboy", lines)
        self.assertIn("/home/cowboy", lines)

    def test_T1_E3_02_shell_explicit_scratch_cwd(self) -> None:
        scratch = self.make_scratch()
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "pwd", "cwd": str(scratch.root)},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        self.assertEqual(data.get("stdout", "").strip(), str(scratch.root))

    def test_T1_E3_03_shell_user_path_and_python3(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "which python3 && python3 --version"},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        self.assertIn("Python 3.", data.get("stdout", ""))

    def test_T1_E3_04_shell_pipeline(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "printf 'b\\na\\nc\\n' | sort | tr '\\n' ','"},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        self.assertEqual(data.get("stdout", "").strip(), "a,b,c,")

    def test_T1_E3_05_shell_noninteractive_env(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "env | grep -E '^(HOME|PATH)=' | sort"},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        self.assertIn("HOME=/home/cowboy", data.get("stdout", ""))

    def test_T1_E3_06_workbench_host_shell_exec(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_shell_exec", "params": {"command": "echo WORKBENCH_SHELL_OK"}},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        self.assertIn("WORKBENCH_SHELL_OK", data.get("stdout", ""))


class TestTier1E4DesktopAndBrowser(FrontierTestCase):
    """E4: Desktop applications & browser automation without prompts (6 tests)."""

    def test_T1_E4_01_desktop_notify(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "notify", "target": "Zoe E2E Check", "args": ["Tier 1 test"]},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.track_pid(data.get("pid"))

    def test_T1_E4_02_desktop_launch_true(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "launch", "target": "/bin/true", "args": []},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.track_pid(data.get("pid"))

    def test_T1_E4_03_desktop_open_scratch_file(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("desktop_open_check.txt")
        self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": "Zoe desktop open test\n"},
        )

        resp = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "open", "target": str(target), "args": []},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.track_pid(data.get("pid"))

    def test_T1_E4_04_browser_chrome_check(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/browser",
            {"action": "chrome_check", "headless": True},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        combined = f"{data.get('stdout', '')} {json.dumps(data.get('result'))}".lower()
        self.assertIn("chrome", combined)

    def test_T1_E4_05_browser_playwright_script(self) -> None:
        target_url = f"{self.cfg.frontier_url}/api/health"
        script = self.build_playwright_check_script(target_url)
        resp = self.frontier_client.post_json(
            "/api/host/browser",
            {
                "action": "playwright_script",
                "url": target_url,
                "script": script,
                "headless": True,
            },
            timeout=60.0,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True, resp.text)
        combined = f"{data.get('stdout', '')} {json.dumps(data.get('result'))}"
        self.assertIn("zoe-frontier-os/v1", combined)

    def test_T1_E4_06_workbench_desktop_and_browser_tools(self) -> None:
        d_resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {
                "tool": "host_desktop_launch",
                "params": {"action": "notify", "target": "Workbench Notify", "args": ["T1_E4_06"]},
            },
        )
        self.assertEqual(d_resp.status, 200, d_resp.text)
        self.assertIs(d_resp.json_data.get("ok"), True)
        self.track_pid(d_resp.json_data.get("pid"))

        b_resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_browser_run", "params": {"action": "chrome_check", "headless": True}},
        )
        self.assertEqual(b_resp.status, 200, b_resp.text)
        self.assertIs(b_resp.json_data.get("ok"), True)


class TestTier1E5McpsAndSkills(FrontierTestCase):
    """E5: Configured MCPs & skills execution without confirmation prompts (6 tests)."""

    def test_T1_E5_01_mcp_list_servers(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/mcp",
            {"action": "list_servers"},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        serialized = json.dumps(data.get("servers"))
        self.assertIn("zoe-stem-layering", serialized)
        self.assertIn("zoe-shared-reasoning", serialized)

    def test_T1_E5_02_mcp_list_tools_stem_layering(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/mcp",
            {"action": "list_tools", "server": "zoe-stem-layering"},
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        serialized = json.dumps(data.get("tools"))
        self.assertIn("route_cognitive_stem", serialized)
        self.assertIn("eliza_studio_status", serialized)

    def test_T1_E5_03_mcp_call_route_cognitive_stem(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/mcp",
            {
                "action": "call_tool",
                "server": "zoe-stem-layering",
                "tool": "route_cognitive_stem",
                "arguments": {"prompt": "hello", "offline_only": True},
            },
            timeout=60.0,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        serialized = json.dumps(data.get("result"))
        self.assertIn("zoe-stem-layering/v1", serialized)

    def test_T1_E5_04_mcp_call_verify_gem_vdi_desk(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/mcp",
            {
                "action": "call_tool",
                "server": "zoe-shared-reasoning",
                "tool": "verify_gem_vdi_desk",
                "arguments": {},
            },
            timeout=60.0,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        serialized = json.dumps(data.get("result")).lower()
        self.assertIn("passed", serialized)

    def test_T1_E5_05_skills_list_and_read(self) -> None:
        list_resp = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "list"},
        )
        self.assertEqual(list_resp.status, 200, list_resp.text)
        self.assertIs(list_resp.json_data.get("ok"), True)
        serialized = json.dumps(list_resp.json_data.get("skills"))
        for expected in ("sisters", "zoe-stem-layering", "playwright-skill", "honeycomb-rooms"):
            self.assertIn(expected, serialized)

        read_resp = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "read", "skill": "sisters"},
        )
        self.assertEqual(read_resp.status, 200, read_resp.text)
        self.assertIs(read_resp.json_data.get("ok"), True)
        content = read_resp.json_data.get("content") or read_resp.json_data.get("text") or ""
        self.assertGreater(len(content.strip()), 0)

    def test_T1_E5_06_skills_run_sisters_and_workbench_parity(self) -> None:
        run_resp = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "run", "skill": "sisters", "args": ["roster", "--json"]},
            timeout=60.0,
        )
        self.assertEqual(run_resp.status, 200, run_resp.text)
        self.assertIs(run_resp.json_data.get("ok"), True)
        self.assertIn("zoe", run_resp.json_data.get("stdout", "").lower())

        wb_skill = self.frontier_client.post_json(
            "/api/workbench/run",
            {
                "tool": "host_skill_run",
                "params": {"skill": "sisters", "args": ["roster", "--json"]},
            },
            timeout=60.0,
        )
        self.assertEqual(wb_skill.status, 200, wb_skill.text)
        self.assertIs(wb_skill.json_data.get("ok"), True)

        wb_mcp = self.frontier_client.post_json(
            "/api/workbench/run",
            {
                "tool": "host_mcp_call",
                "params": {
                    "server": "zoe-stem-layering",
                    "tool": "eliza_studio_status",
                    "arguments": {},
                },
            },
            timeout=60.0,
        )
        self.assertEqual(wb_mcp.status, 200, wb_mcp.text)
        self.assertIs(wb_mcp.json_data.get("ok"), True)


class TestTier1E6FrontierAgentAndTalk(FrontierTestCase):
    """E6: Frontier Zoe agent execution (agy.real & :8767/api/talk) (6 tests)."""

    def test_T1_E6_01_host_agent_simple_token(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/host/agent",
            {
                "prompt": "Reply with the exact token FRONTIER_OK",
                "cwd": "/home/cowboy",
                "effort": "low",
                "timeout": self.cfg.slow_timeout,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        self.assertIn("FRONTIER_OK", data.get("reply", ""))

    def test_T1_E6_02_host_agent_creates_scratch_file(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("agent_marker.txt")
        nonce = f"NONCE_{uuid.uuid4().hex[:10]}"

        resp = self.frontier_client.post_json(
            "/api/host/agent",
            {
                "prompt": f"Create the file {target} containing only {nonce}",
                "cwd": "/home/cowboy",
                "effort": "low",
                "timeout": self.cfg.slow_timeout,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(resp.status, 200, resp.text)
        self.assertIs(resp.json_data.get("ok"), True)
        self.assertTrue(target.is_file(), f"Agent did not create {target}")
        self.assertIn(nonce, target.read_text(encoding="utf-8"))

    def test_T1_E6_03_voice_talk_frontier_basic(self) -> None:
        resp = self.voice_client.post_json(
            "/api/talk",
            {
                "text": "Acknowledge readiness concisely.",
                "gear": "frontier",
                "voice": "zoe",
                "spatial_3d": False,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("gear_used"), "frontier")
        self.assertIsNone(data.get("error"))
        self.assertGreater(len(str(data.get("reply", "")).strip()), 0)
        self.assert_valid_spoken_field(data)

    def test_T1_E6_04_voice_talk_frontier_reads_scratch_file(self) -> None:
        scratch = self.make_scratch()
        probe = scratch.path("voice_probe.txt")
        nonce = f"NONCE_{uuid.uuid4().hex[:10]}"
        probe.write_text(f"{nonce}\n", encoding="utf-8")

        resp = self.voice_client.post_json(
            "/api/talk",
            {
                "text": f"Read {probe} and include its exact token in your reply.",
                "gear": "frontier",
                "voice": "zoe",
                "spatial_3d": False,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("gear_used"), "frontier")
        self.assertIn(nonce, data.get("reply", ""))

    def test_T1_E6_05_voice_talk_gear1_and_gear2_compat(self) -> None:
        for gear in ("gear1", "gear2"):
            resp = self.voice_client.post_json(
                "/api/talk",
                {
                    "text": f"Hello from {gear} E2E compatibility test.",
                    "gear": gear,
                    "voice": "zoe",
                    "spatial_3d": False,
                },
                timeout=self.cfg.slow_timeout,
            )
            self.assertEqual(resp.status, 200, f"gear={gear}: {resp.text}")
            data = resp.json_data
            self.assertGreater(len(str(data.get("reply", "")).strip()), 0)
            self.assertEqual(data.get("gear_used"), gear)

    def test_T1_E6_06_workbench_host_agent_run(self) -> None:
        resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {
                "tool": "host_agent_run",
                "params": {
                    "prompt": "Reply with the exact token FRONTIER_OK",
                    "cwd": "/home/cowboy",
                    "effort": "low",
                    "timeout": self.cfg.slow_timeout,
                },
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(resp.status, 200, resp.text)
        data = resp.json_data
        self.assertIs(data.get("ok"), True)
        self.assertEqual(data.get("returncode"), 0)
        self.assertGreater(len(str(data.get("reply", "")).strip()), 0)
