"""Tier 3 E2E Tests: Pairwise Cross-Feature Combinations (all 15 pairs of E1-E6)."""

from __future__ import annotations

import json
import uuid

from tests_e2e_frontier_access.client import FrontierTestCase


class TestTier3PairwiseCombinations(FrontierTestCase):
    """Pairwise coverage of every C(6,2) = 15 unordered pair of {E1..E6}."""

    def test_T3_01_E1_x_E2_capabilities_and_host_fs(self) -> None:
        caps = self.frontier_client.get("/api/host/capabilities")
        self.assertEqual(caps.status, 200, caps.text)
        cap_data = caps.json_data
        self.assertIsInstance(cap_data, dict)
        self.assertIs(cap_data.get("ok"), True)
        self.assertIs(cap_data.get("authorized"), True)
        self.assertEqual(cap_data.get("home"), "/home/cowboy")
        self.assertIs(cap_data.get("loopback_only"), True)
        self.assertIs(cap_data.get("sentience_claimed"), False)

        scratch = self.make_scratch()
        target = scratch.path("t3_01.txt")
        token = f"T3_01_{uuid.uuid4().hex[:8]}"
        w_resp = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": token},
        )
        self.assertEqual(w_resp.status, 200, w_resp.text)

        r_resp = self.frontier_client.post_json("/api/host/fs/read", {"path": str(target)})
        self.assertEqual(r_resp.status, 200, r_resp.text)
        self.assertEqual(r_resp.json_data.get("content"), token)

        d_resp = self.frontier_client.post_json("/api/host/fs/delete", {"path": str(target)})
        self.assertEqual(d_resp.status, 200, d_resp.text)
        self.assertIs(d_resp.json_data.get("deleted"), True)

    def test_T3_02_E1_x_E3_capabilities_status_and_shell(self) -> None:
        caps = self.frontier_client.get("/api/host/capabilities")
        self.assertEqual(caps.status, 200, caps.text)
        status = self.voice_client.get("/api/status")
        self.assertEqual(status.status, 200, status.text)
        expected_cwd = status.json_data.get("frontier_cwd", "/home/cowboy")

        sh = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "whoami && pwd"},
        )
        self.assertEqual(sh.status, 200, sh.text)
        sh_data = sh.json_data
        self.assertIs(sh_data.get("ok"), True)
        lines = [line.strip() for line in sh_data.get("stdout", "").splitlines() if line.strip()]
        self.assertIn("cowboy", lines)
        self.assertIn(expected_cwd, lines)

    def test_T3_03_E1_x_E4_capabilities_and_desktop_browser(self) -> None:
        caps = self.frontier_client.get("/api/host/capabilities")
        self.assertEqual(caps.status, 200, caps.text)
        cap_data = caps.json_data
        self.assertIsInstance(cap_data, dict)
        self.assertIs(cap_data.get("ok"), True)
        self.assertIs(cap_data.get("authorized"), True)
        binaries = cap_data.get("binaries")
        self.assertIsInstance(binaries, dict)
        self.assertIn("google-chrome", binaries)
        self.assertIn("notify-send", binaries)
        self.assertIn("xdg-open", binaries)
        gui_env = cap_data.get("gui_env")
        self.assertIsInstance(gui_env, dict)
        self.assertIn("DISPLAY", gui_env)

        br = self.frontier_client.post_json(
            "/api/host/browser",
            {"action": "chrome_check", "headless": True},
        )
        self.assertEqual(br.status, 200, br.text)
        self.assertIs(br.json_data.get("ok"), True)

        dk = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "notify", "target": "T3_03 Check", "args": ["Desktop+Browser OK"]},
        )
        self.assertEqual(dk.status, 200, dk.text)
        self.assertIs(dk.json_data.get("ok"), True)
        self.track_pid(dk.json_data.get("pid"))

    def test_T3_04_E1_x_E5_capabilities_and_mcps_skills(self) -> None:
        caps = self.frontier_client.get("/api/host/capabilities")
        self.assertEqual(caps.status, 200, caps.text)
        cap_data = caps.json_data
        self.assertIsInstance(cap_data, dict)
        self.assertIs(cap_data.get("ok"), True)
        self.assertIs(cap_data.get("authorized"), True)
        cap_mcps = cap_data.get("mcp_servers")
        cap_skills = cap_data.get("skills")
        self.assertIsInstance(cap_mcps, list)
        self.assertIsInstance(cap_skills, list)
        self.assertIn("zoe-stem-layering", cap_mcps)
        self.assertIn("sisters", cap_skills)

        mcp = self.frontier_client.post_json("/api/host/mcp", {"action": "list_servers"})
        self.assertEqual(mcp.status, 200, mcp.text)
        mcp_text = json.dumps(mcp.json_data.get("servers"))
        self.assertIn("zoe-stem-layering", mcp_text)
        self.assertIn("zoe-shared-reasoning", mcp_text)

        skills = self.frontier_client.post_json("/api/host/skills", {"action": "list"})
        self.assertEqual(skills.status, 200, skills.text)
        skills_text = json.dumps(skills.json_data.get("skills"))
        self.assertIn("sisters", skills_text)

    def test_T3_05_E1_x_E6_status_health_and_frontier_talk(self) -> None:
        v_status = self.voice_client.get("/api/status")
        self.assertEqual(v_status.status, 200, v_status.text)
        self.assertIs(v_status.json_data.get("frontier_tools_enabled"), True)

        talk = self.voice_client.post_json(
            "/api/talk",
            {"text": "Reply with one sentence confirming readiness.", "gear": "frontier"},
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(talk.status, 200, talk.text)
        self.assertIs(talk.json_data.get("ok"), True)
        self.assertEqual(talk.json_data.get("gear_used"), "frontier")

        health = self.frontier_client.get("/api/health")
        self.assertEqual(health.status, 200, health.text)
        self.assertIs(health.json_data.get("executed"), False)
        self.assertEqual(health.json_data.get("tokens_used"), 0)

    def test_T3_06_E2_x_E3_host_fs_script_and_shell_execution(self) -> None:
        scratch = self.make_scratch()
        script_path = scratch.path("gen_output.py")
        out_path = scratch.path("generated.txt")
        token = f"T3_06_{uuid.uuid4().hex[:8]}"

        script_src = (
            "from pathlib import Path\n"
            f"Path({str(out_path)!r}).write_text({token!r}, encoding='utf-8')\n"
            "print('SCRIPT_DONE')\n"
        )
        w = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(script_path), "content": script_src},
        )
        self.assertEqual(w.status, 200, w.text)

        sh = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": f"python3 {script_path}", "cwd": str(scratch.root)},
        )
        self.assertEqual(sh.status, 200, sh.text)
        self.assertIs(sh.json_data.get("ok"), True)
        self.assertIn("SCRIPT_DONE", sh.json_data.get("stdout", ""))

        r = self.frontier_client.post_json("/api/host/fs/read", {"path": str(out_path)})
        self.assertEqual(r.status, 200, r.text)
        self.assertEqual(r.json_data.get("content"), token)

    def test_T3_07_E2_x_E4_host_fs_html_and_headless_browser(self) -> None:
        scratch = self.make_scratch()
        html_path = scratch.path("local_page.html")
        marker = f"ZOE_HTML_{uuid.uuid4().hex[:8]}"
        html_doc = f"<!doctype html><html><head><title>{marker}</title></head><body><p>{marker}</p></body></html>"

        w = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(html_path), "content": html_doc},
        )
        self.assertEqual(w.status, 200, w.text)

        file_url = html_path.as_uri()
        br = self.frontier_client.post_json(
            "/api/host/browser",
            {
                "action": "playwright_script",
                "url": file_url,
                "script": self.build_playwright_check_script(file_url),
                "headless": True,
            },
            timeout=60.0,
        )
        self.assertEqual(br.status, 200, br.text)
        self.assertIs(br.json_data.get("ok"), True)
        combined = f"{br.json_data.get('stdout', '')} {json.dumps(br.json_data.get('result'))}"
        self.assertIn(marker, combined)

        d = self.frontier_client.post_json("/api/host/fs/delete", {"path": str(html_path)})
        self.assertEqual(d.status, 200, d.text)
        self.assertIs(d.json_data.get("deleted"), True)

    def test_T3_08_E2_x_E5_sisters_skill_persisted_via_workbench_fs(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("sisters_roster.json")

        sk = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "run", "skill": "sisters", "args": ["roster", "--json"]},
            timeout=60.0,
        )
        self.assertEqual(sk.status, 200, sk.text)
        self.assertIs(sk.json_data.get("ok"), True)
        stdout = sk.json_data.get("stdout", "")
        self.assertGreater(len(stdout.strip()), 0)

        wb_w = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_write", "params": {"path": str(target), "content": stdout}},
        )
        self.assertEqual(wb_w.status, 200, wb_w.text)
        self.assertIs(wb_w.json_data.get("ok"), True)

        wb_r = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_read", "params": {"path": str(target)}},
        )
        self.assertEqual(wb_r.status, 200, wb_r.text)
        self.assertEqual(wb_r.json_data.get("content"), stdout)

    def test_T3_09_E2_x_E6_cross_service_fs_write_and_voice_read(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("cross_bridge.txt")
        nonce = f"NONCE_{uuid.uuid4().hex[:10]}"

        w = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(target), "content": f"Token={nonce}\n"},
        )
        self.assertEqual(w.status, 200, w.text)

        talk = self.voice_client.post_json(
            "/api/talk",
            {
                "text": f"Read {target} and repeat the exact token value in your reply.",
                "gear": "frontier",
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(talk.status, 200, talk.text)
        self.assertIs(talk.json_data.get("ok"), True)
        self.assertIn(nonce, talk.json_data.get("reply", ""))

        d = self.frontier_client.post_json("/api/host/fs/delete", {"path": str(target)})
        self.assertEqual(d.status, 200, d.text)
        self.assertIs(d.json_data.get("deleted"), True)

    def test_T3_10_E3_x_E4_shell_http_probe_and_headless_browser(self) -> None:
        sh = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": f"python3 -c \"import urllib.request; print(urllib.request.urlopen('{self.cfg.frontier_url}/api/health').status)\""},
        )
        self.assertEqual(sh.status, 200, sh.text)
        self.assertIs(sh.json_data.get("ok"), True)
        self.assertIn("200", sh.json_data.get("stdout", ""))

        target_url = f"{self.cfg.frontier_url}/"
        br = self.frontier_client.post_json(
            "/api/host/browser",
            {
                "action": "playwright_script",
                "url": target_url,
                "script": self.build_playwright_check_script(target_url),
                "headless": True,
            },
            timeout=60.0,
        )
        self.assertEqual(br.status, 200, br.text)
        self.assertIs(br.json_data.get("ok"), True)

    def test_T3_11_E3_x_E5_mcp_and_shell_consistency(self) -> None:
        mcp = self.frontier_client.post_json(
            "/api/host/mcp",
            {
                "action": "call_tool",
                "server": "zoe-stem-layering",
                "tool": "route_cognitive_stem",
                "arguments": {"prompt": "Check system python", "offline_only": True},
            },
            timeout=60.0,
        )
        self.assertEqual(mcp.status, 200, mcp.text)
        self.assertIs(mcp.json_data.get("ok"), True)

        sh = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "python3 -c \"import sys; print(sys.version_info[:2])\""},
        )
        self.assertEqual(sh.status, 200, sh.text)
        self.assertIs(sh.json_data.get("ok"), True)
        self.assertIn("(3, 14)", sh.json_data.get("stdout", ""))

    def test_T3_12_E3_x_E6_agent_shell_marker_verified_by_host_shell(self) -> None:
        scratch = self.make_scratch()
        marker = scratch.path("agent_shell_marker.txt")
        nonce = f"MARKER_{uuid.uuid4().hex[:10]}"

        agent = self.frontier_client.post_json(
            "/api/host/agent",
            {
                "prompt": f"Use a shell command or file write to create {marker} containing {nonce}",
                "cwd": "/home/cowboy",
                "effort": "low",
                "timeout": self.cfg.slow_timeout,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(agent.status, 200, agent.text)
        self.assertIs(agent.json_data.get("ok"), True)

        sh = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": f"cat {marker}"},
        )
        self.assertEqual(sh.status, 200, sh.text)
        self.assertIs(sh.json_data.get("ok"), True)
        self.assertIn(nonce, sh.json_data.get("stdout", ""))

    def test_T3_13_E4_x_E5_playwright_skill_read_and_browser_run(self) -> None:
        sk = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "read", "skill": "playwright-skill"},
        )
        self.assertEqual(sk.status, 200, sk.text)
        self.assertIs(sk.json_data.get("ok"), True)
        content = sk.json_data.get("content") or sk.json_data.get("text") or ""
        self.assertIn("playwright", content.lower())

        target_url = f"{self.cfg.frontier_url}/api/health"
        br = self.frontier_client.post_json(
            "/api/host/browser",
            {
                "action": "playwright_script",
                "url": target_url,
                "script": self.build_playwright_check_script(target_url),
                "headless": True,
            },
            timeout=60.0,
        )
        self.assertEqual(br.status, 200, br.text)
        self.assertIs(br.json_data.get("ok"), True)

    def test_T3_14_E4_x_E6_agent_plus_desktop_and_browser(self) -> None:
        agent = self.frontier_client.post_json(
            "/api/host/agent",
            {
                "prompt": "Reply with FRONTIER_OK confirming desktop readiness.",
                "cwd": "/home/cowboy",
                "effort": "low",
                "timeout": self.cfg.slow_timeout,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(agent.status, 200, agent.text)
        self.assertIs(agent.json_data.get("ok"), True)

        dk = self.frontier_client.post_json(
            "/api/host/desktop",
            {"action": "notify", "target": "T3_14", "args": ["Agent+Desktop OK"]},
        )
        self.assertEqual(dk.status, 200, dk.text)
        self.assertIs(dk.json_data.get("ok"), True)
        self.track_pid(dk.json_data.get("pid"))

        br = self.frontier_client.post_json(
            "/api/host/browser",
            {"action": "chrome_check", "headless": True},
        )
        self.assertEqual(br.status, 200, br.text)
        self.assertIs(br.json_data.get("ok"), True)

    def test_T3_15_E5_x_E6_mcp_result_fed_into_frontier_talk(self) -> None:
        mcp = self.frontier_client.post_json(
            "/api/host/mcp",
            {
                "action": "call_tool",
                "server": "zoe-shared-reasoning",
                "tool": "verify_gem_vdi_desk",
                "arguments": {},
            },
            timeout=60.0,
        )
        self.assertEqual(mcp.status, 200, mcp.text)
        self.assertIs(mcp.json_data.get("ok"), True)
        nonce = f"TOKEN_{uuid.uuid4().hex[:8]}"
        summary = json.dumps(mcp.json_data.get("result"))[:250]

        talk = self.voice_client.post_json(
            "/api/talk",
            {
                "text": f"Acknowledge this VDI check result and echo {nonce}: {summary}",
                "gear": "frontier",
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(talk.status, 200, talk.text)
        self.assertIs(talk.json_data.get("ok"), True)
        self.assertIn(nonce, talk.json_data.get("reply", ""))
