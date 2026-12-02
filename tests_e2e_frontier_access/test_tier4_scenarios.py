"""Tier 4 E2E Tests: Real-World Multi-Step Application Scenarios (6 scenarios)."""

from __future__ import annotations

import json
import uuid

from tests_e2e_frontier_access.client import FrontierTestCase


class TestTier4RealWorldScenarios(FrontierTestCase):
    """Realistic multi-step workflows spanning :8767 and :8780."""

    def test_T4_01_voice_commanded_workspace_file_authoring(self) -> None:
        status = self.voice_client.get("/api/status")
        self.assertEqual(status.status, 200, status.text)
        self.assertIs(status.json_data.get("frontier_tools_enabled"), True)

        scratch = self.make_scratch()
        report_path = scratch.path("report.json")
        nonce = f"NONCE_{uuid.uuid4().hex[:12]}"

        talk = self.voice_client.post_json(
            "/api/talk",
            {
                "text": (
                    f"Create a JSON file at {report_path} with valid JSON containing "
                    f'key "nonce" equal to "{nonce}" and key "ok" equal to true.'
                ),
                "gear": "frontier",
                "voice": "zoe",
                "spatial_3d": False,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(talk.status, 200, talk.text)
        self.assertIs(talk.json_data.get("ok"), True)
        self.assertEqual(talk.json_data.get("gear_used"), "frontier")

        read_resp = self.frontier_client.post_json(
            "/api/host/fs/read",
            {"path": str(report_path)},
        )
        self.assertEqual(read_resp.status, 200, read_resp.text)
        content = read_resp.json_data.get("content", "")
        self.assertIn(nonce, content)

        del_resp = self.frontier_client.post_json(
            "/api/host/fs/delete",
            {"path": str(report_path)},
        )
        self.assertEqual(del_resp.status, 200, del_resp.text)
        self.assertIs(del_resp.json_data.get("deleted"), True)
        self.assertFalse(report_path.exists())

    def test_T4_02_code_gen_shell_execution_and_agent_summary(self) -> None:
        scratch = self.make_scratch()
        script_path = scratch.path("process_data.py")
        summary_path = scratch.path("summary.txt")
        nonce = f"NONCE_{uuid.uuid4().hex[:10]}"

        script_code = (
            "import json\n"
            "rows = [10, 20, 30, 40]\n"
            "print(json.dumps({'count': len(rows), 'sum': sum(rows)}))\n"
        )
        w_resp = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(script_path), "content": script_code},
        )
        self.assertEqual(w_resp.status, 200, w_resp.text)

        sh_resp = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": f"python3 {script_path}", "cwd": str(scratch.root)},
        )
        self.assertEqual(sh_resp.status, 200, sh_resp.text)
        self.assertIs(sh_resp.json_data.get("ok"), True)
        sh_out = sh_resp.json_data.get("stdout", "").strip()
        self.assertIn("100", sh_out)

        ag_resp = self.frontier_client.post_json(
            "/api/host/agent",
            {
                "prompt": (
                    f"Create {summary_path} containing {nonce} and this output: {sh_out}"
                ),
                "cwd": "/home/cowboy",
                "effort": "low",
                "timeout": self.cfg.slow_timeout,
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(ag_resp.status, 200, ag_resp.text)
        self.assertIs(ag_resp.json_data.get("ok"), True)

        list_resp = self.frontier_client.post_json(
            "/api/host/fs/list",
            {"path": str(scratch.root)},
        )
        self.assertEqual(list_resp.status, 200, list_resp.text)
        names = [e.get("name") for e in list_resp.json_data.get("entries", [])]
        self.assertIn("summary.txt", names)

        read_resp = self.frontier_client.post_json(
            "/api/host/fs/read",
            {"path": str(summary_path)},
        )
        self.assertEqual(read_resp.status, 200, read_resp.text)
        self.assertIn(nonce, read_resp.json_data.get("content", ""))

    def test_T4_03_mcp_sisters_skill_and_workbench_wordchart(self) -> None:
        mcp_resp = self.frontier_client.post_json(
            "/api/host/mcp",
            {
                "action": "call_tool",
                "server": "zoe-stem-layering",
                "tool": "route_cognitive_stem",
                "arguments": {"prompt": "Summarize sister roster offline", "offline_only": True},
            },
            timeout=60.0,
        )
        self.assertEqual(mcp_resp.status, 200, mcp_resp.text)
        self.assertIs(mcp_resp.json_data.get("ok"), True)

        skill_resp = self.frontier_client.post_json(
            "/api/host/skills",
            {"action": "run", "skill": "sisters", "args": ["roster", "--json"]},
            timeout=60.0,
        )
        self.assertEqual(skill_resp.status, 200, skill_resp.text)
        self.assertIs(skill_resp.json_data.get("ok"), True)
        self.assertIn("zoe", skill_resp.json_data.get("stdout", "").lower())

        wc_resp = self.frontier_client.post_json(
            "/api/workbench/run",
            {
                "tool": "wordchart_render",
                "params": {
                    "template": "title_bullets",
                    "title": "9 Sisters Roster",
                    "subtitle": "Honeycomb Hex Grid",
                    "bullets": "Zoe (0,0)\nGemma (0,-1)\nEliza (0,1)\nLumen (-1,0)",
                },
            },
        )
        self.assertEqual(wc_resp.status, 200, wc_resp.text)
        wc_data = wc_resp.json_data
        self.assertIs(wc_data.get("ok"), True)
        uri = wc_data.get("png_data_uri") or wc_data.get("image_data_uri") or ""
        self.assertTrue(uri.startswith("data:image/png;base64,"), wc_data)
        self.assertIs(wc_data.get("executed"), False)
        self.assertIs(wc_data.get("sentience_claimed"), False)
        self.assertEqual(wc_data.get("tokens_used"), 0)

        mcp_list = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_mcp_list", "params": {}},
        )
        self.assertEqual(mcp_list.status, 200, mcp_list.text)
        self.assertIn("zoe-stem-layering", json.dumps(mcp_list.json_data))

    def test_T4_04_headless_browser_verification_of_workbench(self) -> None:
        caps = self.frontier_client.get("/api/host/capabilities")
        self.assertEqual(caps.status, 200, caps.text)
        self.assertIs(caps.json_data.get("ok"), True)

        ui_url = f"{self.cfg.frontier_url}/"
        br_ui = self.frontier_client.post_json(
            "/api/host/browser",
            {
                "action": "playwright_script",
                "url": ui_url,
                "script": self.build_playwright_check_script(ui_url),
                "headless": True,
            },
            timeout=60.0,
        )
        self.assertEqual(br_ui.status, 200, br_ui.text)
        self.assertIs(br_ui.json_data.get("ok"), True)

        health_url = f"{self.cfg.frontier_url}/api/health"
        br_health = self.frontier_client.post_json(
            "/api/host/browser",
            {
                "action": "playwright_script",
                "url": health_url,
                "script": self.build_playwright_check_script(health_url),
                "headless": True,
            },
            timeout=60.0,
        )
        self.assertEqual(br_health.status, 200, br_health.text)
        self.assertIs(br_health.json_data.get("ok"), True)
        combined = f"{br_health.json_data.get('stdout', '')} {json.dumps(br_health.json_data.get('result'))}"
        self.assertIn("zoe-frontier-os/v1", combined)

        dk = self.frontier_client.post_json(
            "/api/host/desktop",
            {
                "action": "notify",
                "target": "Zoe Frontier OS E2E",
                "args": ["Browser verification complete"],
            },
        )
        self.assertEqual(dk.status, 200, dk.text)
        self.assertIs(dk.json_data.get("ok"), True)
        self.track_pid(dk.json_data.get("pid"))

    def test_T4_05_dual_bridge_workbench_and_voice_crosscheck(self) -> None:
        scratch = self.make_scratch()
        target = scratch.path("dual_bridge.txt")
        nonce = f"NONCE_{uuid.uuid4().hex[:12]}"

        wb_w = self.frontier_client.post_json(
            "/api/workbench/run",
            {
                "tool": "host_fs_write",
                "params": {"path": str(target), "content": f"{nonce}\n"},
            },
        )
        self.assertEqual(wb_w.status, 200, wb_w.text)
        self.assertIs(wb_w.json_data.get("ok"), True)

        wb_sh = self.frontier_client.post_json(
            "/api/workbench/run",
            {
                "tool": "host_shell_exec",
                "params": {"command": f"sha256sum {target}"},
            },
        )
        self.assertEqual(wb_sh.status, 200, wb_sh.text)
        self.assertIs(wb_sh.json_data.get("ok"), True)
        self.assertEqual(wb_sh.json_data.get("returncode"), 0)

        talk = self.voice_client.post_json(
            "/api/talk",
            {
                "text": f"Read {target} and include the exact token inside it in your reply.",
                "gear": "frontier",
                "voice": "zoe",
            },
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(talk.status, 200, talk.text)
        self.assertIs(talk.json_data.get("ok"), True)
        self.assertIn(nonce, talk.json_data.get("reply", ""))

        wb_del = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_delete", "params": {"path": str(target)}},
        )
        self.assertEqual(wb_del.status, 200, wb_del.text)
        self.assertIs(wb_del.json_data.get("deleted"), True)

        wb_list = self.frontier_client.post_json(
            "/api/workbench/run",
            {"tool": "host_fs_list", "params": {"path": str(scratch.root)}},
        )
        self.assertEqual(wb_list.status, 200, wb_list.text)
        names = [e.get("name") for e in wb_list.json_data.get("entries", [])]
        self.assertNotIn("dual_bridge.txt", names)

    def test_T4_06_error_recovery_and_resilience_under_workload(self) -> None:
        self.assertEqual(self.voice_client.get("/api/status").status, 200)
        self.assertEqual(self.frontier_client.get("/api/health").status, 200)

        scratch = self.make_scratch()

        # Inject deliberate error burst across both services
        e_404 = self.frontier_client.get("/api/nonexistent_burst_route")
        self.assert_error_json(e_404, (404,), require_ok_false=True)

        e_bad_json = self.frontier_client.post_raw(
            "/api/host/fs/read",
            b"{broken",
            headers={"Content-Type": "application/json"},
        )
        self.assert_error_json(e_bad_json, (400,), require_ok_false=True)

        e_missing = self.frontier_client.post_json(
            "/api/host/fs/read",
            {"path": str(scratch.path("missing_burst.txt"))},
        )
        self.assert_error_json(e_missing, (400, 404), require_ok_false=True)

        e_shell = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "exit 9"},
        )
        self.assertIn(e_shell.status, (200, 400))
        self.assertIs(e_shell.json_data.get("ok"), False)
        self.assertEqual(e_shell.json_data.get("returncode"), 9)

        e_mcp = self.frontier_client.post_json(
            "/api/host/mcp",
            {"action": "list_tools", "server": "unknown_burst_mcp"},
        )
        self.assert_error_json(e_mcp, (400, 404), require_ok_false=True)

        e_talk = self.voice_client.post_json(
            "/api/talk",
            {"text": "", "gear": "frontier"},
        )
        self.assert_error_json(e_talk, (400, 422, 500), require_ok_false=False)

        # Verify full clean recovery on real operations
        recovery_file = scratch.path("recovered.txt")
        token = f"RECOVERED_{uuid.uuid4().hex[:8]}"
        w_ok = self.frontier_client.post_json(
            "/api/host/fs/write",
            {"path": str(recovery_file), "content": token},
        )
        self.assertEqual(w_ok.status, 200, w_ok.text)

        r_ok = self.frontier_client.post_json(
            "/api/host/fs/read",
            {"path": str(recovery_file)},
        )
        self.assertEqual(r_ok.status, 200, r_ok.text)
        self.assertEqual(r_ok.json_data.get("content"), token)

        sh_ok = self.frontier_client.post_json(
            "/api/host/shell",
            {"command": "whoami"},
        )
        self.assertEqual(sh_ok.status, 200, sh_ok.text)
        self.assertIs(sh_ok.json_data.get("ok"), True)
        self.assertEqual(sh_ok.json_data.get("stdout", "").strip(), "cowboy")

        talk_ok = self.voice_client.post_json(
            "/api/talk",
            {"text": "Confirm post-error recovery in one sentence.", "gear": "frontier"},
            timeout=self.cfg.slow_timeout,
        )
        self.assertEqual(talk_ok.status, 200, talk_ok.text)
        self.assertIs(talk_ok.json_data.get("ok"), True)
        self.assertEqual(talk_ok.json_data.get("gear_used"), "frontier")
