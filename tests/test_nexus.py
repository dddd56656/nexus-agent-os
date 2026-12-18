"""Comprehensive cross-module end-to-end tests for Nexus Agent OS."""

from __future__ import annotations

import json
import re
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from nexus import NexusOS, ROOT_DIR
from nexus.gateway import (
    ModelGateway,
    compare_methods,
    estimate_inference_vram,
    estimate_training_vram,
    restore_pii,
    run_gateway_eval,
    scrub_pii,
)
from nexus.mcp_server import (
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    NexusMCPServer,
)
from nexus.orchestrator import (
    CycleError,
    WorkflowDefinition,
    compute_webhook_signature,
    run_flaky_stream_demo,
    validate_and_sort_dag,
)
from nexus.pptx_exporter import build_pptx_bytes, validate_pptx_archive
from nexus.rag_eval import STRATEGIES, run_rag_benchmark
from nexus.server import create_server


class NexusIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="nexus_test_")
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "test_nexus.db"
        self.out_dir = self.tmp_dir / "out"
        self.app = NexusOS(self.db_path, output_dir=self.out_dir)

    def tearDown(self) -> None:
        self.app.close()
        self._tmp.cleanup()

    def test_01_pdf_diff_kg_rag_and_db_reload(self) -> None:
        pdf_res = self.app.knowledge.ingest_file(
            ROOT_DIR / "data" / "samples" / "sample_knowledge.pdf",
            version_tag="pdf-v1",
            ocr_backend="mock",
        )
        self.assertGreaterEqual(pdf_res["page_count"], 2)
        self.assertGreaterEqual(len(pdf_res["low_text_pages"]), 1)
        self.assertGreater(pdf_res["chunks_indexed"], 0)

        v1 = self.app.knowledge.ingest_file(ROOT_DIR / "data" / "samples" / "sample_doc_v1.txt", version_tag="v1")
        v2 = self.app.knowledge.ingest_file(
            ROOT_DIR / "data" / "samples" / "sample_doc_v2.txt",
            version_tag="v2",
            old_doc_id=v1["doc_id"],
        )
        self.assertIsNotNone(v2["diff"])
        self.assertGreater(v2["diff"]["added_lines"], 0)
        self.assertGreater(v2["clean_stats"]["boilerplate_removed"], 0)
        self.assertGreaterEqual(len(self.app.db.list_triples()), 8)

        exports = self.app.knowledge.export_kg(self.out_dir / "kg_check")
        self.assertTrue(Path(exports["jsonl"]).is_file())
        self.assertTrue(Path(exports["cypher"]).is_file())
        cypher_text = Path(exports["cypher"]).read_text(encoding="utf-8")
        self.assertIn("MERGE (s:Entity", cypher_text)
        # Ensure GraphML is well-formed XML
        tree = ET.parse(exports["graphml"])
        self.assertIn("graphml", tree.getroot().tag)

        # Reload RAG index from SQLite chunks and confirm citations + KG triples return
        loaded = self.app.knowledge.reload_from_db()
        self.assertGreater(loaded, 0)
        res = self.app.knowledge.query("Neo4j Cypher 知识图谱导出", top_k=3, include_kg=True)
        self.assertGreaterEqual(len(res["citations"]), 1)
        self.assertTrue(res["citations"][0]["citation"].startswith("["))
        self.assertGreaterEqual(len(res["kg_triples"]), 1)

    def test_02_pii_scrubbed_before_external_llm_transport(self) -> None:
        captured: dict[str, object] = {}

        def mock_transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
            captured["url"] = url
            captured["payload"] = payload
            return {"model": "mock-ext", "choices": [{"message": {"content": "脱敏后已处理"}}]}

        gw = ModelGateway(
            self.app.db,
            default_provider="openai_compat",
            openai_base_url="https://mock.local/v1",
            openai_api_key="sk-mock",
            transport=mock_transport,
        )
        raw_phone = "13800138000"
        raw_email = "alice@secret.org"
        raw_id = "110101199001011234"
        raw_card = "6222021234567890123"
        prompt = f"用户电话 {raw_phone}，邮箱 {raw_email}，身份证 {raw_id}，银行卡 {raw_card}。"
        resp = gw.complete(prompt, system=f"backup={raw_email}", component="unit_test", action="pii_check")

        sent_json = json.dumps(captured["payload"], ensure_ascii=False)
        for leak in (raw_phone, raw_email, raw_id, raw_card):
            self.assertNotIn(leak, sent_json)
        for tag in ("[PHONE]", "[EMAIL]", "[ID_CARD]", "[BANK_CARD]"):
            self.assertIn(tag, sent_json)
        self.assertEqual(resp.pii_redactions["phone"], 1)
        self.assertEqual(resp.pii_redactions["email"], 2)
        self.assertEqual(resp.pii_redactions["id_card"], 1)
        self.assertEqual(resp.pii_redactions["bank_card"], 1)

        # Verify audit_log also holds zero raw PII
        audits = self.app.db.list_audit_log(limit=10)
        self.assertGreaterEqual(len(audits), 1)
        for leak in (raw_phone, raw_email, raw_id, raw_card):
            self.assertNotIn(leak, audits[0]["prompt_preview"])

        # Reversible local map check
        scrubbed, cnt, rmap = scrub_pii(prompt, reversible=True)
        self.assertEqual(sum(cnt.values()), 4)
        self.assertEqual(restore_pii(scrubbed, rmap), prompt)

    def test_03_gateway_fallback_audit(self) -> None:
        def boom(url, payload, headers, timeout):
            raise RuntimeError("upstream 503")

        gw = ModelGateway(self.app.db, default_provider="deepseek", deepseek_api_key="sk-fake", transport=boom)
        resp = gw.complete("请总结 QLoRA 优势", component="fallback_test")
        self.assertTrue(resp.fallback_used)
        self.assertEqual(resp.provider, "local_deterministic")
        self.assertIn("QLoRA", resp.text)
        audits = self.app.db.list_audit_log(limit=5)
        self.assertEqual(audits[0]["status"], "fallback")

    def test_04_dag_cycle_rejection_and_dead_letter_isolation(self) -> None:
        cyc = WorkflowDefinition.from_dict(
            {
                "id": "wf_cycle",
                "name": "cycle",
                "nodes": [
                    {"id": "a", "type": "transform", "depends_on": ["b"]},
                    {"id": "b", "type": "transform", "depends_on": ["a"]},
                ],
            }
        )
        with self.assertRaises(CycleError):
            validate_and_sort_dag(cyc)

        dlq_wf = WorkflowDefinition.from_dict(
            {
                "id": "wf_dlq",
                "name": "dlq",
                "nodes": [
                    {
                        "id": "bad_step",
                        "type": "fail_once",
                        "retries": 1,
                        "backoff_sec": 0.0,
                        "on_failure": "dead_letter",
                        "config": {"fail_times": 5},
                    },
                    {"id": "ok_step", "type": "transform", "config": {"fields": {"ok": True}}},
                ],
            }
        )
        run = self.app.orchestrator.run_workflow(dlq_wf)
        self.assertEqual(run["status"], "partial_failed")
        self.assertEqual(len(run["dead_letters"]), 1)
        self.assertEqual(len(self.app.db.list_dead_letters()), 1)
        self.assertEqual(run["outputs"]["ok_step"]["ok"], True)

    def test_05_wf_doc_to_rag_brief_real_nodes(self) -> None:
        run = self.app.orchestrator.run_workflow("wf_doc_to_rag_brief")
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual(len(run["steps"]), 7)
        self.assertGreater(run["outputs"]["rag_lookup"]["hit_count"], 0)
        self.assertGreater(run["outputs"]["export_kg"]["total_db_triples"], 0)
        slide_html = Path(run["outputs"]["build_slides"]["html_path"])
        self.assertTrue(slide_html.is_file())
        html_text = slide_html.read_text(encoding="utf-8")
        self.assertNotRegex(html_text, r"<(?:script|link|img)[^>]+(?:src|href)=[\"']https?://")
        eml_path = self.out_dir / "emails" / "doc_to_rag_brief.eml"
        self.assertTrue(eml_path.is_file())
        self.assertGreater(self.app.db.list_audit_log(limit=1)[0]["redacted_count"], 0)

    def test_06_sentinel_three_waves_via_workflow(self) -> None:
        r1 = self.app.orchestrator.run_workflow("wf_daily_sentinel_employee", inputs={"mode": "offline", "wave": 1})
        w1 = r1["outputs"]["fetch_radar"]
        self.assertGreater(w1["new_count"], 0)
        self.assertTrue(Path(w1["mail"]["eml_path"]).is_file())

        r2 = self.app.orchestrator.run_workflow("wf_daily_sentinel_employee", inputs={"mode": "offline", "wave": 1})
        dedup = r2["outputs"]["fetch_radar"]
        self.assertEqual(dedup["new_count"], 0)
        self.assertEqual(dedup["updated_count"], 0)
        self.assertGreater(dedup["unchanged_count"], 0)

        r3 = self.app.orchestrator.run_workflow("wf_daily_sentinel_employee", inputs={"mode": "offline", "wave": 2})
        w2 = r3["outputs"]["fetch_radar"]
        self.assertGreater(w2["new_count"] + w2["updated_count"], 0)
        self.assertTrue(r3["outputs"]["notify_signed"]["delivered"])

    def test_07_webhook_hmac_replay_feishu_v2_and_idempotency(self) -> None:
        payload = {
            "header": {"event_id": "evt-test-42", "event_type": "aftersales.triage"},
            "event": {"query": "耳机签收 5 天左耳无声，电话 13900139000", "sku": "HD-ANC-3", "days_since_delivery": 5, "fail_times": 1},
        }
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        ts = str(int(time.time()))
        nonce = "abc123"
        bad = self.app.orchestrator.handle_webhook(raw, {"X-Timestamp": ts, "X-Nonce": nonce, "X-Signature": "deadbeef"})
        self.assertEqual(bad["http_status"], 401)

        stale = self.app.orchestrator.handle_webhook(
            raw,
            {
                "X-Timestamp": str(int(time.time()) - 9999),
                "X-Nonce": nonce,
                "X-Signature": compute_webhook_signature(raw, str(int(time.time()) - 9999), self.app.orchestrator.webhook_secret, nonce),
            },
        )
        self.assertEqual(stale["http_status"], 401)

        sig = compute_webhook_signature(raw, ts, self.app.orchestrator.webhook_secret, nonce)
        hdrs = {"X-Timestamp": ts, "X-Nonce": nonce, "X-Signature": sig, "X-Idempotency-Key": "evt-test-42"}
        ok = self.app.orchestrator.handle_webhook(raw, hdrs)
        self.assertEqual(ok["http_status"], 200)
        self.assertFalse(ok["duplicate"])
        self.assertEqual(ok["run"]["steps"][0]["attempts"], 2)  # retried once & recovered
        self.assertEqual(ok["run"]["outputs"]["triage_agent"]["eligibility"]["action"], "free_exchange_or_refund")

        dup = self.app.orchestrator.handle_webhook(raw, hdrs)
        self.assertTrue(dup["duplicate"])
        self.assertEqual(dup["run_id"], ok["run_id"])

        # Feishu v2 SHA-256 verification mode
        fs_sig = compute_webhook_signature(raw, ts, self.app.orchestrator.webhook_secret, nonce, mode="feishu_v2_sha256")
        payload2 = {**payload, "header": {"event_id": "evt-feishu-v2", "event_type": "aftersales.triage"}}
        raw2 = json.dumps(payload2, ensure_ascii=False).encode("utf-8")
        fs_sig2 = compute_webhook_signature(raw2, ts, self.app.orchestrator.webhook_secret, nonce, mode="feishu_v2_sha256")
        fs_res = self.app.orchestrator.handle_webhook(
            raw2,
            {"X-Lark-Request-Timestamp": ts, "X-Lark-Request-Nonce": nonce, "X-Lark-Signature": fs_sig2},
            mode="feishu_v2_sha256",
        )
        self.assertTrue(fs_res["accepted"])
        self.assertFalse(fs_res["duplicate"])

    def test_08_ecommerce_sqli_safety_and_aftersales_vlm(self) -> None:
        sqli = self.app.agents.ecommerce_presales("' OR '1'='1'; DROP TABLE products; --")
        self.assertEqual(len(sqli["products"]), 0)
        self.assertGreater(len(self.app.db.search_products(limit=20)), 0)

        sku = self.app.agents.ecommerce_presales("KB-87-PRO 多少钱有货吗")
        self.assertEqual(sku["products"][0]["sku"], "KB-87-PRO")

        vlm_res = self.app.agents.ecommerce_aftersales(
            "我的设备不能开机了", days_since_delivery=4, sku="HD-ANC-3", image_ref="water_stain_photo.png"
        )
        self.assertEqual(vlm_res["eligibility"]["action"], "paid_repair")
        self.assertTrue(vlm_res["vlm_report"]["suspected_human_damage"])
        self.assertGreaterEqual(len(vlm_res["citations"]), 1)

        non_human = self.app.agents.ecommerce_aftersales(
            "耳机签收 5 天左耳无声，非人为故障", days_since_delivery=5, sku="HD-ANC-3"
        )
        self.assertEqual(non_human["eligibility"]["action"], "free_exchange_or_refund")

    def test_09_english_tutor_grammar_diff_and_sm2(self) -> None:
        res = self.app.agents.english_tutor("yesterday I go to discuss about scalability bottleneck")
        self.assertTrue(res["feedback"]["has_changes"])
        self.assertIn("went", res["feedback"]["corrected"])
        self.assertGreaterEqual(len(res["saved_vocab"]), 1)
        word = res["saved_vocab"][0]["word"]
        rev1 = self.app.db.review_vocab_word(word, quality=5)
        self.assertEqual(rev1["interval_days"], 1)
        rev2 = self.app.db.review_vocab_word(word, quality=5)
        self.assertEqual(rev2["interval_days"], 3)
        self.assertEqual(rev2["review_count"], 2)

    def test_10_vram_estimator_invariants(self) -> None:
        for size in ("1B", "3B", "7B", "8B", "14B", "32B"):
            full = estimate_training_vram(size, method="full_fp16").total_gb
            lora = estimate_training_vram(size, method="lora_fp16").total_gb
            qlora = estimate_training_vram(size, method="qlora_4bit").total_gb
            self.assertGreater(full, lora)
            self.assertGreater(lora, qlora)
        self.assertLess(
            estimate_training_vram("3B", method="qlora_4bit").total_gb,
            estimate_training_vram("32B", method="qlora_4bit").total_gb,
        )
        fp16 = estimate_inference_vram("7B", "fp16")["total_gb"]
        q4 = estimate_inference_vram("7B", "q4_k_m")["total_gb"]
        self.assertGreater(fp16, q4)
        self.assertEqual(len(compare_methods()), 18)

    def test_11_eval_harness_and_persistence(self) -> None:
        res = run_gateway_eval(self.app.gateway, ROOT_DIR / "data" / "eval" / "sample_eval.jsonl", persist=True)
        self.assertGreaterEqual(res["total_cases"], 5)
        self.assertEqual(res["safety_pass_rate"], 1.0)
        self.assertEqual(res["json_valid_rate"], 1.0)
        self.assertGreaterEqual(len(self.app.db.list_eval_runs()), 1)

    def test_12_flaky_tcp_stream_collector_recovery(self) -> None:
        res = run_flaky_stream_demo(self.app.db, drop_after_frames=2, total_drops=1, wait_frames=6, timeout_sec=3.0)
        self.assertTrue(res["recovered"])
        self.assertGreaterEqual(res["reconnect_count"], 1)
        self.assertGreaterEqual(res["frames_received"], 6)
        self.assertGreaterEqual(len(self.app.db.list_collector_snapshots()), 1)

    def test_13_slide_planner_escapes_xss_and_zero_cdn(self) -> None:
        deck = self.app.agents.slide_planner("<script>alert(1)</script>", "## 章节\n- <b>要点</b>")
        self.assertNotIn("<script>alert(1)</script>", deck["html"])
        self.assertIn("&lt;script&gt;", deck["html"])
        self.assertNotRegex(deck["html"], r"<(?:script|link|img)[^>]+(?:src|href)=[\"']https?://")

    def test_14_live_http_server_all_five_tabs(self) -> None:
        server = create_server(self.app, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"

        def req(method: str, path: str, body: dict | None = None) -> tuple[int, str]:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
            r = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"}, method=method)
            try:
                with urllib.request.urlopen(r, timeout=10.0) as resp:
                    return resp.status, resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                return exc.code, exc.read().decode("utf-8")

        try:
            st, html = req("GET", "/")
            self.assertEqual(st, 200)
            self.assertIn("Nexus Agent OS", html)
            # Strict zero-CDN assertion on Web Console
            self.assertIsNone(re.search(r"<(?:script|link|img|iframe)[^>]+(?:src|href)=[\"']https?://", html, re.IGNORECASE))

            for ep in (
                "/health", "/api/overview", "/api/workflows", "/api/runs",
                "/api/documents", "/api/diffs", "/api/kg", "/api/products",
                "/api/vocab", "/api/scenarios", "/api/sentinel/reports",
                "/api/collector/status", "/api/audit", "/api/vram/compare", "/api/eval/runs",
            ):
                s, _ = req("GET", ep)
                self.assertEqual(s, 200, f"GET {ep} failed")

            # Tab 1: run workflow + webhook simulate & duplicate replay
            s, txt = req("POST", "/api/workflows/run", {"workflow_id": "wf_doc_to_rag_brief"})
            self.assertEqual(s, 200)
            self.assertEqual(json.loads(txt)["status"], "succeeded")

            s, wh1 = req("POST", "/api/webhooks/simulate", {"event_id": "http-evt-1"})
            self.assertEqual(s, 200)
            self.assertFalse(json.loads(wh1)["duplicate"])
            s, wh2 = req("POST", "/api/webhooks/simulate", {"event_id": "http-evt-1"})
            self.assertEqual(s, 200)
            self.assertTrue(json.loads(wh2)["duplicate"])

            # Tab 2: ingest PDF + KG exports + RAG query
            s, _ = req("POST", "/api/documents/ingest", {"sample": "sample_knowledge.pdf", "version_tag": "pdf-v1"})
            self.assertEqual(s, 200)
            for fmt in ("jsonl", "graphml", "cypher"):
                s, body = req("GET", f"/api/kg/export?format={fmt}")
                self.assertEqual(s, 200)
                self.assertGreater(len(body), 20)
            s, rq = req("POST", "/api/rag/query", {"query": "Cypher 知识图谱"})
            self.assertEqual(s, 200)
            self.assertGreater(len(json.loads(rq)["citations"]), 0)

            # Tab 3: agents
            s, ag = req("POST", "/api/agents/ask", {"agent": "ecommerce_presales", "query": "KB-87-PRO"})
            self.assertEqual(s, 200)
            self.assertEqual(json.loads(ag)["products"][0]["sku"], "KB-87-PRO")

            # Tab 4: sentinel & collector demo
            s, _ = req("POST", "/api/sentinel/run", {"mode": "offline", "wave": 1})
            self.assertEqual(s, 200)
            s, col = req("POST", "/api/collector/demo", {"drop_after_frames": 2, "total_drops": 1, "wait_frames": 6})
            self.assertEqual(s, 200)
            self.assertTrue(json.loads(col)["recovered"])

            # Tab 5: PII scrub, gateway complete, VRAM estimate, eval run
            s, sc = req("POST", "/api/gateway/scrub", {"text": "13800138000 a@b.com"})
            self.assertEqual(s, 200)
            self.assertNotIn("13800138000", json.loads(sc)["scrubbed"])
            s, _ = req("POST", "/api/gateway/complete", {"prompt": "13800138000 总结"})
            self.assertEqual(s, 200)
            s, _ = req("POST", "/api/vram/estimate", {"model": "7B", "method": "qlora_4bit"})
            self.assertEqual(s, 200)
            s, ev = req("POST", "/api/eval/run", {})
            self.assertEqual(s, 200)
            self.assertEqual(json.loads(ev)["safety_pass_rate"], 1.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_15_mcp_stdio_handshake_all_tools_and_errors(self) -> None:
        import io

        mcp = NexusMCPServer(self.app)
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nexus_ingest_text", "arguments": {"text": "MCPServer采用SQLite存储审计。\nMCPServer导出为Cypher脚本。", "source_name": "mcp_doc.md"}}}),
            json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nexus_rag_query", "arguments": {"query": "SQLite 审计", "top_k": 2}}}),
            json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "nexus_kg_neighbors", "arguments": {"entity": "MCPServer"}}}),
            json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "nexus_pii_scrub", "arguments": {"text": "call 13800138000 / a@b.com", "reversible": True}}}),
            json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "nexus_run_workflow", "arguments": {"workflow_id": "wf_daily_sentinel_employee", "inputs": {"mode": "offline", "wave": 1}}}}),
            json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "nexus_sentinel_latest", "arguments": {"limit": 2}}}),
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "nexus_vram_estimate", "arguments": {"model": "7B", "method": "qlora_4bit"}}}),
            "{bad json",
            json.dumps({"id": 11, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 12, "method": "nonexistent/method"}),
            json.dumps({"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "unknown_tool", "arguments": {}}}),
            json.dumps({"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "nexus_rag_query", "arguments": {}}}),
        ]
        out = io.StringIO()
        mcp.serve_stdio(io.StringIO("\n".join(lines) + "\n"), out)
        resps = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        # 15 responses (notification produces none)
        self.assertEqual(len(resps), 15)
        self.assertTrue(mcp.initialized)
        by_id = {r.get("id"): r for r in resps if r.get("id") is not None}
        self.assertEqual(by_id[1]["result"]["serverInfo"]["name"], "nexus-agent-os-mcp")
        self.assertEqual(by_id[2]["result"], {})
        self.assertEqual(len(by_id[3]["result"]["tools"]), 7)
        for tid in range(4, 11):
            self.assertFalse(by_id[tid]["result"]["isError"], f"Tool call id={tid} failed")
        self.assertGreaterEqual(by_id[6]["result"]["structuredContent"]["count"], 1)
        self.assertNotIn("13800138000", by_id[7]["result"]["structuredContent"]["scrubbed"])
        self.assertEqual(by_id[8]["result"]["structuredContent"]["status"], "succeeded")
        self.assertGreaterEqual(by_id[9]["result"]["structuredContent"]["count"], 1)
        self.assertGreater(by_id[10]["result"]["structuredContent"]["training"]["total_gb"], 1.0)
        # Error code assertions
        parse_err = next(r for r in resps if r.get("id") is None)
        self.assertEqual(parse_err["error"]["code"], JSONRPC_PARSE_ERROR)
        self.assertEqual(by_id[11]["error"]["code"], JSONRPC_INVALID_REQUEST)
        self.assertEqual(by_id[12]["error"]["code"], JSONRPC_METHOD_NOT_FOUND)
        self.assertEqual(by_id[13]["error"]["code"], JSONRPC_INVALID_PARAMS)
        self.assertEqual(by_id[14]["error"]["code"], JSONRPC_INVALID_PARAMS)
        self.assertEqual(self.app.db.count_mcp_audit_calls(), 7)

    def test_16_pptx_exporter_valid_openxml_archive(self) -> None:
        deck = self.app.agents.slide_planner(
            'Nexus v2.0 <汇报> & "架构"',
            "## 核心模块\n- 纯标准库 OpenXML `.pptx` 导出\n- MCP stdio & ReAct\n## 评测\n- BM25 / TF-IDF / RRF / KG",
        )
        data = build_pptx_bytes(deck)
        check = validate_pptx_archive(data)
        self.assertTrue(check["valid"], f"Invalid PPTX: {check['errors']}")
        self.assertEqual(check["slide_count"], deck["slide_count"])
        self.assertEqual(check["notes_count"], deck["slide_count"])
        self.assertGreater(check["relationships_checked"], 10)
        self.assertGreater(check["size_bytes"], 3000)

    def test_17_rag_ablation_benchmark_deterministic(self) -> None:
        gold = ROOT_DIR / "data" / "rag_eval_gold.json"
        b1 = run_rag_benchmark(self.app.knowledge, gold, top_k=3, ensure_sample_docs=True)
        b2 = run_rag_benchmark(self.app.knowledge, gold, top_k=3, ensure_sample_docs=True)
        self.assertEqual(b1["queries"], 18)
        self.assertEqual(b1["strategies"], b2["strategies"])
        names = [s["strategy"] for s in b1["strategies"]]
        self.assertEqual(names, list(STRATEGIES))
        for row in b1["strategies"]:
            self.assertGreaterEqual(row["recall_at_3"], row["recall_at_1"])
            for k in ("recall_at_1", "recall_at_3", "mrr", "ndcg_at_3"):
                self.assertGreaterEqual(row[k], 0.0)
                self.assertLessEqual(row[k], 1.0)
        self.assertIn("Recall@1", b1["markdown"])

    def test_18_react_agent_budget_guard_and_trace_persistence(self) -> None:
        res = self.app.react.run(
            "HD-ANC-3 耳机签收 5 天左耳无声，非人为故障，电话 13800138000，顺便估算 7B QLoRA 显存",
            max_steps=5,
            token_budget=1500,
        )
        self.assertEqual(res["status"], "succeeded")
        self.assertGreaterEqual(res["steps_used"], 3)
        self.assertNotIn("13800138000", json.dumps(res, ensure_ascii=False))
        self.assertGreaterEqual(len(self.app.db.list_react_runs()), 1)

        capped = self.app.react.run("HD-ANC-3 退货政策 7B QLoRA", max_steps=1, token_budget=1500)
        self.assertEqual(capped["status"], "max_steps_reached")
        self.assertEqual(capped["steps_used"], 1)

        low_budget = self.app.react.run("HD-ANC-3 退货政策 7B QLoRA", max_steps=5, token_budget=25)
        self.assertEqual(low_budget["status"], "budget_exceeded")

    def test_19_openapi_metrics_and_pptx_http_endpoints(self) -> None:
        server = create_server(self.app, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(f"{base}/openapi.json", timeout=10.0) as resp:
                spec = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(spec["openapi"], "3.1.0")
                for p in ("/api/rag/bench", "/api/slides/export-pptx", "/api/react/run", "/metrics"):
                    self.assertIn(p, spec["paths"])

            with urllib.request.urlopen(f"{base}/api/rag/bench", timeout=10.0) as resp:
                bench = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(bench["strategies"]), 5)

            req_react = urllib.request.Request(
                f"{base}/api/react/run",
                data=json.dumps({"goal": "KB-87-PRO 库存与 3B QLoRA 显存", "max_steps": 4}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_react, timeout=10.0) as resp:
                rr = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rr["status"], "succeeded")

            with urllib.request.urlopen(f"{base}/api/react/runs", timeout=10.0) as resp:
                self.assertGreaterEqual(len(json.loads(resp.read().decode("utf-8"))["runs"]), 1)

            req_pptx = urllib.request.Request(
                f"{base}/api/slides/export-pptx",
                data=json.dumps({"topic": "HTTP PPTX 验证", "notes": "## 要点\n- 有效 OpenXML"}, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_pptx, timeout=10.0) as resp:
                self.assertIn("presentationml.presentation", resp.headers.get("Content-Type", ""))
                pptx_bytes = resp.read()
                self.assertTrue(validate_pptx_archive(pptx_bytes)["valid"])

            with urllib.request.urlopen(f"{base}/metrics", timeout=10.0) as resp:
                metrics_text = resp.read().decode("utf-8")
                self.assertIn("nexus_documents_total", metrics_text)
                self.assertIn("nexus_mcp_calls_total", metrics_text)
                self.assertIn("nexus_react_runs_total 1", metrics_text)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
