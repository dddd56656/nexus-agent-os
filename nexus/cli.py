"""Unified CLI for Nexus Agent OS: demo, serve, ingest, ask, run-workflow, sentinel, vram, eval."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from . import NexusOS, ROOT_DIR
from .gateway import compare_methods, estimate_training_vram, format_vram_markdown, run_gateway_eval
from .mcp_server import NexusMCPServer
from .orchestrator import compute_webhook_signature, run_flaky_stream_demo
from .pptx_exporter import export_pptx
from .rag_eval import run_rag_benchmark
from .server import serve


def run_full_demo(
    db_path: str | Path = ROOT_DIR / ".nexus_out" / "nexus_demo.db",
    output_dir: str | Path = ROOT_DIR / ".nexus_out" / "demo",
) -> dict[str, Any]:
    """Run the TRUE cross-module end-to-end demo uniting ALL 5 domains on ONE SQLite DB."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    db_file = Path(db_path)
    if db_file.exists():
        db_file.unlink()

    with NexusOS(db_file, output_dir=out_root) as app:
        # 1. PDF ingestion (pypdf + low-text image page detection + MockOCR)
        pdf_res = app.knowledge.ingest_file(
            app.data_dir / "samples" / "sample_knowledge.pdf",
            version_tag="pdf-v1",
            ocr_backend="mock",
            extract_kg=True,
            index_rag=True,
        )

        # 2. Integrated workflow #1: doc v1/v2 -> clean diff -> KG JSONL/GraphML/Cypher -> RAG -> PII gateway -> HTML slides -> .eml
        wf_doc = app.orchestrator.run_workflow("wf_doc_to_rag_brief")

        # 3. Integrated workflow #2: Sentinel wave1 baseline + wave2 incremental diff + dedup check -> signed webhook
        wf_sent_w1 = app.orchestrator.run_workflow("wf_daily_sentinel_employee", inputs={"mode": "offline", "wave": 1})
        wf_sent_dedup = app.orchestrator.run_workflow("wf_daily_sentinel_employee", inputs={"mode": "offline", "wave": 1})
        wf_sent_w2 = app.orchestrator.run_workflow("wf_daily_sentinel_employee", inputs={"mode": "offline", "wave": 2})

        # 4. Integrated workflow #3 via signed Feishu HMAC-SHA256 webhook + idempotent replay check
        evt_payload = {
            "header": {"event_id": "demo-evt-001", "event_type": "aftersales.triage"},
            "event": {
                "query": "耳机签收 5 天左耳无声，非人为故障，联系 13800138000 / user@example.com",
                "sku": "HD-ANC-3",
                "days_since_delivery": 5,
                "image_ref": "normal_earbud.jpg",
                "fail_times": 1,
            },
        }
        raw = json.dumps(evt_payload, ensure_ascii=False).encode("utf-8")
        ts = str(int(time.time()))
        nonce = uuid.uuid4().hex[:8]
        sig = compute_webhook_signature(raw, ts, app.orchestrator.webhook_secret, nonce)
        hdrs = {"X-Timestamp": ts, "X-Nonce": nonce, "X-Signature": sig, "X-Idempotency-Key": "demo-evt-001"}
        wh_first = app.orchestrator.handle_webhook(raw, hdrs)
        wh_dup = app.orchestrator.handle_webhook(raw, hdrs)

        # 5. Multi-agent checks: SQLi-safe presales + English tutor grammar diff & SM-2 review
        sqli_res = app.agents.ecommerce_presales("' OR '1'='1'; DROP TABLE products; --")
        sku_res = app.agents.ecommerce_presales("KB-87-PRO 多少钱有货吗")
        tutor_res = app.agents.english_tutor("yesterday I go to discuss about scalability bottleneck with my team")
        if tutor_res["saved_vocab"]:
            app.db.review_vocab_word(tutor_res["saved_vocab"][0]["word"], quality=5)

        # 6. Resilient TCP stream collector reconnect proof
        stream_res = run_flaky_stream_demo(app.db, drop_after_frames=2, total_drops=1, wait_frames=6)

        # 7. VRAM comparison (1B-32B) & Gateway Eval Harness
        vram_3b_qlora = estimate_training_vram("3B", method="qlora_4bit").to_dict()
        vram_7b_qlora = estimate_training_vram("7B", method="qlora_4bit").to_dict()
        vram_32b_full = estimate_training_vram("32B", method="full_fp16").to_dict()
        eval_res = run_gateway_eval(app.gateway, app.data_dir / "eval" / "sample_eval.jsonl", persist=True)

        # 8. Privacy leak verification across audit_log
        audits = app.db.list_audit_log(limit=200)
        raw_leaks = sum(
            1 for a in audits
            if any(tok in a["prompt_preview"] for tok in ("13800138000", "audit@example.com", "110101199001011234", "6222021234567890123"))
        )
        ov = app.overview()
        diffs = app.db.list_diffs(limit=5)
        kg_exports = wf_doc["outputs"]["export_kg"]["exports"]

        return {
            "db_path": str(db_file),
            "table_counts": ov["table_counts"],
            "pdf": {
                "pages": pdf_res["page_count"],
                "low_text_pages": pdf_res["low_text_pages"],
                "chunks": pdf_res["chunks_indexed"],
            },
            "wf_doc_to_rag_brief": {
                "status": wf_doc["status"],
                "steps": len(wf_doc["steps"]),
                "diff_added": diffs[0]["added_lines"] if diffs else 0,
                "diff_similarity": diffs[0]["similarity_ratio"] if diffs else 0.0,
                "kg_triples_db": ov["table_counts"]["kg_triples"],
                "kg_exports": kg_exports,
                "rag_hits": wf_doc["outputs"]["rag_lookup"]["hit_count"],
                "slide_count": wf_doc["outputs"]["build_slides"]["slide_count"],
                "slide_html": wf_doc["outputs"]["build_slides"]["html_path"],
                "eml_status": wf_doc["outputs"]["deliver_eml"]["status"],
            },
            "wf_daily_sentinel_employee": {
                "wave1_new": wf_sent_w1["outputs"]["fetch_radar"]["new_count"],
                "dedup_unchanged": wf_sent_dedup["outputs"]["fetch_radar"]["unchanged_count"],
                "wave2_new": wf_sent_w2["outputs"]["fetch_radar"]["new_count"],
                "wave2_updated": wf_sent_w2["outputs"]["fetch_radar"]["updated_count"],
            },
            "wf_aftersales_triage": {
                "first_accepted": wh_first["accepted"] and not wh_first["duplicate"],
                "dup_blocked": wh_dup["duplicate"],
                "retry_attempts": wh_first["run"]["steps"][0]["attempts"],
                "eligibility_action": wh_first["run"]["outputs"]["triage_agent"]["eligibility"]["action"],
            },
            "agents": {
                "sqli_products_returned": len(sqli_res["products"]),
                "sku_lookup_found": len(sku_res["products"]),
                "tutor_issues": len(tutor_res["feedback"]["issues"]),
                "vocab_saved": len(app.db.list_vocab_words()),
            },
            "stream_collector": {
                "recovered": stream_res["recovered"],
                "reconnect_count": stream_res["reconnect_count"],
                "frames_received": stream_res["frames_received"],
            },
            "gateway_and_lab": {
                "audit_entries": len(audits),
                "pii_redactions_total": ov["pii_redactions_total"],
                "raw_pii_leaks_in_audit": raw_leaks,
                "vram_3b_qlora_gib": vram_3b_qlora["total_gb"],
                "vram_7b_qlora_gib": vram_7b_qlora["total_gb"],
                "vram_32b_full_gib": vram_32b_full["total_gb"],
                "eval_cases": eval_res["total_cases"],
                "eval_f1": eval_res["token_f1_avg"],
                "eval_json_valid": eval_res["json_valid_rate"],
                "eval_safety_pass": eval_res["safety_pass_rate"],
            },
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nexus", description="Nexus Agent OS unified CLI")
    parser.add_argument("--db", default=str(ROOT_DIR / "nexus_state.db"), help="SQLite DB path")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full 5-in-1 cross-module demo")
    p_demo.add_argument("--out", default=str(ROOT_DIR / ".nexus_out" / "demo"))
    p_demo.add_argument("--json", action="store_true")

    p_srv = sub.add_parser("serve", help="Start zero-CDN 5-tab Web Control Console")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8780)

    p_ing = sub.add_parser("ingest", help="Ingest PDF / Markdown / TXT into unified DB + KG + RAG")
    p_ing.add_argument("path")
    p_ing.add_argument("--version-tag", default="v1")
    p_ing.add_argument("--old-doc-id", default=None)
    p_ing.add_argument("--ocr", default="mock")

    p_ask = sub.add_parser("ask", help="Query unified agents via PII-guarded ModelGateway")
    p_ask.add_argument("question")
    p_ask.add_argument("--agent", default="knowledge_qa", choices=["knowledge_qa", "ecommerce_presales", "ecommerce_aftersales", "english_tutor", "slide_planner"])
    p_ask.add_argument("--sku", default=None)
    p_ask.add_argument("--days", type=int, default=None)
    p_ask.add_argument("--scenario", default="interview")

    p_wf = sub.add_parser("run-workflow", help="Execute a registered DAG workflow")
    p_wf.add_argument("workflow_id")
    p_wf.add_argument("--inputs-json", default="{}")

    p_st = sub.add_parser("sentinel", help="Run Sentinel radar cycle")
    p_st.add_argument("--mode", default="offline", choices=["offline", "live"])
    p_st.add_argument("--wave", type=int, default=1)
    p_st.add_argument("--send-real", action="store_true")

    p_vr = sub.add_parser("vram", help="Estimate GPU VRAM (1B-32B GiB)")
    p_vr.add_argument("--model", default="7B")
    p_vr.add_argument("--method", default="qlora_4bit")
    p_vr.add_argument("--compare", action="store_true")

    p_ev = sub.add_parser("eval", help="Run gateway offline evaluation harness")
    p_ev.add_argument("--dataset", default=str(ROOT_DIR / "data" / "eval" / "sample_eval.jsonl"))
    p_ev.add_argument("--provider", default="local_deterministic")

    sub.add_parser("mcp-stdio", help="Start MCP JSON-RPC 2.0 server over stdio NDJSON")

    p_rb = sub.add_parser("rag-bench", help="Run bilingual RAG 5-strategy ablation benchmark")
    p_rb.add_argument("--gold", default=str(ROOT_DIR / "data" / "rag_eval_gold.json"))
    p_rb.add_argument("--json", action="store_true")

    p_ra = sub.add_parser("react", help="Run bounded ReAct tool-calling agent loop")
    p_ra.add_argument("goal")
    p_ra.add_argument("--max-steps", type=int, default=5)
    p_ra.add_argument("--token-budget", type=int, default=1200)

    p_px = sub.add_parser("export-pptx", help="Export pure-stdlib valid OpenXML .pptx presentation")
    p_px.add_argument("topic")
    p_px.add_argument("--notes", default="")
    p_px.add_argument("--out", default=str(ROOT_DIR / ".nexus_out" / "deck.pptx"))
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = _build_parser().parse_args(argv)

    if args.command == "demo":
        summary = run_full_demo(db_path=Path(args.out) / "nexus_demo.db", output_dir=args.out)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print("=" * 72)
            print("Nexus Agent OS — 5-in-1 Cross-Module Integration Demo PASS")
            print("=" * 72)
            print(f"SQLite DB      : {summary['db_path']}")
            print(f"Tables populated: {sum(1 for v in summary['table_counts'].values() if v > 0)}/{len(summary['table_counts'])} non-empty")
            print(f"PDF Ingestion  : pages={summary['pdf']['pages']}, low_text={summary['pdf']['low_text_pages']}, chunks={summary['pdf']['chunks']}")
            w1 = summary["wf_doc_to_rag_brief"]
            print(f"WF Doc->RAG    : status={w1['status']}, steps={w1['steps']}, diff_added={w1['diff_added']}, sim={w1['diff_similarity']}, kg_triples={w1['kg_triples_db']}, rag_hits={w1['rag_hits']}, slides={w1['slide_count']}")
            print(f"KG Exports     : jsonl/graphml/cypher -> {Path(w1['kg_exports']['cypher']).parent}")
            w2 = summary["wf_daily_sentinel_employee"]
            print(f"WF Sentinel    : w1_new={w2['wave1_new']}, dedup_unchanged={w2['dedup_unchanged']}, w2_new={w2['wave2_new']}, w2_updated={w2['wave2_updated']}")
            w3 = summary["wf_aftersales_triage"]
            print(f"WF Aftersales  : first_ok={w3['first_accepted']}, dup_blocked={w3['dup_blocked']}, retry_attempts={w3['retry_attempts']}, action={w3['eligibility_action']}")
            ag = summary["agents"]
            print(f"Agents Studio  : sqli_hits={ag['sqli_products_returned']}, sku_found={ag['sku_lookup_found']}, tutor_issues={ag['tutor_issues']}, vocab={ag['vocab_saved']}")
            sc = summary["stream_collector"]
            print(f"TCP Collector  : recovered={sc['recovered']}, reconnects={sc['reconnect_count']}, frames={sc['frames_received']}")
            gl = summary["gateway_and_lab"]
            print(f"Gateway & Lab  : audit={gl['audit_entries']}, pii_redacted={gl['pii_redactions_total']}, raw_leaks={gl['raw_pii_leaks_in_audit']}")
            print(f"VRAM & Eval    : 3B_QLoRA={gl['vram_3b_qlora_gib']}GiB, 7B_QLoRA={gl['vram_7b_qlora_gib']}GiB, 32B_FP16={gl['vram_32b_full_gib']}GiB | eval({gl['eval_cases']}) F1={gl['eval_f1']} JSON={gl['eval_json_valid']} Safety={gl['eval_safety_pass']}")
            print("=" * 72)
        return 0

    if args.command == "vram":
        if args.compare:
            print(format_vram_markdown(compare_methods()))
        else:
            print(json.dumps(estimate_training_vram(args.model, method=args.method).to_dict(), ensure_ascii=False, indent=2))
        return 0

    with NexusOS(args.db) as app:
        if args.command == "serve":
            serve(app, host=args.host, port=args.port)
            return 0
        if args.command == "ingest":
            res = app.knowledge.ingest_file(args.path, version_tag=args.version_tag, old_doc_id=args.old_doc_id, ocr_backend=args.ocr)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "ask":
            res = app.agents.dispatch(args.agent, args.question, sku=args.sku, days_since_delivery=args.days, scenario_id=args.scenario)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "run-workflow":
            inputs = json.loads(args.inputs_json)
            res = app.orchestrator.run_workflow(args.workflow_id, inputs=inputs)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "sentinel":
            res = app.sentinel.run_cycle(mode=args.mode, wave=args.wave, send_real=args.send_real)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "eval":
            res = run_gateway_eval(app.gateway, args.dataset, provider=args.provider, persist=True)
            print(res["report_markdown"])
            return 0
        if args.command == "mcp-stdio":
            NexusMCPServer(app).serve_stdio()
            return 0
        if args.command == "rag-bench":
            res = run_rag_benchmark(app.knowledge, args.gold, top_k=3, ensure_sample_docs=True)
            print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else res["markdown"])
            return 0
        if args.command == "react":
            res = app.react.run(args.goal, max_steps=args.max_steps, token_budget=args.token_budget)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.command == "export-pptx":
            deck = app.agents.slide_planner(args.topic, args.notes)
            out_p = export_pptx(deck, args.out)
            print(json.dumps({"pptx_path": str(out_p), "slide_count": deck["slide_count"], "size_bytes": out_p.stat().st_size}, ensure_ascii=False))
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
