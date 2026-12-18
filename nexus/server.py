"""Zero-dependency HTTP REST server & 5-tab Web Control Console for Nexus Agent OS."""

from __future__ import annotations

import json
import mimetypes
import re
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import NexusOS
from .gateway import (
    compare_methods,
    estimate_inference_vram,
    estimate_training_vram,
    run_gateway_eval,
    scrub_pii,
)
from .knowledge import render_triples_cypher, render_triples_graphml
from .orchestrator import (
    WorkflowError,
    build_execution_layers,
    compute_webhook_signature,
    run_flaky_stream_demo,
    rust_extension_available,
    WorkflowDefinition,
)
from .pptx_exporter import build_pptx_bytes
from .rag_eval import run_rag_benchmark

STATIC_DIR = Path(__file__).resolve().parent / "static"


def build_openapi_spec(version: str = "2.0.0") -> dict[str, Any]:
    """OpenAPI 3.1.0 specification covering all Nexus Agent OS REST endpoints."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Nexus Agent OS API",
            "version": version,
            "description": "Self-hosted AI digital employee & document intelligence platform (single WAL SQLite + mandatory PII-scrubbing gateway + MCP stdio + pure-stdlib PPTX).",
        },
        "paths": {
            "/health": {"get": {"summary": "Liveness & runtime feature flags"}},
            "/metrics": {"get": {"summary": "Prometheus text exposition metrics"}},
            "/openapi.json": {"get": {"summary": "OpenAPI 3.1 specification"}},
            "/api/overview": {"get": {"summary": "Unified SQLite KPI counts & gateway status"}},
            "/api/workflows": {"get": {"summary": "List registered DAG workflows & layers"}},
            "/api/workflows/run": {"post": {"summary": "Execute a DAG workflow by id"}},
            "/api/runs": {"get": {"summary": "List workflow runs"}},
            "/api/runs/{run_id}": {"get": {"summary": "Get workflow run trace & steps"}},
            "/api/dead-letters": {"get": {"summary": "List dead-lettered workflow steps"}},
            "/api/webhooks/feishu": {"post": {"summary": "HMAC-SHA256 / Feishu v2 verified webhook receiver"}},
            "/api/webhooks/simulate": {"post": {"summary": "Signed webhook simulation & idempotency replay"}},
            "/api/documents": {"get": {"summary": "List ingested documents"}},
            "/api/documents/ingest": {"post": {"summary": "Ingest sample PDF/text or custom Markdown"}},
            "/api/diffs": {"get": {"summary": "List document incremental difflib reports"}},
            "/api/kg": {"get": {"summary": "List Knowledge Graph nodes & triples"}},
            "/api/kg/export": {"get": {"summary": "Export KG as jsonl | graphml | cypher"}},
            "/api/rag/query": {"post": {"summary": "Hybrid BM25+TF-IDF RAG + KG query"}},
            "/api/rag/bench": {"get": {"summary": "Run bilingual RAG 5-strategy ablation benchmark"}},
            "/api/agents/ask": {"post": {"summary": "Dispatch to knowledge_qa / presales / aftersales / tutor / slide_planner"}},
            "/api/react/run": {"post": {"summary": "Execute bounded ReAct tool-calling loop"}},
            "/api/react/runs": {"get": {"summary": "List persisted ReAct traces"}},
            "/api/products": {"get": {"summary": "Parameterized SQLite product search"}},
            "/api/vocab": {"get": {"summary": "List SM-2-lite vocabulary notebook"}},
            "/api/vocab/review": {"post": {"summary": "Update SM-2-lite review interval"}},
            "/api/scenarios": {"get": {"summary": "List English tutor scenarios"}},
            "/api/slides/generate": {"post": {"summary": "Generate Markdown + zero-CDN HTML slide deck"}},
            "/api/slides/export-pptx": {"post": {"summary": "Export pure-stdlib OpenXML .pptx presentation"}},
            "/api/sentinel/reports": {"get": {"summary": "List Sentinel incremental diff briefs"}},
            "/api/sentinel/run": {"post": {"summary": "Run Sentinel offline/live cycle"}},
            "/api/collector/demo": {"post": {"summary": "Run flaky TCP reconnect recovery demo"}},
            "/api/collector/status": {"get": {"summary": "List TCP stream collector snapshots"}},
            "/api/gateway/scrub": {"post": {"summary": "Preview local regex PII scrubbing"}},
            "/api/gateway/complete": {"post": {"summary": "Invoke ModelGateway with mandatory PII scrub + audit"}},
            "/api/audit": {"get": {"summary": "List masked gateway/MCP audit log"}},
            "/api/vram/compare": {"get": {"summary": "Compare 1B-32B FP16/LoRA/QLoRA GiB VRAM"}},
            "/api/vram/estimate": {"post": {"summary": "Estimate training & inference VRAM"}},
            "/api/eval/run": {"post": {"summary": "Run offline eval harness through gateway"}},
            "/api/eval/runs": {"get": {"summary": "List persisted eval runs"}},
        },
    }


def render_prometheus_metrics(os_app: NexusOS) -> str:
    """Render Prometheus text exposition format metrics directly from NexusDB."""
    ov = os_app.overview()
    c = ov["table_counts"]
    mcp_calls = os_app.db.count_mcp_audit_calls()
    lines = [
        "# HELP nexus_documents_total Total ingested documents in SQLite.",
        "# TYPE nexus_documents_total gauge",
        f"nexus_documents_total {c.get('documents', 0)}",
        "# HELP nexus_rag_chunks_total Total indexed Hybrid RAG chunks.",
        "# TYPE nexus_rag_chunks_total gauge",
        f"nexus_rag_chunks_total {c.get('document_chunks', 0)}",
        "# HELP nexus_kg_triples_total Total Knowledge Graph triples.",
        "# TYPE nexus_kg_triples_total gauge",
        f"nexus_kg_triples_total {c.get('kg_triples', 0)}",
        "# HELP nexus_workflow_runs_total Total DAG workflow executions.",
        "# TYPE nexus_workflow_runs_total counter",
        f"nexus_workflow_runs_total {c.get('workflow_runs', 0)}",
        "# HELP nexus_dead_letters_total Total dead-lettered DAG steps.",
        "# TYPE nexus_dead_letters_total counter",
        f"nexus_dead_letters_total {c.get('dead_letters', 0)}",
        "# HELP nexus_pii_redactions_total Total PII fields redacted by ModelGateway.",
        "# TYPE nexus_pii_redactions_total counter",
        f"nexus_pii_redactions_total {ov.get('pii_redactions_total', 0)}",
        "# HELP nexus_audit_calls_total Total audited gateway and MCP invocations.",
        "# TYPE nexus_audit_calls_total counter",
        f"nexus_audit_calls_total {c.get('audit_log', 0)}",
        "# HELP nexus_mcp_calls_total Total MCP JSON-RPC tool invocations.",
        "# TYPE nexus_mcp_calls_total counter",
        f"nexus_mcp_calls_total {mcp_calls}",
        "# HELP nexus_react_runs_total Total bounded ReAct agent runs.",
        "# TYPE nexus_react_runs_total counter",
        f"nexus_react_runs_total {c.get('react_runs', 0)}",
        "# HELP nexus_sentinel_reports_total Total Sentinel incremental reports.",
        "# TYPE nexus_sentinel_reports_total counter",
        f"nexus_sentinel_reports_total {c.get('sentinel_reports', 0)}",
        "# HELP nexus_eval_runs_total Total gateway evaluation runs.",
        "# TYPE nexus_eval_runs_total counter",
        f"nexus_eval_runs_total {c.get('eval_runs', 0)}",
        "# HELP nexus_collector_snapshots_total Total TCP collector snapshots.",
        "# TYPE nexus_collector_snapshots_total counter",
        f"nexus_collector_snapshots_total {c.get('collector_snapshots', 0)}",
        "",
    ]
    return "\n".join(lines)


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def _make_handler(os_app: NexusOS):
    class NexusHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep tests & CLI output clean

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, content_type: str, status: int = 200, download_name: str | None = None) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length > 10 * 1024 * 1024:
                raise ValueError("Request body exceeds 10 MiB limit")
            return self.rfile.read(length) if length > 0 else b""

        def _read_json(self) -> dict[str, Any]:
            raw = self._read_body()
            if not raw:
                return {}
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                if path in {"/", "/index.html"}:
                    index_file = STATIC_DIR / "index.html"
                    self._send_text(index_file.read_text(encoding="utf-8"), "text/html")
                    return
                if path == "/health":
                    self._send_json(
                        {
                            "status": "ok",
                            "version": os_app.overview()["version"],
                            "rust_ext": rust_extension_available(),
                            "db_path": os_app.db.db_path,
                        }
                    )
                    return
                if path == "/openapi.json":
                    self._send_json(build_openapi_spec(os_app.overview()["version"]))
                    return
                if path == "/metrics":
                    self._send_text(render_prometheus_metrics(os_app), "text/plain; version=0.0.4")
                    return
                if path == "/api/overview":
                    ov = os_app.overview()
                    ov["rust_ext"] = rust_extension_available()
                    self._send_json(ov)
                    return

                # Tab 1: Workflows & Digital Employee
                if path == "/api/workflows":
                    wfs = []
                    for row in os_app.db.list_workflows():
                        wf = WorkflowDefinition.from_dict(row["definition"])
                        wfs.append(
                            {
                                "id": row["workflow_id"],
                                "name": row["name"],
                                "version": row["version"],
                                "description": row["description"],
                                "layers": build_execution_layers(wf),
                                "definition": row["definition"],
                            }
                        )
                    self._send_json({"workflows": wfs})
                    return
                if path == "/api/runs":
                    self._send_json({"runs": os_app.db.list_runs(limit=30)})
                    return
                m_run = re.fullmatch(r"/api/runs/([A-Za-z0-9_\-]+)", path)
                if m_run:
                    run = os_app.db.get_run(m_run.group(1))
                    if not run:
                        self._send_json({"error": "Run not found"}, 404)
                        return
                    self._send_json(run)
                    return
                if path == "/api/dead-letters":
                    self._send_json({"dead_letters": os_app.db.list_dead_letters(limit=50)})
                    return
                if path == "/api/webhooks/events":
                    self._send_json({"events": os_app.db.list_webhook_events(limit=30)})
                    return

                # Tab 2: Documents, Diff & Knowledge Graph
                if path == "/api/documents":
                    self._send_json({"documents": os_app.db.list_documents(limit=50)})
                    return
                if path == "/api/diffs":
                    self._send_json({"diffs": os_app.db.list_diffs(limit=30)})
                    return
                if path == "/api/kg":
                    doc_id = qs.get("doc_id", [None])[0]
                    triples = os_app.db.list_triples(doc_id=doc_id, limit=300)
                    nodes_map: dict[str, dict[str, Any]] = {}
                    for t in triples:
                        nodes_map.setdefault(t["subject"], {"id": t["subject"], "type": t["subject_type"]})
                        nodes_map.setdefault(t["object"], {"id": t["object"], "type": t["object_type"]})
                    self._send_json({"nodes": list(nodes_map.values()), "triples": triples})
                    return
                if path == "/api/kg/export":
                    fmt = (qs.get("format", ["jsonl"])[0] or "jsonl").lower()
                    triples = os_app.db.list_triples(limit=1000)
                    if fmt == "graphml":
                        self._send_text(render_triples_graphml(triples), "application/xml", download_name="triples.graphml")
                        return
                    if fmt == "cypher":
                        self._send_text(render_triples_cypher(triples), "text/plain", download_name="triples.cypher")
                        return
                    jsonl = "\n".join(json.dumps(t, ensure_ascii=False) for t in triples) + ("\n" if triples else "")
                    self._send_text(jsonl, "application/x-ndjson", download_name="triples.jsonl")
                    return

                # Tab 3: Multi-Agent Studio
                if path == "/api/products":
                    kw = qs.get("q", [None])[0]
                    cat = qs.get("category", [None])[0]
                    self._send_json({"products": os_app.db.search_products(keyword=kw, category=cat, limit=30)})
                    return
                if path == "/api/vocab":
                    self._send_json({"words": os_app.db.list_vocab_words(limit=100)})
                    return
                if path == "/api/scenarios":
                    self._send_json({"scenarios": os_app.agents.list_scenarios()})
                    return
                if path == "/api/rag/bench":
                    gold = os_app.data_dir / "rag_eval_gold.json"
                    self._send_json(run_rag_benchmark(os_app.knowledge, gold, top_k=3, ensure_sample_docs=True))
                    return
                if path == "/api/react/runs":
                    self._send_json({"runs": os_app.db.list_react_runs(limit=20)})
                    return

                # Tab 4: Sentinel & Stream Collector
                if path == "/api/sentinel/reports":
                    self._send_json({"reports": os_app.db.list_sentinel_reports(limit=20)})
                    return
                if path == "/api/collector/status":
                    snaps = os_app.db.list_collector_snapshots(limit=10)
                    self._send_json({"snapshots": snaps, "latest": snaps[0] if snaps else None})
                    return

                # Tab 5: Privacy PII, VRAM & Eval Lab
                if path == "/api/audit":
                    self._send_json({"audit": os_app.db.list_audit_log(limit=80)})
                    return
                if path == "/api/vram/compare":
                    ctx = int(qs.get("context_len", ["2048"])[0])
                    bs = int(qs.get("batch_size", ["2"])[0])
                    rows = [r.to_dict() for r in compare_methods(context_len=ctx, batch_size=bs)]
                    self._send_json({"rows": rows})
                    return
                if path == "/api/eval/runs":
                    self._send_json({"runs": os_app.db.list_eval_runs(limit=20)})
                    return

                # Fallback static assets
                if path.startswith("/static/"):
                    target = (STATIC_DIR / path[len("/static/") :]).resolve()
                    if target.is_file() and STATIC_DIR.resolve() in target.parents:
                        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                        data = target.read_bytes()
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return

                self._send_json({"error": f"Not found: {path}"}, 404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                # Signed webhook endpoint uses raw body for exact HMAC verification!
                if path == "/api/webhooks/feishu":
                    raw = self._read_body()
                    hdrs = {k: v for k, v in self.headers.items()}
                    # Allow UI simulator button to request auto-signing only on explicit /simulate endpoint
                    res = os_app.orchestrator.handle_webhook(raw, hdrs)
                    self._send_json(res, res.get("http_status", 200))
                    return
                if path == "/api/webhooks/simulate":
                    body = self._read_json()
                    event_id = str(body.get("event_id") or f"ui-{uuid.uuid4().hex[:8]}")
                    event_type = str(body.get("event_type") or "aftersales.triage")
                    payload = {
                        "header": {"event_id": event_id, "event_type": event_type},
                        "event": {
                            "query": str(body.get("query") or "耳机签收 4 天左耳无声，联系 13800138000"),
                            "sku": str(body.get("sku") or "HD-ANC-3"),
                            "days_since_delivery": int(body.get("days_since_delivery", 4)),
                            "image_ref": str(body.get("image_ref") or "normal.jpg"),
                            "fail_times": int(body.get("fail_times", 1)),
                        },
                    }
                    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    ts = str(int(time.time()))
                    nonce = uuid.uuid4().hex[:8]
                    sig = compute_webhook_signature(raw, ts, os_app.orchestrator.webhook_secret, nonce)
                    res = os_app.orchestrator.handle_webhook(
                        raw,
                        {
                            "X-Timestamp": ts,
                            "X-Nonce": nonce,
                            "X-Signature": sig,
                            "X-Idempotency-Key": event_id,
                        },
                    )
                    self._send_json(res, res.get("http_status", 200))
                    return

                body = self._read_json()

                # Tab 1: Run DAG Workflow
                if path == "/api/workflows/run":
                    wf_id = str(body.get("workflow_id") or "").strip()
                    if not wf_id:
                        self._send_json({"error": "workflow_id is required"}, 400)
                        return
                    run = os_app.orchestrator.run_workflow(
                        wf_id, inputs=body.get("inputs") or {}, trigger_type="web_ui"
                    )
                    self._send_json(run)
                    return

                # Tab 2: Ingest & RAG query
                if path == "/api/documents/ingest":
                    sample = str(body.get("sample") or "").strip()
                    if sample:
                        allowed = {
                            "sample_doc_v1.txt": os_app.data_dir / "samples" / "sample_doc_v1.txt",
                            "sample_doc_v2.txt": os_app.data_dir / "samples" / "sample_doc_v2.txt",
                            "sample_knowledge.pdf": os_app.data_dir / "samples" / "sample_knowledge.pdf",
                        }
                        if sample not in allowed:
                            self._send_json({"error": f"Unknown sample: {sample}"}, 400)
                            return
                        res = os_app.knowledge.ingest_file(
                            allowed[sample],
                            version_tag=str(body.get("version_tag") or ("v2" if "v2" in sample else "v1")),
                            old_doc_id=body.get("old_doc_id") or None,
                            ocr_backend="mock",
                        )
                    else:
                        text = str(body.get("text") or "").strip()
                        if not text:
                            self._send_json({"error": "Provide 'text' or 'sample'"}, 400)
                            return
                        res = os_app.knowledge.ingest_text(
                            text,
                            source_name=str(body.get("source_name") or "uploaded_note.md"),
                            version_tag=str(body.get("version_tag") or "v1"),
                            old_doc_id=body.get("old_doc_id") or None,
                        )
                    self._send_json(res)
                    return
                if path == "/api/rag/query":
                    q = str(body.get("query") or "").strip()
                    res = os_app.knowledge.query(q, top_k=int(body.get("top_k", 4)), include_kg=True)
                    self._send_json(res)
                    return

                # Tab 3: Multi-Agent Studio
                if path == "/api/agents/ask":
                    agent = str(body.get("agent") or "knowledge_qa")
                    query = str(body.get("query") or "").strip()
                    if not query:
                        self._send_json({"error": "query is required"}, 400)
                        return
                    kwargs = {k: v for k, v in body.items() if k not in {"agent", "query"}}
                    res = os_app.agents.dispatch(agent, query, **kwargs)
                    self._send_json(res)
                    return
                if path == "/api/vocab/review":
                    word = str(body.get("word") or "").strip()
                    quality = int(body.get("quality", 4))
                    updated = os_app.db.review_vocab_word(word, quality=quality)
                    self._send_json({"word": updated})
                    return
                if path == "/api/slides/generate":
                    topic = str(body.get("topic") or "Nexus Agent OS 汇报")
                    notes = str(body.get("notes") or "")
                    deck = os_app.agents.slide_planner(topic, notes)
                    self._send_json(deck)
                    return
                if path == "/api/slides/export-pptx":
                    topic = str(body.get("topic") or "Nexus Agent OS 汇报")
                    notes = str(body.get("notes") or "")
                    deck = os_app.agents.slide_planner(topic, notes)
                    pptx_bytes = build_pptx_bytes(deck)
                    safe_fn = re.sub(r"[^A-Za-z0-9_\-]+", "_", topic).strip("_") or "nexus_deck"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.presentationml.presentation")
                    self.send_header("Content-Disposition", f'attachment; filename="{safe_fn}.pptx"')
                    self.send_header("Content-Length", str(len(pptx_bytes)))
                    self.end_headers()
                    self.wfile.write(pptx_bytes)
                    return
                if path == "/api/react/run":
                    goal = str(body.get("goal") or "").strip()
                    if not goal:
                        self._send_json({"error": "goal is required"}, 400)
                        return
                    res = os_app.react.run(
                        goal,
                        max_steps=int(body.get("max_steps", 5)),
                        token_budget=int(body.get("token_budget", 1200)),
                    )
                    self._send_json(res)
                    return

                # Tab 4: Sentinel & Stream Collector
                if path == "/api/sentinel/run":
                    mode = str(body.get("mode") or "offline")
                    wave = int(body.get("wave", 1))
                    res = os_app.sentinel.run_cycle(mode=mode, wave=wave, send_real=False)
                    self._send_json(res)
                    return
                if path == "/api/collector/demo":
                    snap = run_flaky_stream_demo(
                        os_app.db,
                        drop_after_frames=int(body.get("drop_after_frames", 2)),
                        total_drops=int(body.get("total_drops", 1)),
                        wait_frames=int(body.get("wait_frames", 6)),
                    )
                    self._send_json(snap)
                    return

                # Tab 5: Privacy PII, VRAM & Eval Lab
                if path == "/api/gateway/scrub":
                    text = str(body.get("text") or "")
                    rev = bool(body.get("reversible", False))
                    scrubbed, counts, rmap = scrub_pii(text, reversible=rev)
                    self._send_json({"scrubbed": scrubbed, "counts": counts, "restore_keys": list(rmap.keys())})
                    return
                if path == "/api/gateway/complete":
                    prompt = str(body.get("prompt") or "")
                    provider = body.get("provider") or None
                    resp = os_app.gateway.complete(
                        prompt,
                        system=str(body.get("system") or ""),
                        provider=provider,
                        component="web_console",
                        action="test_complete",
                    )
                    self._send_json(resp.to_dict())
                    return
                if path == "/api/vram/estimate":
                    model = body.get("model", "7B")
                    train = estimate_training_vram(
                        model=model,
                        method=str(body.get("method", "qlora_4bit")),
                        context_len=int(body.get("context_len", 2048)),
                        batch_size=int(body.get("batch_size", 2)),
                        lora_rank=int(body.get("lora_rank", 16)),
                        optimizer=str(body.get("optimizer", "paged_8bit")),
                        grad_checkpointing=bool(body.get("grad_checkpointing", True)),
                    ).to_dict()
                    infer = estimate_inference_vram(
                        model=model,
                        quant=str(body.get("quant", "q4_k_m")),
                        context_len=int(body.get("context_len", 4096)),
                    )
                    self._send_json({"training": train, "inference": infer})
                    return
                if path == "/api/eval/run":
                    eval_file = os_app.data_dir / "eval" / "sample_eval.jsonl"
                    res = run_gateway_eval(
                        os_app.gateway, eval_file, provider=body.get("provider") or None, persist=True
                    )
                    self._send_json(res)
                    return

                self._send_json({"error": f"Not found: {path}"}, 404)
            except (ValueError, KeyError, WorkflowError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)

    return NexusHandler


def create_server(os_app: NexusOS, host: str = "127.0.0.1", port: int = 8780) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _make_handler(os_app))


def serve(os_app: NexusOS, host: str = "127.0.0.1", port: int = 8780) -> None:
    srv = create_server(os_app, host=host, port=port)
    print(f"Nexus Agent OS Web Console listening on http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
