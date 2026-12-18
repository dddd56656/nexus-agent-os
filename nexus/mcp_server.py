"""Zero-dependency MCP (Model Context Protocol) stdio JSON-RPC 2.0 server for Nexus Agent OS.

Supports standard line-delimited NDJSON framing over stdin/stdout:
- `initialize`
- `notifications/initialized`
- `ping`
- `tools/list`
- `tools/call`
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any, TextIO

from . import NexusOS, __version__
from .gateway import estimate_inference_vram, estimate_training_vram, scrub_pii

PROTOCOL_VERSION = "2024-11-05"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "nexus_rag_query",
        "description": "Search the unified bilingual BM25+TF-IDF Hybrid RAG index and return cited chunks plus linked Knowledge Graph triples.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Chinese or English search question"},
                "top_k": {"type": "integer", "default": 4, "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        },
    },
    {
        "name": "nexus_kg_neighbors",
        "description": "Query Knowledge Graph entity-relation triples matching an entity name from SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Entity keyword (e.g. Neo4j, Redis, OmniDocs)"},
                "limit": {"type": "integer", "default": 15, "minimum": 1, "maximum": 100},
            },
            "required": ["entity"],
        },
    },
    {
        "name": "nexus_pii_scrub",
        "description": "Scrub sensitive personal identifiers (email, Chinese ID card, bank card, phone) locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "reversible": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
    {
        "name": "nexus_ingest_text",
        "description": "Clean boilerplate, compute incremental diff, extract bilingual KG triples, and index Markdown/text into Hybrid RAG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "source_name": {"type": "string", "default": "mcp_note.md"},
                "version_tag": {"type": "string", "default": "v1"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "nexus_run_workflow",
        "description": "Execute a registered DAG workflow (e.g. wf_doc_to_rag_brief, wf_daily_sentinel_employee, wf_aftersales_triage).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workflow_id": {"type": "string"},
                "inputs": {"type": "object", "default": {}},
            },
            "required": ["workflow_id"],
        },
    },
    {
        "name": "nexus_sentinel_latest",
        "description": "Fetch the most recent GitHub/HN Sentinel incremental diff reports stored in SQLite.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            },
        },
    },
    {
        "name": "nexus_vram_estimate",
        "description": "Estimate GPU VRAM (GiB, aligned to nvidia-smi) for 1B-32B LLM training and local inference.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "default": "7B"},
                "method": {"type": "string", "enum": ["full_fp16", "lora_fp16", "qlora_4bit"], "default": "qlora_4bit"},
                "context_len": {"type": "integer", "default": 2048},
                "batch_size": {"type": "integer", "default": 2},
                "quant": {"type": "string", "default": "q4_k_m"},
            },
        },
    },
]

_TOOL_NAMES = {t["name"] for t in MCP_TOOLS}


def _rpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class NexusMCPServer:
    """In-process and stdio JSON-RPC 2.0 MCP server wired straight to NexusOS."""

    def __init__(self, app: NexusOS) -> None:
        self.app = app
        self.initialized = False

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "nexus_rag_query":
            q = str(args.get("query", "")).strip()
            if not q:
                raise ValueError("Missing required parameter 'query'")
            top_k = max(1, min(20, int(args.get("top_k", 4))))
            return self.app.knowledge.query(q, top_k=top_k, include_kg=True)
        if name == "nexus_kg_neighbors":
            ent = str(args.get("entity", "")).strip()
            if not ent:
                raise ValueError("Missing required parameter 'entity'")
            limit = max(1, min(100, int(args.get("limit", 15))))
            triples = self.app.db.list_triples(search_terms=[ent], limit=limit)
            return {"entity": ent, "count": len(triples), "triples": triples}
        if name == "nexus_pii_scrub":
            if "text" not in args:
                raise ValueError("Missing required parameter 'text'")
            cleaned, counts, rmap = scrub_pii(str(args["text"]), reversible=bool(args.get("reversible", False)))
            return {"scrubbed": cleaned, "counts": counts, "restore_keys": list(rmap.keys())}
        if name == "nexus_ingest_text":
            text = str(args.get("text", "")).strip()
            if not text:
                raise ValueError("Missing required parameter 'text'")
            return self.app.knowledge.ingest_text(
                text,
                source_name=str(args.get("source_name") or "mcp_note.md"),
                version_tag=str(args.get("version_tag") or "v1"),
            )
        if name == "nexus_run_workflow":
            wf_id = str(args.get("workflow_id", "")).strip()
            if not wf_id:
                raise ValueError("Missing required parameter 'workflow_id'")
            inputs = args.get("inputs") or {}
            if not isinstance(inputs, dict):
                raise ValueError("'inputs' must be an object")
            return self.app.orchestrator.run_workflow(wf_id, inputs=inputs, trigger_type="mcp")
        if name == "nexus_sentinel_latest":
            limit = max(1, min(20, int(args.get("limit", 5))))
            reports = self.app.db.list_sentinel_reports(limit=limit)
            return {"count": len(reports), "reports": reports}
        if name == "nexus_vram_estimate":
            model = args.get("model", "7B")
            method = str(args.get("method", "qlora_4bit"))
            ctx = int(args.get("context_len", 2048))
            bs = int(args.get("batch_size", 2))
            quant = str(args.get("quant", "q4_k_m"))
            return {
                "training": estimate_training_vram(model=model, method=method, context_len=ctx, batch_size=bs).to_dict(),
                "inference": estimate_inference_vram(model=model, quant=quant, context_len=max(ctx, 1024)),
            }
        raise KeyError(f"Unknown tool: {name}")

    def handle_message(self, raw_line: str) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 NDJSON line. Returns None for notifications."""
        stripped = raw_line.lstrip("\ufeff").strip()
        if not stripped:
            return None
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return _rpc_error(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc.msg}")

        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            return _rpc_error(msg.get("id") if isinstance(msg, dict) else None, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        req_id = msg.get("id")
        is_notification = "id" not in msg
        method = str(msg["method"])
        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, "params must be an object")

        if method == "notifications/initialized":
            self.initialized = True
            return None
        if method == "initialize":
            return _rpc_result(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "nexus-agent-os-mcp", "version": __version__},
                },
            )
        if method == "ping":
            return _rpc_result(req_id, {})
        if method == "tools/list":
            return _rpc_result(req_id, {"tools": MCP_TOOLS})
        if method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments") or {}
            if not isinstance(tname, str) or tname not in _TOOL_NAMES:
                return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, f"Unknown tool: {tname!r}")
            if not isinstance(targs, dict):
                return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, "Tool 'arguments' must be an object")
            t0 = time.perf_counter()
            try:
                data = self._execute_tool(tname, targs)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                safe_preview, redactions, _ = scrub_pii(json.dumps(targs, ensure_ascii=False)[:240])
                self.app.db.log_audit(
                    component="mcp_server",
                    action=f"tool:{tname}",
                    provider="mcp_stdio",
                    model="jsonrpc-2.0",
                    pii_redactions=redactions,
                    prompt_preview=safe_preview,
                    latency_ms=lat_ms,
                    status="ok",
                )
                return _rpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                        "structuredContent": data,
                        "isError": False,
                    },
                )
            except (ValueError, KeyError) as exc:
                return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, str(exc))
            except Exception as exc:
                lat_ms = (time.perf_counter() - t0) * 1000.0
                self.app.db.log_audit(
                    component="mcp_server", action=f"tool:{tname}", provider="mcp_stdio",
                    model="jsonrpc-2.0", latency_ms=lat_ms, status="error", meta={"error": str(exc)[:200]},
                )
                return _rpc_result(
                    req_id,
                    {"content": [{"type": "text", "text": f"Tool error: {exc}"}], "isError": True},
                )

        if is_notification:
            return None
        return _rpc_error(req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}")

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for line in in_stream:
            resp = self.handle_message(line)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Nexus Agent OS MCP stdio server")
    parser.add_argument("--db", default="nexus_state.db")
    args = parser.parse_args()
    with NexusOS(args.db) as app:
        NexusMCPServer(app).serve_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
