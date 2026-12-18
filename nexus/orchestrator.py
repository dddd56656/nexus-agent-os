"""Dynamic DAG Workflow Engine, 24h Digital Employee & Resilient TCP Stream Collector.

Every built-in DAG node type calls real Nexus subsystems:
- `doc_ingest`, `doc_diff`, `kg_extract`, `rag_query` -> `KnowledgeEngine`
- `gateway_llm` -> `ModelGateway` (mandatory PII scrub + `audit_log`)
- `agent_ask`, `slide_export` -> `AgentStudio`
- `sentinel_fetch` -> `SentinelService`
- `email_deliver` -> RFC-5322 `.eml` dry-run or TLS SMTP
- `webhook_notify` -> HMAC-SHA256 signed Feishu card preview (optional HTTP POST)
- `condition`, `transform`, `http_mock`, `fail_once`
"""

from __future__ import annotations

import collections
import concurrent.futures
import copy
import enum
import hashlib
import heapq
import hmac
import json
import random
import re
import socket
import struct
import threading
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .agents import AgentStudio, SentinelService, deliver_email
from .db import NexusDB, utc_now_iso
from .gateway import ModelGateway
from .knowledge import KnowledgeEngine

try:  # Optional PyO3 Rust accelerator from extensions/rust_ext/
    import agent_flow_rs as _rust_ext  # type: ignore[import-not-found]
except ImportError:
    _rust_ext = None

_TEMPLATE_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_.\-]+)\s*\}\}")
_EXACT_TEMPLATE_RE = re.compile(r"^\{\{\s*([a-zA-Z0-9_.\-]+)\s*\}\}$")
_COND_EXPR_RE = re.compile(
    r"^\s*(?P<not>not\s+)?(?P<left>[a-zA-Z0-9_.\-]+)"
    r"(?:\s+(?P<op>==|!=|>=|<=|>|<|in|contains)\s+(?P<right>.+?))?\s*$"
)


def rust_extension_available() -> bool:
    return _rust_ext is not None


class WorkflowError(Exception):
    """Base error for workflow validation or execution failures."""


class CycleError(WorkflowError):
    """Raised when a workflow DAG contains a cycle or self-loop."""


class NodeExecutionError(Exception):
    """Raised when a DAG node fails execution."""


class NodeTimeoutError(NodeExecutionError):
    """Raised when a DAG node exceeds timeout_sec."""


@dataclass
class WorkflowNode:
    id: str
    type: str
    name: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    condition: str | None = None
    retries: int = 0
    backoff_sec: float = 0.05
    timeout_sec: float | None = 15.0
    on_failure: str = "fail"  # "fail" | "dead_letter" | "skip"

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.id
        if self.on_failure not in {"fail", "dead_letter", "skip"}:
            raise WorkflowError(f"Invalid on_failure='{self.on_failure}' on node '{self.id}'")
        if self.retries < 0:
            raise WorkflowError(f"retries must be >= 0 on node '{self.id}'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowDefinition:
    id: str
    name: str
    nodes: list[WorkflowNode]
    version: str = "1.0.0"
    description: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)
    schedule: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowDefinition":
        wf_id = str(data.get("id", "")).strip()
        if not wf_id:
            raise WorkflowError("Workflow 'id' is required")
        raw_nodes = data.get("nodes")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise WorkflowError("Workflow 'nodes' must be a non-empty list")
        nodes: list[WorkflowNode] = []
        for idx, raw in enumerate(raw_nodes):
            nid = str(raw.get("id", "")).strip()
            ntype = str(raw.get("type", "")).strip()
            if not nid or not ntype:
                raise WorkflowError(f"Node {idx} missing id or type")
            nodes.append(
                WorkflowNode(
                    id=nid,
                    type=ntype,
                    name=str(raw.get("name", nid)),
                    config=dict(raw.get("config") or {}),
                    depends_on=[str(d) for d in (raw.get("depends_on") or [])],
                    condition=raw.get("condition"),
                    retries=int(raw.get("retries", 0)),
                    backoff_sec=float(raw.get("backoff_sec", 0.05)),
                    timeout_sec=float(raw["timeout_sec"]) if raw.get("timeout_sec") is not None else 15.0,
                    on_failure=str(raw.get("on_failure", "fail")),
                )
            )
        return cls(
            id=wf_id,
            name=str(data.get("name", wf_id)),
            version=str(data.get("version", "1.0.0")),
            description=str(data.get("description", "")),
            inputs=dict(data.get("inputs") or {}),
            schedule=dict(data.get("schedule") or {}),
            nodes=nodes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "inputs": copy.deepcopy(self.inputs),
            "schedule": copy.deepcopy(self.schedule),
            "nodes": [n.to_dict() for n in self.nodes],
        }


def load_workflow_json(path: str | Path) -> WorkflowDefinition:
    return WorkflowDefinition.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_and_sort_dag(workflow: WorkflowDefinition) -> list[str]:
    nodes_by_id: dict[str, WorkflowNode] = {}
    for n in workflow.nodes:
        if n.id in nodes_by_id:
            raise WorkflowError(f"Duplicate node id: '{n.id}'")
        nodes_by_id[n.id] = n

    if _rust_ext is not None:
        rust_in = [(n.id, list(n.depends_on)) for n in workflow.nodes]
        try:
            return list(_rust_ext.validate_dag(rust_in))
        except ValueError as exc:
            msg = str(exc)
            raise CycleError(msg) if "cycle" in msg.lower() else WorkflowError(msg)

    in_deg = {nid: 0 for nid in nodes_by_id}
    adj: dict[str, list[str]] = {nid: [] for nid in nodes_by_id}
    for n in workflow.nodes:
        seen: set[str] = set()
        for dep in n.depends_on:
            if dep == n.id:
                raise CycleError(f"Self-loop detected on node '{n.id}'")
            if dep not in nodes_by_id:
                raise WorkflowError(f"Node '{n.id}' depends on unknown node '{dep}'")
            if dep in seen:
                continue
            seen.add(dep)
            adj[dep].append(n.id)
            in_deg[n.id] += 1

    heap = sorted(nid for nid, d in in_deg.items() if d == 0)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in adj[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) != len(nodes_by_id):
        cycled = sorted(nid for nid, d in in_deg.items() if d > 0)
        raise CycleError(f"Cycle detected in workflow '{workflow.id}': {', '.join(cycled)}")
    return order


def build_execution_layers(workflow: WorkflowDefinition) -> list[list[str]]:
    order = validate_and_sort_dag(workflow)
    nodes_by_id = {n.id: n for n in workflow.nodes}
    depth: dict[str, int] = {}
    for nid in order:
        deps = nodes_by_id[nid].depends_on
        depth[nid] = 0 if not deps else max(depth[d] for d in deps) + 1
    max_d = max(depth.values()) if depth else -1
    layers: list[list[str]] = [[] for _ in range(max_d + 1)]
    for nid in order:
        layers[depth[nid]].append(nid)
    return layers


def _lookup_path(ctx: dict[str, Any], path: str) -> tuple[bool, Any]:
    if path in ctx:
        return True, ctx[path]
    cur: Any = ctx
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and 0 <= int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def render_template(value: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(value, str):
        exact = _EXACT_TEMPLATE_RE.match(value.strip())
        if exact and value.strip() == value:
            found, res = _lookup_path(ctx, exact.group(1))
            return copy.deepcopy(res) if found else value

        def _repl(m: re.Match[str]) -> str:
            found, res = _lookup_path(ctx, m.group(1))
            if not found:
                return m.group(0)
            return json.dumps(res, ensure_ascii=False) if isinstance(res, (dict, list)) else str(res)

        return _TEMPLATE_RE.sub(_repl, value)
    if isinstance(value, list):
        return [render_template(i, ctx) for i in value]
    if isinstance(value, dict):
        return {k: render_template(v, ctx) for k, v in value.items()}
    return value


def _compare(left: Any, op: str, right: Any) -> bool:
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == ">":
        return float(left) > float(right)
    if op == ">=":
        return float(left) >= float(right)
    if op == "<":
        return float(left) < float(right)
    if op == "<=":
        return float(left) <= float(right)
    if op == "in":
        return left in right if right is not None else False
    if op == "contains":
        return right in left if left is not None else False
    raise WorkflowError(f"Unsupported operator: {op}")


def _parse_lit(raw: str, ctx: dict[str, Any]) -> Any:
    tok = raw.strip()
    if (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
        return tok[1:-1]
    low = tok.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in {"none", "null"}:
        return None
    try:
        return float(tok) if "." in tok else int(tok)
    except ValueError:
        pass
    found, val = _lookup_path(ctx, tok)
    return val if found else tok


def evaluate_condition(expr: str, ctx: dict[str, Any]) -> bool:
    if not expr or not expr.strip():
        return True
    for or_part in re.split(r"\s+or\s+", expr.strip()):
        all_ok = True
        for clause in re.split(r"\s+and\s+", or_part.strip()):
            m = _COND_EXPR_RE.match(clause)
            if not m:
                raise WorkflowError(f"Invalid condition: {clause}")
            neg = bool(m.group("not"))
            found, lv = _lookup_path(ctx, m.group("left"))
            if not found:
                lv = None
            op = m.group("op")
            try:
                res = bool(lv) if op is None else _compare(lv, op, _parse_lit(m.group("right"), ctx))
            except (TypeError, ValueError):
                res = False
            if neg:
                res = not res
            if not res:
                all_ok = False
                break
        if all_ok:
            return True
    return False


# ======================================================================
# Webhook Signatures (HMAC-SHA256 & Feishu Event v2 SHA-256) + Cron
# ======================================================================


def compute_webhook_signature(
    body: bytes,
    timestamp: str,
    secret: str,
    nonce: str = "",
    *,
    mode: str = "hmac_sha256",
) -> str:
    if mode == "feishu_v2_sha256":
        return hashlib.sha256(f"{timestamp}{nonce}{secret}".encode("utf-8") + body).hexdigest()
    material = f"{timestamp}.{nonce}.".encode("utf-8") + body
    return hmac.new(secret.encode("utf-8"), material, hashlib.sha256).hexdigest()


def verify_webhook_signature(
    body: bytes,
    timestamp: str,
    secret: str,
    signature: str,
    nonce: str = "",
    *,
    mode: str = "hmac_sha256",
    max_skew_sec: int = 300,
    now_ts: float | None = None,
) -> tuple[bool, str]:
    if not secret:
        return False, "missing_secret"
    if not signature:
        return False, "missing_signature"
    if not timestamp:
        return False, "missing_timestamp"
    try:
        req_ts = float(timestamp)
    except ValueError:
        return False, "invalid_timestamp"
    now = time.time() if now_ts is None else now_ts
    if max_skew_sec > 0 and abs(now - req_ts) > max_skew_sec:
        return False, "timestamp_out_of_window"
    norm_sig = signature.strip()
    if norm_sig.lower().startswith("sha256="):
        norm_sig = norm_sig[7:]
    expected = compute_webhook_signature(body, timestamp, secret, nonce, mode=mode)
    if not hmac.compare_digest(expected, norm_sig.lower()):
        return False, "signature_mismatch"
    return True, "ok"


def _parse_cron_field(token: str, lo: int, hi: int, is_weekday: bool = False) -> frozenset[int]:
    vals: set[int] = set()
    for part in token.strip().split(","):
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError(f"Cron step must be > 0: {part}")
        else:
            base = part
        if base == "*":
            s, e = lo, hi
        elif "-" in base:
            a, b = base.split("-", 1)
            s, e = int(a), int(b)
        else:
            s = e = int(base)
        for num in range(s, e + 1, step):
            if is_weekday and num == 7:
                num = 0
            if not (lo <= num <= hi):
                raise ValueError(f"Cron value {num} out of [{lo}, {hi}]")
            vals.add(num)
    return frozenset(vals)


@dataclass(frozen=True)
class CronSchedule:
    expr: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]

    @classmethod
    def parse(cls, expr: str) -> "CronSchedule":
        parts = expr.strip().split()
        if len(parts) != 5:
            raise ValueError(f"Expected 5-field cron expr, got: {expr!r}")
        return cls(
            expr=expr.strip(),
            minutes=_parse_cron_field(parts[0], 0, 59),
            hours=_parse_cron_field(parts[1], 0, 23),
            days=_parse_cron_field(parts[2], 1, 31),
            months=_parse_cron_field(parts[3], 1, 12),
            weekdays=_parse_cron_field(parts[4], 0, 6, is_weekday=True),
        )

    def matches(self, dt: datetime) -> bool:
        cron_wd = (dt.weekday() + 1) % 7
        return (
            dt.minute in self.minutes
            and dt.hour in self.hours
            and dt.day in self.days
            and dt.month in self.months
            and cron_wd in self.weekdays
        )


# ======================================================================
# Orchestrator with REAL Cross-Module Node Handlers
# ======================================================================


NodeHandler = Callable[[WorkflowNode, dict[str, Any], dict[str, Any]], dict[str, Any]]


class WorkflowOrchestrator:
    """Executes DAG workflows wired directly to Knowledge, Agents, Gateway, and Sentinel."""

    def __init__(
        self,
        db: NexusDB,
        knowledge: KnowledgeEngine,
        gateway: ModelGateway,
        agents: AgentStudio,
        sentinel: SentinelService,
        *,
        data_dir: str | Path,
        output_dir: str | Path | None = None,
        webhook_secret: str = "nexus-dev-secret-change-me",
        signature_mode: str = "hmac_sha256",
        max_skew_sec: int = 300,
    ) -> None:
        self.db = db
        self.knowledge = knowledge
        self.gateway = gateway
        self.agents = agents
        self.sentinel = sentinel
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir) if output_dir else self.data_dir.parent / ".nexus_out"
        self.webhook_secret = webhook_secret
        self.signature_mode = signature_mode
        self.max_skew_sec = max_skew_sec
        self.handlers: dict[str, NodeHandler] = {}
        self.event_routes: dict[str, str] = {
            "aftersales.triage": "wf_aftersales_triage",
            "im.message.receive_v1": "wf_aftersales_triage",
            "sentinel.daily": "wf_daily_sentinel_employee",
            "doc.updated": "wf_doc_to_rag_brief",
        }
        self._register_builtin_nodes()

    def register_node(self, node_type: str, fn: NodeHandler) -> None:
        self.handlers[node_type] = fn

    def load_workflows_dir(self, wf_dir: str | Path) -> list[str]:
        root = Path(wf_dir)
        loaded: list[str] = []
        if not root.is_dir():
            return loaded
        for p in sorted(root.glob("*.json")):
            wf = load_workflow_json(p)
            validate_and_sort_dag(wf)
            self.db.save_workflow(wf.to_dict())
            loaded.append(wf.id)
        return loaded

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() or p.exists():
            return p
        cand = self.data_dir.parent / raw_path
        if cand.exists():
            return cand
        return self.data_dir / raw_path

    def _register_builtin_nodes(self) -> None:
        def _doc_ingest(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            if cfg.get("path"):
                res = self.knowledge.ingest_file(
                    self._resolve_path(str(cfg["path"])),
                    version_tag=str(cfg.get("version_tag", "v1")),
                    old_doc_id=cfg.get("old_doc_id") or None,
                    ocr_backend=str(cfg.get("ocr_backend", "mock")),
                    extract_kg=bool(cfg.get("extract_kg", True)),
                    index_rag=bool(cfg.get("index_rag", True)),
                )
            else:
                res = self.knowledge.ingest_text(
                    str(cfg.get("text", "")),
                    source_name=str(cfg.get("source_name", "workflow_note.md")),
                    version_tag=str(cfg.get("version_tag", "v1")),
                    old_doc_id=cfg.get("old_doc_id") or None,
                    extract_kg=bool(cfg.get("extract_kg", True)),
                    index_rag=bool(cfg.get("index_rag", True)),
                )
            return {
                "doc_id": res["doc_id"],
                "source_name": res["source_name"],
                "page_count": res["page_count"],
                "low_text_pages": res["low_text_pages"],
                "chunks_indexed": res["chunks_indexed"],
                "triples_extracted": res["triples_extracted"],
                "clean_stats": res["clean_stats"],
                "diff_id": res["diff"]["diff_id"] if res.get("diff") else None,
            }

        def _doc_diff(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            diff = self.knowledge.diff_docs(str(cfg["old_doc_id"]), str(cfg["new_doc_id"]))
            return diff

        def _kg_extract(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            doc_id = str(cfg.get("doc_id", ""))
            triples = self.knowledge.extract_kg_for_doc(doc_id, use_llm=bool(cfg.get("use_llm", False))) if doc_id else []
            exports: dict[str, str] = {}
            if cfg.get("export_dir"):
                out_dir = Path(str(cfg["export_dir"]))
                if not out_dir.is_absolute():
                    out_dir = self.output_dir / out_dir
                exports = self.knowledge.export_kg(out_dir, doc_id=doc_id or None)
            elif cfg.get("export", False):
                exports = self.knowledge.export_kg(self.output_dir / "kg", doc_id=None)
            return {"triples_count": len(triples), "total_db_triples": len(self.db.list_triples(limit=1000)), "exports": exports}

        def _rag_query(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            q = str(cfg.get("query", ""))
            res = self.knowledge.query(q, top_k=int(cfg.get("top_k", 3)), include_kg=bool(cfg.get("include_kg", True)))
            summary_lines = [f"- {c['snippet']} {c['citation']}" for c in res["citations"][:3]]
            return {
                "query": q,
                "hit_count": len(res["citations"]),
                "kg_count": len(res["kg_triples"]),
                "citations": res["citations"],
                "kg_triples": res["kg_triples"][:8],
                "context_text": "\n".join(summary_lines),
            }

        def _gateway_llm(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            gw = self.gateway.complete(
                str(cfg.get("prompt", "")),
                system=str(cfg.get("system", "")),
                provider=cfg.get("provider") or None,
                component=f"workflow:{ctx['workflow_id']}",
                action=f"node:{node.id}",
            )
            return gw.to_dict()

        def _agent_ask(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            agent = str(cfg.get("agent", "knowledge_qa"))
            query = str(cfg.get("query", ""))
            kwargs = {k: v for k, v in cfg.items() if k not in {"agent", "query"}}
            return self.agents.dispatch(agent, query, **kwargs)

        def _slide_export(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            topic = str(cfg.get("topic", "Nexus Agent OS 自动简报"))
            notes = str(cfg.get("notes", ""))
            deck = self.agents.slide_planner(topic, notes, audience=str(cfg.get("audience", "研发与业务团队")))
            out_dir = self.output_dir / "slides"
            out_dir.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^A-Za-z0-9]+", "_", str(cfg.get("filename", ctx["run_id"]))).strip("_") or "deck"
            md_path = out_dir / f"{slug}.md"
            html_path = out_dir / f"{slug}.html"
            md_path.write_text(deck["markdown"], encoding="utf-8")
            html_path.write_text(deck["html"], encoding="utf-8")
            return {
                "topic": topic,
                "slide_count": deck["slide_count"],
                "markdown_path": str(md_path),
                "html_path": str(html_path),
            }

        def _sentinel_fetch(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            out_eml = None
            if cfg.get("eml_filename"):
                out_eml = self.output_dir / "sentinel" / str(cfg["eml_filename"])
            return self.sentinel.run_cycle(
                mode=str(cfg.get("mode", "offline")),
                wave=int(cfg.get("wave", 1)),
                send_real=bool(cfg.get("send_real", False)),
                eml_path=out_eml,
            )

        def _email_deliver(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            fname = str(cfg.get("eml_filename", f"{ctx['run_id']}.eml"))
            target = self.output_dir / "emails" / fname
            return deliver_email(
                str(cfg.get("subject", f"[Nexus] {ctx['workflow_id']}")),
                str(cfg.get("body", "")),
                eml_path=target,
                dry_run=not bool(cfg.get("send_real", False)),
                send_real=bool(cfg.get("send_real", False)),
            )

        def _webhook_notify(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            title = str(cfg.get("title", "Nexus 数字员工通知"))
            body_text = str(cfg.get("body", ""))
            payload = {
                "msg_type": "interactive",
                "card": {
                    "header": {"title": {"tag": "plain_text", "content": title}, "template": "blue"},
                    "elements": [{"tag": "markdown", "content": body_text}],
                },
            }
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            ts = str(int(time.time()))
            nonce = uuid.uuid4().hex[:10]
            sig = compute_webhook_signature(raw, ts, self.webhook_secret, nonce, mode=self.signature_mode)
            delivered_http = False
            if cfg.get("url") and not cfg.get("dry_run", True):
                req = urllib.request.Request(
                    str(cfg["url"]),
                    data=raw,
                    headers={"Content-Type": "application/json", "X-Timestamp": ts, "X-Nonce": nonce, "X-Signature": sig},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    delivered_http = 200 <= resp.status < 300
            return {
                "delivered": True,
                "dry_run": not delivered_http,
                "signature": sig[:24] + "...",
                "timestamp": ts,
                "receipt_id": f"wh-{uuid.uuid4().hex[:8]}",
                "preview_card": payload,
            }

        def _condition(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            matched = evaluate_condition(str(cfg.get("expression", "")), ctx)
            return {"matched": matched, "branch": "true" if matched else "false"}

        def _transform(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            return copy.deepcopy(cfg.get("fields", cfg))

        def _fail_once(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            tracker: dict[str, int] = ctx.setdefault("_attempt_tracker", {})
            attempt = tracker.get(node.id, 0) + 1
            tracker[node.id] = attempt
            fail_times = int(cfg.get("fail_times", 1))
            if attempt <= fail_times:
                raise NodeExecutionError(f"Transient failure {attempt}/{fail_times} on node '{node.id}'")
            return {"recovered": True, "attempt": attempt, "message": str(cfg.get("message", "recovered after retry"))}

        def _http_mock(node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
            tracker: dict[str, int] = ctx.setdefault("_attempt_tracker", {})
            attempt = tracker.get(node.id, 0) + 1
            tracker[node.id] = attempt
            fail_times = int(cfg.get("fail_times", 0))
            if attempt <= fail_times:
                raise NodeExecutionError(f"Mock HTTP 503 on attempt {attempt}/{fail_times}")
            return {"status_code": 200, "attempt": attempt, "data": copy.deepcopy(cfg.get("response", {}))}

        for name, fn in (
            ("doc_ingest", _doc_ingest),
            ("doc_diff", _doc_diff),
            ("kg_extract", _kg_extract),
            ("rag_query", _rag_query),
            ("gateway_llm", _gateway_llm),
            ("agent_ask", _agent_ask),
            ("slide_export", _slide_export),
            ("sentinel_fetch", _sentinel_fetch),
            ("email_deliver", _email_deliver),
            ("webhook_notify", _webhook_notify),
            ("condition", _condition),
            ("transform", _transform),
            ("fail_once", _fail_once),
            ("http_mock", _http_mock),
        ):
            self.register_node(name, fn)

    def _invoke_timeout(self, fn: NodeHandler, node: WorkflowNode, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        if not node.timeout_sec or node.timeout_sec <= 0:
            return fn(node, cfg, ctx)
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(fn, node, cfg, ctx)
        try:
            return fut.result(timeout=node.timeout_sec)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise NodeTimeoutError(f"Node '{node.id}' timed out after {node.timeout_sec}s") from exc
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    def run_workflow(
        self,
        workflow: WorkflowDefinition | str,
        *,
        inputs: dict[str, Any] | None = None,
        trigger_type: str = "manual",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(workflow, str):
            row = self.db.get_workflow(workflow)
            if not row:
                raise WorkflowError(f"Workflow not found: {workflow}")
            wf = WorkflowDefinition.from_dict(row["definition"])
        else:
            wf = workflow
            self.db.save_workflow(wf.to_dict())

        order = validate_and_sort_dag(wf)
        layers = build_execution_layers(wf)
        nodes_by_id = {n.id: n for n in wf.nodes}
        merged_inputs = copy.deepcopy(wf.inputs)
        if inputs:
            merged_inputs.update(copy.deepcopy(inputs))

        run_id = f"run-{uuid.uuid4().hex[:10]}"
        started_iso = utc_now_iso()
        t0 = time.perf_counter()
        self.db.create_run(run_id, wf.id, trigger_type, merged_inputs, started_iso, idempotency_key)

        ctx: dict[str, Any] = {
            "run_id": run_id,
            "workflow_id": wf.id,
            "input": merged_inputs,
            "steps": {},
            "prev": {},
            "_attempt_tracker": {},
        }
        step_statuses: dict[str, str] = {}
        traces: list[dict[str, Any]] = []
        dead_letters: list[dict[str, Any]] = []
        had_failure = False
        fatal_error: str | None = None

        for nid in order:
            node = nodes_by_id[nid]
            st_iso = utc_now_iso()
            st_t0 = time.perf_counter()
            if fatal_error is not None:
                rec = self._save_skip(run_id, node, "upstream_failed", st_iso)
                step_statuses[nid] = "skipped"
                traces.append(rec)
                continue
            if node.condition and not evaluate_condition(node.condition, ctx):
                rec = self._save_skip(run_id, node, f"condition_false:{node.condition}", st_iso)
                step_statuses[nid] = "skipped"
                traces.append(rec)
                continue

            rendered_cfg = render_template(node.config, ctx)
            handler = self.handlers.get(node.type)
            if handler is None:
                raise WorkflowError(f"Unknown node type: '{node.type}'")

            last_err: str | None = None
            attempts = 0
            out: dict[str, Any] = {}
            succeeded = False
            for attempt in range(1, node.retries + 2):
                attempts = attempt
                try:
                    out = self._invoke_timeout(handler, node, rendered_cfg, ctx)
                    succeeded = True
                    last_err = None
                    break
                except Exception as exc:
                    last_err = str(exc)
                    if attempt <= node.retries and node.backoff_sec > 0:
                        time.sleep(node.backoff_sec * (2 ** (attempt - 1)))

            dur_ms = round((time.perf_counter() - st_t0) * 1000.0, 2)
            fin_iso = utc_now_iso()
            if succeeded:
                ctx["steps"][nid] = out
                ctx["prev"] = out
                status = "succeeded"
            elif node.on_failure == "dead_letter":
                had_failure = True
                status = "dead_lettered"
                dl = self.db.add_dead_letter(
                    run_id=run_id, workflow_id=wf.id, node_id=nid, node_type=node.type,
                    payload=rendered_cfg, error=last_err or "unknown", attempts=attempts,
                )
                dead_letters.append(dl)
            elif node.on_failure == "skip":
                had_failure = True
                status = "skipped"
                out = {"error_skipped": last_err}
            else:
                had_failure = True
                fatal_error = f"Node '{nid}' failed: {last_err}"
                status = "failed"

            step_statuses[nid] = status
            self.db.record_step(
                run_id, node_id=nid, node_type=node.type, status=status, attempts=attempts,
                inputs=rendered_cfg, output=out, error=last_err,
                started_at=st_iso, finished_at=fin_iso, duration_ms=dur_ms,
            )
            traces.append(
                {
                    "node_id": nid, "node_type": node.type, "status": status, "attempts": attempts,
                    "output": out, "error": last_err, "duration_ms": dur_ms,
                }
            )

        final_status = "failed" if fatal_error else ("partial_failed" if had_failure else "succeeded")
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fin_iso = utc_now_iso()
        self.db.finish_run(
            run_id, status=final_status, outputs=ctx["steps"], topo_order=order, layers=layers,
            error=fatal_error, finished_at=fin_iso, duration_ms=total_ms,
        )
        return {
            "run_id": run_id,
            "workflow_id": wf.id,
            "trigger_type": trigger_type,
            "status": final_status,
            "topo_order": order,
            "layers": layers,
            "steps": traces,
            "outputs": ctx["steps"],
            "dead_letters": dead_letters,
            "error": fatal_error,
            "duration_ms": total_ms,
        }

    def _save_skip(self, run_id: str, node: WorkflowNode, reason: str, st_iso: str) -> dict[str, Any]:
        out = {"reason": reason}
        self.db.record_step(
            run_id, node_id=node.id, node_type=node.type, status="skipped", attempts=0,
            inputs={}, output=out, error=None, started_at=st_iso, finished_at=utc_now_iso(), duration_ms=0.0,
        )
        return {"node_id": node.id, "node_type": node.type, "status": "skipped", "attempts": 0, "output": out, "error": None, "duration_ms": 0.0}

    def handle_webhook(
        self,
        raw_body: bytes,
        headers: dict[str, str],
        *,
        mode: str | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        lowered = {k.lower(): str(v).strip() for k, v in headers.items()}
        ts = lowered.get("x-timestamp") or lowered.get("x-lark-request-timestamp", "")
        nonce = lowered.get("x-nonce") or lowered.get("x-lark-request-nonce", "")
        sig = lowered.get("x-signature") or lowered.get("x-lark-signature", "")
        ok, reason = verify_webhook_signature(
            raw_body, ts, self.webhook_secret, sig, nonce,
            mode=mode or self.signature_mode, max_skew_sec=self.max_skew_sec, now_ts=now_ts,
        )
        if not ok:
            return {"http_status": 401, "accepted": False, "duplicate": False, "reason": reason}

        payload = json.loads(raw_body.decode("utf-8"))
        header = payload.get("header") or {}
        event_id = str(header.get("event_id") or payload.get("event_id") or uuid.uuid4().hex[:12])
        event_type = str(header.get("event_type") or payload.get("event_type") or "aftersales.triage")
        dedup_key = lowered.get("x-idempotency-key") or event_id
        wf_id = self.event_routes.get(event_type, "wf_aftersales_triage")

        inserted = self.db.record_webhook_event(
            dedup_key=dedup_key, event_id=event_id, event_type=event_type, workflow_id=wf_id,
            signature_valid=True, run_id=None, payload=payload, status="accepted",
        )
        if not inserted:
            existing = self.db.get_webhook_event(dedup_key) or {}
            return {
                "http_status": 200, "accepted": True, "duplicate": True,
                "reason": "idempotent_duplicate", "dedup_key": dedup_key,
                "run_id": existing.get("run_id"), "workflow_id": existing.get("workflow_id"),
            }

        event_body = payload.get("event") if isinstance(payload.get("event"), dict) else payload
        run = self.run_workflow(
            wf_id,
            inputs={**event_body, "event_id": event_id, "event_type": event_type},
            trigger_type="webhook",
            idempotency_key=dedup_key,
        )
        self.db.update_webhook_run(dedup_key, run["run_id"], run["status"])
        return {
            "http_status": 200, "accepted": True, "duplicate": False, "reason": "dispatched",
            "dedup_key": dedup_key, "run_id": run["run_id"], "workflow_id": wf_id, "run": run,
        }


# ======================================================================
# Resilient TCP Framed-JSON Stream Collector & FlakyMockStreamServer
# ======================================================================

_HDR_FMT = "!I"
_HDR_SIZE = struct.calcsize(_HDR_FMT)


class CollectorState(str, enum.Enum):
    IDLE = "idle"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    BACKING_OFF = "backing_off"
    STOPPED = "stopped"


def _send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    enc = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(_HDR_FMT, len(enc)) + enc)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf: list[bytes] = []
    rem = n
    while rem > 0:
        chunk = sock.recv(rem)
        if not chunk:
            raise ConnectionError("peer_closed")
        buf.append(chunk)
        rem -= len(chunk)
    return b"".join(buf)


def _recv_frame(sock: socket.socket) -> dict[str, Any]:
    (length,) = struct.unpack(_HDR_FMT, _recv_exact(sock, _HDR_SIZE))
    if length <= 0 or length > 1024 * 1024:
        raise ValueError(f"Bad frame length: {length}")
    return json.loads(_recv_exact(sock, length).decode("utf-8"))


class FlakyMockStreamServer:
    """Deterministic local TCP server that intentionally drops connections to prove reconnect recovery."""

    def __init__(self, *, drop_after_frames: int = 2, total_drops: int = 1) -> None:
        self.drop_after_frames = drop_after_frames
        self.total_drops = total_drops
        self._sock: socket.socket | None = None
        self.port: int = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.drops_executed = 0
        self.frames_sent = 0
        self.connections = 0

    def start(self) -> int:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self.port = int(self._sock.getsockname()[1])
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self.port

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.connections += 1
            conn.settimeout(0.25)
            try:
                _ = _recv_frame(conn)  # hello
                sent_this_conn = 0
                while not self._stop.is_set():
                    if self.drops_executed < self.total_drops and sent_this_conn >= self.drop_after_frames:
                        self.drops_executed += 1
                        break  # intentional drop!
                    self.frames_sent += 1
                    sent_this_conn += 1
                    _send_frame(
                        conn,
                        {"type": "telemetry", "seq": self.frames_sent, "device": "edge-gw-01", "temp_c": 36.2 + (self.frames_sent % 5) * 0.1},
                    )
                    try:
                        msg = _recv_frame(conn)
                        if msg.get("type") == "ping":
                            _send_frame(conn, {"type": "pong", "ts": utc_now_iso()})
                    except socket.timeout:
                        pass
                    time.sleep(0.03)
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)


class StreamCollector:
    """Bounded-buffer TCP stream collector with heartbeat watchdog and exponential backoff."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        db: NexusDB | None = None,
        client_id: str = "nexus-edge-01",
        heartbeat_interval_sec: float = 0.08,
        base_backoff_sec: float = 0.03,
        buffer_size: int = 128,
    ) -> None:
        self.host = host
        self.port = port
        self.db = db
        self.client_id = client_id
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.base_backoff_sec = base_backoff_sec
        self.buffer: collections.deque[dict[str, Any]] = collections.deque(maxlen=buffer_size)
        self.frames_dropped = 0
        self.state = CollectorState.IDLE
        self.state_history: list[dict[str, str]] = [{"state": self.state.value, "at": utc_now_iso()}]
        self.connection_count = 0
        self.reconnect_count = 0
        self.frames_received = 0
        self.heartbeats_sent = 0
        self.heartbeats_acked = 0
        self.heartbeats_missed = 0
        self.last_error: str | None = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _set_state(self, st: CollectorState) -> None:
        with self._lock:
            self.state = st
            self.state_history.append({"state": st.value, "at": utc_now_iso()})
            if len(self.state_history) > 40:
                self.state_history = self.state_history[-40:]

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "client_id": self.client_id,
                "endpoint": f"{self.host}:{self.port}",
                "state": self.state.value,
                "connection_count": self.connection_count,
                "reconnect_count": self.reconnect_count,
                "frames_received": self.frames_received,
                "frames_dropped": self.frames_dropped,
                "heartbeats_sent": self.heartbeats_sent,
                "heartbeats_acked": self.heartbeats_acked,
                "heartbeats_missed": self.heartbeats_missed,
                "last_error": self.last_error,
                "state_history": list(self.state_history[-16:]),
                "recent_frames": list(self.buffer)[-5:],
            }

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._set_state(CollectorState.STOPPED)
        snap = self.metrics()
        if self.db is not None:
            self.db.record_collector_snapshot(snap)
        return snap

    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            self._set_state(CollectorState.CONNECTING if attempt == 0 else CollectorState.RECONNECTING)
            sock: socket.socket | None = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=1.0)
                sock.settimeout(0.15)
                with self._lock:
                    self.connection_count += 1
                    if self.connection_count > 1:
                        self.reconnect_count += 1
                _send_frame(sock, {"type": "hello", "client_id": self.client_id, "ts": utc_now_iso()})
                self._set_state(CollectorState.CONNECTED)
                attempt = 0
                last_ping = time.monotonic()
                while not self._stop.is_set():
                    try:
                        frame = _recv_frame(sock)
                        ftype = frame.get("type")
                        if ftype == "pong":
                            with self._lock:
                                self.heartbeats_acked += 1
                        else:
                            with self._lock:
                                if len(self.buffer) == self.buffer.maxlen:
                                    self.frames_dropped += 1
                                self.buffer.append(frame)
                                self.frames_received += 1
                    except socket.timeout:
                        pass
                    if time.monotonic() - last_ping >= self.heartbeat_interval_sec:
                        _send_frame(sock, {"type": "ping", "ts": utc_now_iso()})
                        with self._lock:
                            self.heartbeats_sent += 1
                        last_ping = time.monotonic()
            except Exception as exc:
                attempt += 1
                with self._lock:
                    self.last_error = str(exc)
                self._set_state(CollectorState.BACKING_OFF)
                delay = min(0.5, self.base_backoff_sec * (2 ** min(attempt - 1, 4))) * (1.0 + random.uniform(-0.1, 0.1))
                self._stop.wait(max(0.01, delay))
            finally:
                if sock:
                    try:
                        sock.close()
                    except OSError:
                        pass


def run_flaky_stream_demo(
    db: NexusDB | None = None,
    *,
    drop_after_frames: int = 2,
    total_drops: int = 1,
    wait_frames: int = 6,
    timeout_sec: float = 3.0,
) -> dict[str, Any]:
    """Run a fast self-contained flaky TCP disconnect -> reconnect recovery proof."""
    server = FlakyMockStreamServer(drop_after_frames=drop_after_frames, total_drops=total_drops)
    port = server.start()
    collector = StreamCollector("127.0.0.1", port, db=db)
    try:
        collector.start()
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            m = collector.metrics()
            if m["frames_received"] >= wait_frames and m["reconnect_count"] >= total_drops:
                break
            time.sleep(0.03)
        result = collector.stop()
        result["server_drops_executed"] = server.drops_executed
        result["server_connections"] = server.connections
        result["recovered"] = result["reconnect_count"] >= total_drops and result["frames_received"] >= wait_frames
        return result
    finally:
        server.stop()
