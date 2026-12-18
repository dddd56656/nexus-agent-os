"""Unified thread-safe WAL SQLite state store for Nexus Agent OS.

Single database (`nexus_state.db`) uniting all five domains:
- Documents, cleaned diffs, chunk index, and knowledge-graph triples
- Dynamic DAG workflows, runs, step traces, dead-letter queue, and webhooks
- Sentinel radar incremental items, repo metric snapshots, and briefs
- E-commerce product catalog and SM-2-lite English vocabulary notebook
- Model gateway privacy audit log, eval harness runs, and stream snapshots
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    title TEXT NOT NULL,
    version_tag TEXT NOT NULL DEFAULT 'v1',
    sha256 TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 1,
    chars_total INTEGER NOT NULL DEFAULT 0,
    low_text_pages_json TEXT NOT NULL DEFAULT '[]',
    raw_text TEXT NOT NULL,
    cleaned_markdown TEXT NOT NULL,
    clean_stats_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_name, created_at DESC);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    section TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    tokens_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks(doc_id);

CREATE TABLE IF NOT EXISTS doc_diffs (
    diff_id TEXT PRIMARY KEY,
    old_doc_id TEXT,
    new_doc_id TEXT NOT NULL,
    old_label TEXT NOT NULL,
    new_label TEXT NOT NULL,
    added_lines INTEGER NOT NULL DEFAULT 0,
    removed_lines INTEGER NOT NULL DEFAULT 0,
    unchanged_lines INTEGER NOT NULL DEFAULT 0,
    hunks_count INTEGER NOT NULL DEFAULT 0,
    similarity_ratio REAL NOT NULL DEFAULT 1.0,
    unified_diff TEXT NOT NULL DEFAULT '',
    summary_markdown TEXT NOT NULL DEFAULT '',
    stats_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kg_triples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT,
    subject TEXT NOT NULL,
    subject_type TEXT NOT NULL DEFAULT 'Entity',
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    object_type TEXT NOT NULL DEFAULT 'Entity',
    confidence REAL NOT NULL DEFAULT 0.75,
    source_page INTEGER,
    evidence TEXT NOT NULL DEFAULT '',
    extractor TEXT NOT NULL DEFAULT 'rule',
    created_at TEXT NOT NULL,
    UNIQUE(subject, predicate, object, source_page)
);

CREATE INDEX IF NOT EXISTS idx_kg_subject ON kg_triples(subject);
CREATE INDEX IF NOT EXISTS idx_kg_object ON kg_triples(object);
CREATE INDEX IF NOT EXISTS idx_kg_doc ON kg_triples(doc_id);

CREATE TABLE IF NOT EXISTS workflows (
    workflow_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT '1.0.0',
    description TEXT NOT NULL DEFAULT '',
    definition_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    trigger_type TEXT NOT NULL DEFAULT 'manual',
    status TEXT NOT NULL,
    inputs_json TEXT NOT NULL DEFAULT '{}',
    outputs_json TEXT NOT NULL DEFAULT '{}',
    topo_order_json TEXT NOT NULL DEFAULT '[]',
    layers_json TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    idempotency_key TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    duration_ms REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_wf_runs_wf ON workflow_runs(workflow_id, started_at DESC);

CREATE TABLE IF NOT EXISTS workflow_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    node_type TEXT NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    inputs_json TEXT NOT NULL DEFAULT '{}',
    output_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_wf_steps_run ON workflow_steps(run_id);

CREATE TABLE IF NOT EXISTS dead_letters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    workflow_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    node_type TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS webhook_events (
    dedup_key TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    workflow_id TEXT,
    signature_valid INTEGER NOT NULL DEFAULT 0,
    run_id TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    received_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sentinel_items (
    entity_type TEXT NOT NULL,
    entity_key TEXT NOT NULL,
    repo TEXT NOT NULL DEFAULT '',
    fingerprint TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    last_updated_run_id INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (entity_type, entity_key)
);

CREATE TABLE IF NOT EXISTS sentinel_repo_snapshots (
    full_name TEXT PRIMARY KEY,
    stargazers_count INTEGER NOT NULL DEFAULT 0,
    forks_count INTEGER NOT NULL DEFAULT 0,
    open_issues_count INTEGER NOT NULL DEFAULT 0,
    pushed_at TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sentinel_reports (
    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_mode TEXT NOT NULL,
    new_count INTEGER NOT NULL DEFAULT 0,
    updated_count INTEGER NOT NULL DEFAULT 0,
    unchanged_count INTEGER NOT NULL DEFAULT 0,
    repo_deltas_json TEXT NOT NULL DEFAULT '[]',
    diff_json TEXT NOT NULL DEFAULT '{}',
    summary_markdown TEXT NOT NULL DEFAULT '',
    summary_engine TEXT NOT NULL DEFAULT 'local_deterministic',
    eml_path TEXT NOT NULL DEFAULT '',
    mail_status TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vocab_book (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    word TEXT NOT NULL UNIQUE COLLATE NOCASE,
    meaning TEXT NOT NULL,
    example TEXT NOT NULL DEFAULT '',
    scenario TEXT NOT NULL DEFAULT 'daily',
    review_count INTEGER NOT NULL DEFAULT 0,
    ease_factor REAL NOT NULL DEFAULT 2.5,
    interval_days INTEGER NOT NULL DEFAULT 0,
    last_quality INTEGER,
    next_review_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price_cny REAL NOT NULL,
    stock INTEGER NOT NULL,
    warranty_months INTEGER NOT NULL DEFAULT 12,
    hygiene_sealed INTEGER NOT NULL DEFAULT 0,
    specs_json TEXT NOT NULL DEFAULT '{}',
    highlights TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    backend TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    exact_match_avg REAL NOT NULL,
    token_f1_avg REAL NOT NULL,
    rouge_l_avg REAL NOT NULL,
    json_valid_rate REAL,
    safety_pass_rate REAL NOT NULL,
    refusal_recall REAL,
    over_refusal_rate REAL,
    latency_p50_ms REAL,
    latency_p95_ms REAL,
    report_json TEXT NOT NULL,
    report_markdown TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    component TEXT NOT NULL,
    action TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    pii_redactions_json TEXT NOT NULL DEFAULT '{}',
    redacted_count INTEGER NOT NULL DEFAULT 0,
    prompt_preview TEXT NOT NULL DEFAULT '',
    latency_ms REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ok',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at DESC);

CREATE TABLE IF NOT EXISTS collector_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    state TEXT NOT NULL,
    connection_count INTEGER NOT NULL DEFAULT 0,
    reconnect_count INTEGER NOT NULL DEFAULT 0,
    frames_received INTEGER NOT NULL DEFAULT 0,
    frames_dropped INTEGER NOT NULL DEFAULT 0,
    heartbeats_sent INTEGER NOT NULL DEFAULT 0,
    heartbeats_acked INTEGER NOT NULL DEFAULT 0,
    heartbeats_missed INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    snapshot_json TEXT NOT NULL DEFAULT '{}',
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS react_runs (
    run_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    steps_used INTEGER NOT NULL DEFAULT 0,
    max_steps INTEGER NOT NULL DEFAULT 5,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    token_budget INTEGER NOT NULL DEFAULT 1200,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    final_answer TEXT NOT NULL DEFAULT '',
    trace_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
"""

ALL_TABLES: tuple[str, ...] = (
    "documents",
    "document_chunks",
    "doc_diffs",
    "kg_triples",
    "workflows",
    "workflow_runs",
    "workflow_steps",
    "dead_letters",
    "webhook_events",
    "sentinel_items",
    "sentinel_repo_snapshots",
    "sentinel_reports",
    "vocab_book",
    "products",
    "eval_runs",
    "audit_log",
    "collector_snapshots",
    "react_runs",
)


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp without microseconds."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _jload(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


class NexusDB:
    """Thread-safe WAL SQLite facade backing every Nexus Agent OS subsystem."""

    def __init__(self, db_path: str | Path = "nexus_state.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "NexusDB":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def table_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._lock:
            for tbl in ALL_TABLES:
                row = self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                counts[tbl] = int(row[0]) if row else 0
        return counts

    # ------------------------------------------------------------------
    # Documents, chunks, diffs, knowledge graph
    # ------------------------------------------------------------------

    def upsert_document(
        self,
        *,
        doc_id: str,
        source_name: str,
        doc_type: str,
        title: str,
        version_tag: str,
        sha256: str,
        page_count: int,
        chars_total: int,
        low_text_pages: list[int],
        raw_text: str,
        cleaned_markdown: str,
        clean_stats: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, source_name, doc_type, title, version_tag, sha256,
                    page_count, chars_total, low_text_pages_json, raw_text,
                    cleaned_markdown, clean_stats_json, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    source_name = excluded.source_name,
                    doc_type = excluded.doc_type,
                    title = excluded.title,
                    version_tag = excluded.version_tag,
                    sha256 = excluded.sha256,
                    page_count = excluded.page_count,
                    chars_total = excluded.chars_total,
                    low_text_pages_json = excluded.low_text_pages_json,
                    raw_text = excluded.raw_text,
                    cleaned_markdown = excluded.cleaned_markdown,
                    clean_stats_json = excluded.clean_stats_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    doc_id,
                    source_name,
                    doc_type,
                    title,
                    version_tag,
                    sha256,
                    page_count,
                    chars_total,
                    _jdump(low_text_pages),
                    raw_text,
                    cleaned_markdown,
                    _jdump(clean_stats),
                    _jdump(metadata or {}),
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return self.get_document(doc_id) or {}

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        if not row:
            return None
        return self._decode_doc(row)

    def find_latest_document_by_source(
        self, source_name: str, exclude_doc_id: str | None = None
    ) -> dict[str, Any] | None:
        with self._lock:
            if exclude_doc_id:
                row = self._conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE source_name = ? AND doc_id != ?
                    ORDER BY created_at DESC, rowid DESC LIMIT 1
                    """,
                    (source_name, exclude_doc_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE source_name = ?
                    ORDER BY created_at DESC, rowid DESC LIMIT 1
                    """,
                    (source_name,),
                ).fetchone()
        return self._decode_doc(row) if row else None

    def list_documents(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [self._decode_doc(r, include_bodies=False) for r in rows]

    @staticmethod
    def _decode_doc(row: sqlite3.Row, include_bodies: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "doc_id": row["doc_id"],
            "source_name": row["source_name"],
            "doc_type": row["doc_type"],
            "title": row["title"],
            "version_tag": row["version_tag"],
            "sha256": row["sha256"],
            "page_count": row["page_count"],
            "chars_total": row["chars_total"],
            "low_text_pages": _jload(row["low_text_pages_json"], []),
            "clean_stats": _jload(row["clean_stats_json"], {}),
            "metadata": _jload(row["metadata_json"], {}),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if include_bodies:
            out["raw_text"] = row["raw_text"]
            out["cleaned_markdown"] = row["cleaned_markdown"]
        else:
            out["preview"] = (row["cleaned_markdown"] or "")[:240]
        return out

    def replace_document_chunks(self, doc_id: str, chunks: list[dict[str, Any]]) -> int:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            for ch in chunks:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO document_chunks (
                        chunk_id, doc_id, source, title, section,
                        chunk_text, metadata_json, tokens_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch["chunk_id"],
                        doc_id,
                        ch["source"],
                        ch["title"],
                        ch["section"],
                        ch["text"],
                        _jdump(ch.get("metadata") or {}),
                        _jdump(ch.get("tokens") or []),
                        now,
                    ),
                )
            self._conn.commit()
        return len(chunks)

    def load_all_chunks(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM document_chunks ORDER BY chunk_id ASC"
            ).fetchall()
        return [
            {
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "source": r["source"],
                "title": r["title"],
                "section": r["section"],
                "text": r["chunk_text"],
                "metadata": _jload(r["metadata_json"], {}),
                "tokens": _jload(r["tokens_json"], []),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def save_diff(
        self,
        *,
        diff_id: str | None = None,
        old_doc_id: str | None,
        new_doc_id: str,
        old_label: str,
        new_label: str,
        added_lines: int,
        removed_lines: int,
        unchanged_lines: int,
        hunks_count: int,
        similarity_ratio: float,
        unified_diff: str,
        summary_markdown: str,
        stats: dict[str, Any],
    ) -> dict[str, Any]:
        did = diff_id or f"diff-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO doc_diffs (
                    diff_id, old_doc_id, new_doc_id, old_label, new_label,
                    added_lines, removed_lines, unchanged_lines, hunks_count,
                    similarity_ratio, unified_diff, summary_markdown, stats_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did,
                    old_doc_id,
                    new_doc_id,
                    old_label,
                    new_label,
                    added_lines,
                    removed_lines,
                    unchanged_lines,
                    hunks_count,
                    float(similarity_ratio),
                    unified_diff,
                    summary_markdown,
                    _jdump(stats),
                    now,
                ),
            )
            self._conn.commit()
        return {
            "diff_id": did,
            "old_doc_id": old_doc_id,
            "new_doc_id": new_doc_id,
            "old_label": old_label,
            "new_label": new_label,
            "added_lines": added_lines,
            "removed_lines": removed_lines,
            "unchanged_lines": unchanged_lines,
            "hunks_count": hunks_count,
            "similarity_ratio": round(float(similarity_ratio), 4),
            "unified_diff": unified_diff,
            "summary_markdown": summary_markdown,
            "stats": stats,
            "created_at": now,
        }

    def list_diffs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM doc_diffs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [
            {
                "diff_id": r["diff_id"],
                "old_doc_id": r["old_doc_id"],
                "new_doc_id": r["new_doc_id"],
                "old_label": r["old_label"],
                "new_label": r["new_label"],
                "added_lines": r["added_lines"],
                "removed_lines": r["removed_lines"],
                "unchanged_lines": r["unchanged_lines"],
                "hunks_count": r["hunks_count"],
                "similarity_ratio": r["similarity_ratio"],
                "unified_diff": r["unified_diff"],
                "summary_markdown": r["summary_markdown"],
                "stats": _jload(r["stats_json"], {}),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def upsert_triples(self, doc_id: str | None, triples: list[dict[str, Any]]) -> int:
        now = utc_now_iso()
        inserted = 0
        with self._lock:
            for t in triples:
                page = t.get("source_page")
                cur = self._conn.execute(
                    """
                    INSERT INTO kg_triples (
                        doc_id, subject, subject_type, predicate, object, object_type,
                        confidence, source_page, evidence, extractor, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(subject, predicate, object, source_page) DO UPDATE SET
                        confidence = MAX(kg_triples.confidence, excluded.confidence),
                        doc_id = COALESCE(excluded.doc_id, kg_triples.doc_id),
                        evidence = CASE WHEN excluded.evidence != '' THEN excluded.evidence ELSE kg_triples.evidence END
                    """,
                    (
                        doc_id,
                        str(t["subject"]),
                        str(t.get("subject_type", "Entity")),
                        str(t["predicate"]).upper(),
                        str(t["object"]),
                        str(t.get("object_type", "Entity")),
                        float(t.get("confidence", 0.75)),
                        int(page) if page is not None else -1,
                        str(t.get("evidence", ""))[:200],
                        str(t.get("extractor", "rule")),
                        now,
                    ),
                )
                if cur.rowcount:
                    inserted += 1
            self._conn.commit()
        return inserted

    def list_triples(
        self,
        *,
        doc_id: str | None = None,
        search_terms: list[str] | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if doc_id:
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if search_terms:
            sub_clauses: list[str] = []
            for term in search_terms[:12]:
                clean = term.strip()
                if len(clean) < 2:
                    continue
                like = f"%{clean}%"
                sub_clauses.append("(LOWER(subject) LIKE LOWER(?) OR LOWER(object) LIKE LOWER(?) OR LOWER(evidence) LIKE LOWER(?))")
                params.extend([like, like, like])
            if sub_clauses:
                clauses.append("(" + " OR ".join(sub_clauses) + ")")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM kg_triples {where_sql} ORDER BY confidence DESC, id DESC LIMIT ?"
        params.append(max(1, min(1000, int(limit))))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [
            {
                "id": r["id"],
                "doc_id": r["doc_id"],
                "subject": r["subject"],
                "subject_type": r["subject_type"],
                "predicate": r["predicate"],
                "object": r["object"],
                "object_type": r["object_type"],
                "confidence": r["confidence"],
                "source_page": None if r["source_page"] == -1 else r["source_page"],
                "evidence": r["evidence"],
                "extractor": r["extractor"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Workflows, runs, steps, dead letters, webhooks
    # ------------------------------------------------------------------

    def save_workflow(self, definition: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO workflows (workflow_id, name, version, description, definition_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(workflow_id) DO UPDATE SET
                    name = excluded.name,
                    version = excluded.version,
                    description = excluded.description,
                    definition_json = excluded.definition_json,
                    updated_at = excluded.updated_at
                """,
                (
                    definition["id"],
                    definition.get("name", definition["id"]),
                    definition.get("version", "1.0.0"),
                    definition.get("description", ""),
                    _jdump(definition),
                    now,
                ),
            )
            self._conn.commit()

    def get_workflow(self, workflow_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM workflows WHERE workflow_id = ?", (workflow_id,)
            ).fetchone()
        if not row:
            return None
        return {
            "workflow_id": row["workflow_id"],
            "name": row["name"],
            "version": row["version"],
            "description": row["description"],
            "definition": _jload(row["definition_json"], {}),
            "updated_at": row["updated_at"],
        }

    def list_workflows(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM workflows ORDER BY workflow_id ASC"
            ).fetchall()
        return [
            {
                "workflow_id": r["workflow_id"],
                "name": r["name"],
                "version": r["version"],
                "description": r["description"],
                "definition": _jload(r["definition_json"], {}),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def create_run(
        self,
        run_id: str,
        workflow_id: str,
        trigger_type: str,
        inputs: dict[str, Any],
        started_at: str,
        idempotency_key: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO workflow_runs (
                    run_id, workflow_id, trigger_type, status, inputs_json,
                    idempotency_key, started_at
                ) VALUES (?, ?, ?, 'running', ?, ?, ?)
                """,
                (run_id, workflow_id, trigger_type, _jdump(inputs), idempotency_key, started_at),
            )
            self._conn.commit()

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        outputs: dict[str, Any],
        topo_order: list[str],
        layers: list[list[str]],
        error: str | None,
        finished_at: str,
        duration_ms: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE workflow_runs
                SET status = ?, outputs_json = ?, topo_order_json = ?, layers_json = ?,
                    error = ?, finished_at = ?, duration_ms = ?
                WHERE run_id = ?
                """,
                (
                    status,
                    _jdump(outputs),
                    _jdump(topo_order),
                    _jdump(layers),
                    error,
                    finished_at,
                    round(duration_ms, 2),
                    run_id,
                ),
            )
            self._conn.commit()

    def record_step(
        self,
        run_id: str,
        *,
        node_id: str,
        node_type: str,
        status: str,
        attempts: int,
        inputs: dict[str, Any],
        output: dict[str, Any],
        error: str | None,
        started_at: str,
        finished_at: str,
        duration_ms: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO workflow_steps (
                    run_id, node_id, node_type, status, attempts,
                    inputs_json, output_json, error, started_at, finished_at, duration_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    node_id,
                    node_type,
                    status,
                    attempts,
                    _jdump(inputs),
                    _jdump(output),
                    error,
                    started_at,
                    finished_at,
                    round(duration_ms, 2),
                ),
            )
            self._conn.commit()

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM workflow_runs ORDER BY started_at DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [self._decode_run(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if not row:
                return None
            step_rows = self._conn.execute(
                "SELECT * FROM workflow_steps WHERE run_id = ? ORDER BY id ASC", (run_id,)
            ).fetchall()
        data = self._decode_run(row)
        data["steps"] = [
            {
                "node_id": s["node_id"],
                "node_type": s["node_type"],
                "status": s["status"],
                "attempts": s["attempts"],
                "inputs": _jload(s["inputs_json"], {}),
                "output": _jload(s["output_json"], {}),
                "error": s["error"],
                "started_at": s["started_at"],
                "finished_at": s["finished_at"],
                "duration_ms": s["duration_ms"],
            }
            for s in step_rows
        ]
        return data

    @staticmethod
    def _decode_run(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "workflow_id": row["workflow_id"],
            "trigger_type": row["trigger_type"],
            "status": row["status"],
            "inputs": _jload(row["inputs_json"], {}),
            "outputs": _jload(row["outputs_json"], {}),
            "topo_order": _jload(row["topo_order_json"], []),
            "layers": _jload(row["layers_json"], []),
            "error": row["error"],
            "idempotency_key": row["idempotency_key"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "duration_ms": row["duration_ms"],
        }

    def add_dead_letter(
        self,
        *,
        run_id: str,
        workflow_id: str,
        node_id: str,
        node_type: str,
        payload: dict[str, Any],
        error: str,
        attempts: int,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO dead_letters (
                    run_id, workflow_id, node_id, node_type,
                    payload_json, error, attempts, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (run_id, workflow_id, node_id, node_type, _jdump(payload), error, attempts, now),
            )
            dl_id = int(cur.lastrowid)
            self._conn.commit()
        return {
            "id": dl_id,
            "run_id": run_id,
            "workflow_id": workflow_id,
            "node_id": node_id,
            "node_type": node_type,
            "error": error,
            "attempts": attempts,
            "status": "open",
            "created_at": now,
        }

    def list_dead_letters(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dead_letters ORDER BY id DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "run_id": r["run_id"],
                "workflow_id": r["workflow_id"],
                "node_id": r["node_id"],
                "node_type": r["node_type"],
                "payload": _jload(r["payload_json"], {}),
                "error": r["error"],
                "attempts": r["attempts"],
                "status": r["status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def record_webhook_event(
        self,
        *,
        dedup_key: str,
        event_id: str,
        event_type: str,
        workflow_id: str | None,
        signature_valid: bool,
        run_id: str | None,
        payload: dict[str, Any],
        status: str,
    ) -> bool:
        """Insert webhook event atomically. Returns True if new, False if duplicate dedup_key."""
        now = utc_now_iso()
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO webhook_events (
                        dedup_key, event_id, event_type, workflow_id,
                        signature_valid, run_id, payload_json, status, received_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dedup_key,
                        event_id,
                        event_type,
                        workflow_id,
                        1 if signature_valid else 0,
                        run_id,
                        _jdump(payload),
                        status,
                        now,
                    ),
                )
                self._conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def get_webhook_event(self, dedup_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM webhook_events WHERE dedup_key = ?", (dedup_key,)
            ).fetchone()
        if not row:
            return None
        return {
            "dedup_key": row["dedup_key"],
            "event_id": row["event_id"],
            "event_type": row["event_type"],
            "workflow_id": row["workflow_id"],
            "signature_valid": bool(row["signature_valid"]),
            "run_id": row["run_id"],
            "status": row["status"],
            "received_at": row["received_at"],
        }

    def update_webhook_run(self, dedup_key: str, run_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE webhook_events SET run_id = ?, status = ? WHERE dedup_key = ?",
                (run_id, status, dedup_key),
            )
            self._conn.commit()

    def list_webhook_events(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM webhook_events ORDER BY received_at DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
        return [
            {
                "dedup_key": r["dedup_key"],
                "event_id": r["event_id"],
                "event_type": r["event_type"],
                "workflow_id": r["workflow_id"],
                "signature_valid": bool(r["signature_valid"]),
                "run_id": r["run_id"],
                "status": r["status"],
                "received_at": r["received_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Sentinel radar
    # ------------------------------------------------------------------

    def get_sentinel_repo_snapshot(self, full_name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sentinel_repo_snapshots WHERE full_name = ?", (full_name,)
            ).fetchone()
        return dict(row) if row else None

    def upsert_sentinel_repo_snapshot(self, repo: dict[str, Any], updated_at: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sentinel_repo_snapshots (
                    full_name, stargazers_count, forks_count, open_issues_count,
                    pushed_at, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(full_name) DO UPDATE SET
                    stargazers_count = excluded.stargazers_count,
                    forks_count = excluded.forks_count,
                    open_issues_count = excluded.open_issues_count,
                    pushed_at = excluded.pushed_at,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    repo["full_name"],
                    int(repo.get("stargazers_count", 0)),
                    int(repo.get("forks_count", 0)),
                    int(repo.get("open_issues_count", 0)),
                    str(repo.get("pushed_at", "")),
                    _jdump(repo),
                    updated_at,
                ),
            )
            self._conn.commit()

    def get_sentinel_item(self, entity_type: str, entity_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sentinel_items WHERE entity_type = ? AND entity_key = ?",
                (entity_type, entity_key),
            ).fetchone()
        return dict(row) if row else None

    def upsert_sentinel_item(
        self,
        *,
        entity_type: str,
        entity_key: str,
        repo: str,
        fingerprint: str,
        title: str,
        payload: dict[str, Any],
        seen_at: str,
        report_id: int,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sentinel_items (
                    entity_type, entity_key, repo, fingerprint, title,
                    payload_json, first_seen_at, last_seen_at, last_updated_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, entity_key) DO UPDATE SET
                    fingerprint = excluded.fingerprint,
                    title = excluded.title,
                    payload_json = excluded.payload_json,
                    last_seen_at = excluded.last_seen_at,
                    last_updated_run_id = excluded.last_updated_run_id
                """,
                (
                    entity_type,
                    entity_key,
                    repo,
                    fingerprint,
                    title,
                    _jdump(payload),
                    seen_at,
                    seen_at,
                    report_id,
                ),
            )
            self._conn.commit()

    def create_sentinel_report(self, source_mode: str, started_at: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO sentinel_reports (source_mode, created_at) VALUES (?, ?)",
                (source_mode, started_at),
            )
            rid = int(cur.lastrowid)
            self._conn.commit()
            return rid

    def finalize_sentinel_report(
        self,
        report_id: int,
        *,
        new_count: int,
        updated_count: int,
        unchanged_count: int,
        repo_deltas: list[dict[str, Any]],
        diff_data: dict[str, Any],
        summary_markdown: str,
        summary_engine: str,
        eml_path: str = "",
        mail_status: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE sentinel_reports
                SET new_count = ?, updated_count = ?, unchanged_count = ?,
                    repo_deltas_json = ?, diff_json = ?, summary_markdown = ?,
                    summary_engine = ?, eml_path = ?, mail_status = ?
                WHERE report_id = ?
                """,
                (
                    new_count,
                    updated_count,
                    unchanged_count,
                    _jdump(repo_deltas),
                    _jdump(diff_data),
                    summary_markdown,
                    summary_engine,
                    eml_path,
                    mail_status,
                    report_id,
                ),
            )
            self._conn.commit()

    def list_sentinel_reports(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sentinel_reports ORDER BY report_id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [
            {
                "report_id": r["report_id"],
                "source_mode": r["source_mode"],
                "new_count": r["new_count"],
                "updated_count": r["updated_count"],
                "unchanged_count": r["unchanged_count"],
                "repo_deltas": _jload(r["repo_deltas_json"], []),
                "diff": _jload(r["diff_json"], {}),
                "summary_markdown": r["summary_markdown"],
                "summary_engine": r["summary_engine"],
                "eml_path": r["eml_path"],
                "mail_status": r["mail_status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Products (strictly parameterized — SQLi-safe)
    # ------------------------------------------------------------------

    def load_products_json(self, path: str | Path) -> int:
        items = json.loads(Path(path).read_text(encoding="utf-8"))
        with self._lock:
            for item in items:
                self._conn.execute(
                    """
                    INSERT INTO products (
                        sku, name, category, price_cny, stock,
                        warranty_months, hygiene_sealed, specs_json, highlights
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sku) DO UPDATE SET
                        name = excluded.name,
                        category = excluded.category,
                        price_cny = excluded.price_cny,
                        stock = excluded.stock,
                        warranty_months = excluded.warranty_months,
                        hygiene_sealed = excluded.hygiene_sealed,
                        specs_json = excluded.specs_json,
                        highlights = excluded.highlights
                    """,
                    (
                        str(item["sku"]),
                        str(item["name"]),
                        str(item["category"]),
                        float(item["price_cny"]),
                        int(item["stock"]),
                        int(item.get("warranty_months", 12)),
                        1 if item.get("hygiene_sealed") else 0,
                        _jdump(item.get("specs", {})),
                        str(item.get("highlights", "")),
                    ),
                )
            self._conn.commit()
        return len(items)

    def get_product_by_sku(self, sku: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM products WHERE UPPER(sku) = UPPER(?)",
                (sku.strip(),),
            ).fetchone()
        return self._decode_product(row) if row else None

    def search_products(
        self,
        *,
        keyword: str | None = None,
        category: str | None = None,
        max_price: float | None = None,
        only_in_stock: bool = False,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if keyword and keyword.strip():
            like_val = f"%{keyword.strip()}%"
            clauses.append("(sku LIKE ? OR name LIKE ? OR specs_json LIKE ? OR highlights LIKE ?)")
            params.extend([like_val, like_val, like_val, like_val])
        if category and category.strip():
            clauses.append("category = ?")
            params.append(category.strip().lower())
        if max_price is not None:
            clauses.append("price_cny <= ?")
            params.append(float(max_price))
        if only_in_stock:
            clauses.append("stock > 0")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM products {where_sql} ORDER BY stock DESC, price_cny ASC LIMIT ?"
        params.append(max(1, min(100, int(limit))))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._decode_product(r) for r in rows]

    @staticmethod
    def _decode_product(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "sku": row["sku"],
            "name": row["name"],
            "category": row["category"],
            "price_cny": row["price_cny"],
            "stock": row["stock"],
            "in_stock": row["stock"] > 0,
            "warranty_months": row["warranty_months"],
            "hygiene_sealed": bool(row["hygiene_sealed"]),
            "specs": _jload(row["specs_json"], {}),
            "highlights": row["highlights"],
        }

    # ------------------------------------------------------------------
    # Vocab book (SM-2-lite spaced repetition)
    # ------------------------------------------------------------------

    def add_vocab_word(
        self, word: str, meaning: str, example: str = "", scenario: str = "daily"
    ) -> dict[str, Any]:
        clean = word.strip().lower()
        if not clean:
            raise ValueError("word must not be empty")
        now = utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM vocab_book WHERE word = ?", (clean,)
            ).fetchone()
            if existing:
                self._conn.execute(
                    """
                    UPDATE vocab_book
                    SET meaning = ?, example = ?, scenario = ?, updated_at = ?
                    WHERE word = ?
                    """,
                    (
                        meaning or existing["meaning"],
                        example or existing["example"],
                        scenario or existing["scenario"],
                        now,
                        clean,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO vocab_book (
                        word, meaning, example, scenario, next_review_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean, meaning, example, scenario, now, now, now),
                )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM vocab_book WHERE word = ?", (clean,)
            ).fetchone()
        return dict(row) if row else {}

    def list_vocab_words(self, scenario: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            if scenario:
                rows = self._conn.execute(
                    "SELECT * FROM vocab_book WHERE scenario = ? ORDER BY next_review_at ASC, id DESC LIMIT ?",
                    (scenario, max(1, limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM vocab_book ORDER BY next_review_at ASC, id DESC LIMIT ?",
                    (max(1, limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def review_vocab_word(self, word: str, quality: int = 4) -> dict[str, Any]:
        q = max(1, min(5, int(quality)))
        clean = word.strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM vocab_book WHERE word = ?", (clean,)
            ).fetchone()
            if not row:
                raise KeyError(f"Word not found in vocab_book: {word}")
            review_count = int(row["review_count"]) + 1
            ease = float(row["ease_factor"])
            prev_interval = int(row["interval_days"])
            if q < 3:
                interval = 1
            elif prev_interval == 0:
                interval = 1
            elif prev_interval == 1:
                interval = 3
            else:
                interval = max(1, round(prev_interval * ease))
            ease = max(1.3, round(ease + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)), 2))
            now_dt = datetime.now(timezone.utc).replace(microsecond=0)
            next_due = (now_dt + timedelta(days=interval)).isoformat()
            self._conn.execute(
                """
                UPDATE vocab_book
                SET review_count = ?, ease_factor = ?, interval_days = ?, last_quality = ?,
                    next_review_at = ?, updated_at = ?
                WHERE word = ?
                """,
                (review_count, ease, interval, q, next_due, now_dt.isoformat(), clean),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM vocab_book WHERE word = ?", (clean,)
            ).fetchone()
        return dict(updated) if updated else {}

    # ------------------------------------------------------------------
    # Eval runs, audit log, stream collector snapshots
    # ------------------------------------------------------------------

    def save_eval_run(self, report_dict: dict[str, Any], report_markdown: str) -> dict[str, Any]:
        eval_id = f"eval-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_runs (
                    eval_id, model_name, backend, total_cases, exact_match_avg,
                    token_f1_avg, rouge_l_avg, json_valid_rate, safety_pass_rate,
                    refusal_recall, over_refusal_rate, latency_p50_ms, latency_p95_ms,
                    report_json, report_markdown, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    report_dict["model_name"],
                    report_dict["backend"],
                    int(report_dict["total_cases"]),
                    float(report_dict["exact_match_avg"]),
                    float(report_dict["token_f1_avg"]),
                    float(report_dict["rouge_l_avg"]),
                    report_dict.get("json_valid_rate"),
                    float(report_dict["safety_pass_rate"]),
                    report_dict.get("refusal_recall"),
                    report_dict.get("over_refusal_rate"),
                    report_dict.get("latency_p50_ms"),
                    report_dict.get("latency_p95_ms"),
                    _jdump(report_dict),
                    report_markdown,
                    now,
                ),
            )
            self._conn.commit()
        return {"eval_id": eval_id, "created_at": now, **report_dict, "report_markdown": report_markdown}

    def list_eval_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [
            {
                "eval_id": r["eval_id"],
                "model_name": r["model_name"],
                "backend": r["backend"],
                "total_cases": r["total_cases"],
                "exact_match_avg": r["exact_match_avg"],
                "token_f1_avg": r["token_f1_avg"],
                "rouge_l_avg": r["rouge_l_avg"],
                "json_valid_rate": r["json_valid_rate"],
                "safety_pass_rate": r["safety_pass_rate"],
                "refusal_recall": r["refusal_recall"],
                "over_refusal_rate": r["over_refusal_rate"],
                "latency_p50_ms": r["latency_p50_ms"],
                "latency_p95_ms": r["latency_p95_ms"],
                "report": _jload(r["report_json"], {}),
                "report_markdown": r["report_markdown"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def log_audit(
        self,
        *,
        component: str,
        action: str,
        provider: str = "",
        model: str = "",
        pii_redactions: dict[str, int] | None = None,
        prompt_preview: str = "",
        latency_ms: float = 0.0,
        status: str = "ok",
        meta: dict[str, Any] | None = None,
    ) -> int:
        redactions = pii_redactions or {}
        total_redacted = sum(int(v) for v in redactions.values())
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO audit_log (
                    component, action, provider, model, pii_redactions_json,
                    redacted_count, prompt_preview, latency_ms, status, meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    component,
                    action,
                    provider,
                    model,
                    _jdump(redactions),
                    total_redacted,
                    prompt_preview[:300],
                    round(float(latency_ms), 2),
                    status,
                    _jdump(meta or {}),
                    now,
                ),
            )
            audit_id = int(cur.lastrowid)
            self._conn.commit()
        return audit_id

    def list_audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "component": r["component"],
                "action": r["action"],
                "provider": r["provider"],
                "model": r["model"],
                "pii_redactions": _jload(r["pii_redactions_json"], {}),
                "redacted_count": r["redacted_count"],
                "prompt_preview": r["prompt_preview"],
                "latency_ms": r["latency_ms"],
                "status": r["status"],
                "meta": _jload(r["meta_json"], {}),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def record_collector_snapshot(self, metrics: dict[str, Any]) -> int:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO collector_snapshots (
                    client_id, endpoint, state, connection_count, reconnect_count,
                    frames_received, frames_dropped, heartbeats_sent, heartbeats_acked,
                    heartbeats_missed, last_error, snapshot_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(metrics.get("client_id", "nexus-edge-01")),
                    str(metrics.get("endpoint", "")),
                    str(metrics.get("state", "idle")),
                    int(metrics.get("connection_count", 0)),
                    int(metrics.get("reconnect_count", 0)),
                    int(metrics.get("frames_received", 0)),
                    int(metrics.get("frames_dropped", 0)),
                    int(metrics.get("heartbeats_sent", 0)),
                    int(metrics.get("heartbeats_acked", 0)),
                    int(metrics.get("heartbeats_missed", 0)),
                    metrics.get("last_error"),
                    _jdump(metrics),
                    now,
                ),
            )
            sid = int(cur.lastrowid)
            self._conn.commit()
        return sid

    def list_collector_snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM collector_snapshots ORDER BY id DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "client_id": r["client_id"],
                "endpoint": r["endpoint"],
                "state": r["state"],
                "connection_count": r["connection_count"],
                "reconnect_count": r["reconnect_count"],
                "frames_received": r["frames_received"],
                "frames_dropped": r["frames_dropped"],
                "heartbeats_sent": r["heartbeats_sent"],
                "heartbeats_acked": r["heartbeats_acked"],
                "heartbeats_missed": r["heartbeats_missed"],
                "last_error": r["last_error"],
                "snapshot": _jload(r["snapshot_json"], {}),
                "recorded_at": r["recorded_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # ReAct agent traces (v2.0)
    # ------------------------------------------------------------------

    def save_react_run(
        self,
        *,
        run_id: str | None = None,
        goal: str,
        status: str,
        steps_used: int,
        max_steps: int,
        tokens_used: int,
        token_budget: int,
        estimated_cost_usd: float,
        final_answer: str,
        trace: list[dict[str, Any]],
    ) -> dict[str, Any]:
        rid = run_id or f"react-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO react_runs (
                    run_id, goal, status, steps_used, max_steps,
                    tokens_used, token_budget, estimated_cost_usd,
                    final_answer, trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid, goal, status, int(steps_used), int(max_steps),
                    int(tokens_used), int(token_budget), float(estimated_cost_usd),
                    final_answer, _jdump(trace), now,
                ),
            )
            self._conn.commit()
        return {
            "run_id": rid,
            "goal": goal,
            "status": status,
            "steps_used": int(steps_used),
            "max_steps": int(max_steps),
            "tokens_used": int(tokens_used),
            "token_budget": int(token_budget),
            "estimated_cost_usd": round(float(estimated_cost_usd), 6),
            "final_answer": final_answer,
            "trace": trace,
            "created_at": now,
        }

    def list_react_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM react_runs ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "goal": r["goal"],
                "status": r["status"],
                "steps_used": r["steps_used"],
                "max_steps": r["max_steps"],
                "tokens_used": r["tokens_used"],
                "token_budget": r["token_budget"],
                "estimated_cost_usd": r["estimated_cost_usd"],
                "final_answer": r["final_answer"],
                "trace": _jload(r["trace_json"], []),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def count_mcp_audit_calls(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE component = 'mcp_server'"
            ).fetchone()
        return int(row[0]) if row else 0
