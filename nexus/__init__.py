"""Nexus Agent OS — Unified Enterprise Self-Hosted AI Digital Employee & Document Intelligence Platform."""

from __future__ import annotations

from pathlib import Path

from .agents import AgentStudio, SentinelService
from .db import NexusDB
from .gateway import ModelGateway
from .knowledge import KnowledgeEngine
from .orchestrator import WorkflowOrchestrator
from .react_agent import ReActAgent

__version__ = "2.0.0"

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_WORKFLOWS_DIR = ROOT_DIR / "workflows"


class NexusOS:
    """Top-level facade wiring all five domains on ONE SQLite database & ONE PII-guarded gateway."""

    def __init__(
        self,
        db_path: str | Path = "nexus_state.db",
        *,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        workflows_dir: str | Path = DEFAULT_WORKFLOWS_DIR,
        output_dir: str | Path | None = None,
        default_provider: str = "local_deterministic",
        webhook_secret: str = "nexus-dev-secret-change-me",
        transport=None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.workflows_dir = Path(workflows_dir)
        self.output_dir = Path(output_dir) if output_dir else ROOT_DIR / ".nexus_out"
        self.db = NexusDB(db_path)
        self.gateway = ModelGateway(self.db, default_provider=default_provider, transport=transport)
        self.knowledge = KnowledgeEngine(self.db, self.gateway, cache_dir=self.output_dir / "pdf_cache")
        self.agents = AgentStudio(self.db, self.knowledge, self.gateway, self.data_dir)
        self.sentinel = SentinelService(self.db, self.gateway, self.data_dir, output_dir=self.output_dir / "sentinel")
        self.orchestrator = WorkflowOrchestrator(
            self.db,
            self.knowledge,
            self.gateway,
            self.agents,
            self.sentinel,
            data_dir=self.data_dir,
            output_dir=self.output_dir,
            webhook_secret=webhook_secret,
        )
        self.orchestrator.load_workflows_dir(self.workflows_dir)
        self.react = ReActAgent(self.db, self.knowledge, self.gateway, self.agents)

    def overview(self) -> dict:
        counts = self.db.table_counts()
        audit_rows = self.db.list_audit_log(limit=200)
        total_redactions = sum(r["redacted_count"] for r in audit_rows)
        return {
            "version": __version__,
            "db_path": self.db.db_path,
            "table_counts": counts,
            "rag_stats": self.knowledge.rag.stats(),
            "gateway": self.gateway.status(),
            "pii_redactions_total": total_redactions,
            "workflow_count": counts.get("workflows", 0),
        }

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "NexusOS":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
