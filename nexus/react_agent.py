"""Bounded deterministic ReAct tool-calling loop with PII-scrubbed observations and SQLite traces.

Implements `Thought -> Action -> Observation -> Final Answer` guarded by:
- `max_steps` hard step cap
- `token_budget` cumulative token budget cap
- Mandatory `scrub_pii()` on every tool observation & prompt preview
- Persistent full trace saved into `NexusDB.react_runs`
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .agents import AgentStudio, check_after_sales_eligibility
from .db import NexusDB
from .gateway import ModelGateway, estimate_training_vram, scrub_pii
from .knowledge import KnowledgeEngine


def _est_tokens(text: str) -> int:
    # Conservative bilingual token estimate (~1 CJK char ≈ 1.3 tok, ~4 ASCII chars ≈ 1 tok)
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    other = max(0, len(text) - cjk)
    return max(1, int(math.ceil(cjk * 1.3 + other / 4.0)))


def _extract_sku(text: str) -> str | None:
    m = re.search(r"\b([A-Z]{2,5}-[A-Z0-9-]+)\b", text, re.IGNORECASE)
    return m.group(1).upper() if m else None


def _extract_days(text: str) -> int | None:
    m = re.search(r"(\d{1,3})\s*(?:天|days?)", text, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _extract_model_size(text: str) -> str | None:
    m = re.search(r"\b(1|3|7|8|14|32)\s*B\b", text, re.IGNORECASE)
    return f"{m.group(1)}B" if m else None


class ReActAgent:
    """Safe bounded ReAct tool-calling agent over unified Nexus subsystems."""

    def __init__(
        self,
        db: NexusDB,
        knowledge: KnowledgeEngine,
        gateway: ModelGateway,
        agents: AgentStudio,
        *,
        cost_per_1k_tokens_usd: float = 0.0,
    ) -> None:
        self.db = db
        self.knowledge = knowledge
        self.gateway = gateway
        self.agents = agents
        self.cost_per_1k_tokens_usd = cost_per_1k_tokens_usd

    def _plan_actions(self, goal: str) -> list[tuple[str, str, dict[str, Any]]]:
        """Deterministically choose safe, relevant tools for the goal."""
        low = goal.lower()
        plan: list[tuple[str, str, dict[str, Any]]] = []

        sku = _extract_sku(goal)
        days = _extract_days(goal)
        msize = _extract_model_size(goal)

        if sku or any(k in low for k in ("价格", "库存", "多少钱", "键盘", "耳机", "扩展坞", "price", "stock")):
            plan.append(("需要先查询参数化商品库获取精确 SKU/库存/价格。", "product_lookup", {"query": sku or goal}))

        if any(k in low for k in ("退货", "退款", "保修", "售后", "无声", "故障", "坏", "refund", "warranty")):
            plan.append(
                (
                    "检测到售后与政策诉求，调用确定性资格判定状态机。",
                    "aftersales_check",
                    {
                        "days_since_delivery": days,
                        "has_quality_defect": any(k in low for k in ("无声", "故障", "坏", "失灵", "defect", "broken")),
                        "is_human_damage": any(
                            k in low.replace("非人为", "") for k in ("进水", "进液", "摔", "跌落", "人为", "liquid", "water")
                        ),
                    },
                )
            )

        if msize or any(k in low for k in ("显存", "vram", "qlora", "lora", "gpu")):
            plan.append(("需要核算 GPU 显存预算 (GiB)。", "vram_calc", {"model": msize or "7B", "method": "qlora_4bit"}))

        if any(k in low for k in ("sentinel", "雷达", "github", "hacker news", "日报")):
            plan.append(("检索 SQLite 中最新 Sentinel 雷达增量报告。", "sentinel_latest", {"limit": 3}))

        # Always ground knowledge/KG queries via RAG + KG lookup when relevant
        if not plan or any(k in low for k in ("政策", "cypher", "neo4j", "rag", "知识图谱", "退货", "保修", "pdf", "文档", "导出", "shipping", "invoice")):
            plan.append(("调用 Hybrid RAG 检索带引用的权威文档片段。", "rag_search", {"query": goal, "top_k": 3}))
            plan.append(("补充查询 SQLite 知识图谱关联实体三元组。", "kg_lookup", {"query": goal, "limit": 5}))

        return plan

    def _run_tool(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "rag_search":
            res = self.knowledge.query(str(args["query"]), top_k=int(args.get("top_k", 3)), include_kg=False)
            return {"citations": [{"citation": c["citation"], "snippet": c["snippet"], "score": c["score"]} for c in res["citations"]]}
        if tool == "kg_lookup":
            terms = re.findall(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,}", str(args["query"]))
            triples = self.db.list_triples(search_terms=terms[:6], limit=int(args.get("limit", 5)))
            return {"triples": [f"({t['subject']}) -[{t['predicate']}]-> ({t['object']})" for t in triples]}
        if tool == "product_lookup":
            sku = _extract_sku(str(args["query"]))
            items = [self.db.get_product_by_sku(sku)] if sku else self.db.search_products(keyword=str(args["query"]), limit=3)
            items = [it for it in items if it]
            return {"products": [{"sku": p["sku"], "name": p["name"], "price_cny": p["price_cny"], "stock": p["stock"]} for p in items]}
        if tool == "aftersales_check":
            return check_after_sales_eligibility(
                args.get("days_since_delivery"),
                has_quality_defect=bool(args.get("has_quality_defect", False)),
                is_human_damage=bool(args.get("is_human_damage", False)),
            )
        if tool == "vram_calc":
            br = estimate_training_vram(model=str(args.get("model", "7B")), method=str(args.get("method", "qlora_4bit")))
            return {"model": br.model_key, "method": br.method, "total_gb": br.total_gb, "recommended_gpu": br.recommended_gpu}
        if tool == "sentinel_latest":
            reps = self.db.list_sentinel_reports(limit=int(args.get("limit", 3)))
            return {"reports": [{"id": r["report_id"], "mode": r["source_mode"], "new": r["new_count"], "updated": r["updated_count"]} for r in reps]}
        raise ValueError(f"Unsupported ReAct tool: {tool}")

    def run(
        self,
        goal: str,
        *,
        max_steps: int = 5,
        token_budget: int = 1200,
    ) -> dict[str, Any]:
        safe_goal, _, _ = scrub_pii(goal.strip())
        if not safe_goal:
            raise ValueError("goal must not be empty")
        max_s = max(1, int(max_steps))
        budget = max(16, int(token_budget))

        plan = self._plan_actions(safe_goal)
        trace: list[dict[str, Any]] = []
        tokens_used = _est_tokens(safe_goal)
        status = "succeeded"
        observations_summary: list[str] = []

        for step_idx, (thought, tool_name, tool_args) in enumerate(plan, start=1):
            if step_idx > max_s:
                status = "max_steps_reached"
                trace.append({"step": step_idx, "thought": "达到 max_steps 上限，提前收束输出。", "action": "stop", "observation": {"reason": "max_steps_reached"}, "tokens_step": 0})
                break
            if tokens_used >= budget:
                status = "budget_exceeded"
                trace.append({"step": step_idx, "thought": "达到 token_budget 上限，终止后续工具调用。", "action": "stop", "observation": {"reason": "budget_exceeded"}, "tokens_step": 0})
                break

            raw_obs = self._run_tool(tool_name, tool_args)
            safe_obs_text, obs_redactions, _ = scrub_pii(json.dumps(raw_obs, ensure_ascii=False))
            safe_obs = json.loads(safe_obs_text)
            step_tok = _est_tokens(thought) + _est_tokens(safe_obs_text)
            tokens_used += step_tok
            trace.append(
                {
                    "step": step_idx,
                    "thought": thought,
                    "action": tool_name,
                    "arguments": tool_args,
                    "observation": safe_obs,
                    "pii_redactions": obs_redactions,
                    "tokens_step": step_tok,
                    "tokens_total": tokens_used,
                }
            )
            observations_summary.append(f"[{tool_name}] {safe_obs_text[:220]}")

        steps_used = sum(1 for t in trace if t["action"] != "stop")
        def _local_synthesis() -> str:
            header = f"已完成 {steps_used} 步受控 ReAct 推理（状态={status}，估算 Token={tokens_used}/{budget}）："
            return "\n".join([header, *observations_summary]) if observations_summary else header

        if tokens_used < budget:
            gw = self.gateway.complete(
                f"目标：{safe_goal}\n观察结果：\n" + "\n".join(observations_summary),
                system="基于脱敏工具观察给出简洁准确的最终答案。",
                component="react_agent",
                action="final_answer",
                fallback_fn=_local_synthesis,
            )
            final_answer = gw.text
            tokens_used += min(max(1, budget - tokens_used), _est_tokens(final_answer))
        else:
            final_answer = _local_synthesis()

        rate = self.cost_per_1k_tokens_usd if self.gateway.default_provider != "local_deterministic" else 0.0
        cost = round((tokens_used / 1000.0) * rate, 6)
        return self.db.save_react_run(
            goal=safe_goal,
            status=status,
            steps_used=steps_used,
            max_steps=max_s,
            tokens_used=tokens_used,
            token_budget=budget,
            estimated_cost_usd=cost,
            final_answer=final_answer,
            trace=trace,
        )
