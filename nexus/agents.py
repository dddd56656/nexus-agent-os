"""Multi-Agent Workspace & GitHub/HN Sentinel Radar wired to NexusDB + KnowledgeEngine + ModelGateway.

Agents included:
- `knowledge_qa`: Hybrid RAG + KG citation Q&A via ModelGateway
- `ecommerce_presales`: Strictly parameterized SQLite product catalog lookup (SQLi-safe)
- `ecommerce_aftersales`: Policy RAG citations + eligibility state checker + MiniCPM-V hook
- `english_tutor`: Scenario coaching + rule-based ESL grammar diff + SM-2-lite `vocab_book`
- `slide_planner`: Topic/RAG notes -> Markdown + single-file zero-CDN HTML presentation
- `sentinel_radar`: Offline replay (wave1/wave2) or live GitHub/HN fetch -> incremental SQLite diff -> PII-guarded brief -> `.eml` dry-run or TLS SMTP
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import smtplib
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Any, Callable

from .db import NexusDB, utc_now_iso
from .gateway import ModelGateway
from .knowledge import KnowledgeEngine

# ======================================================================
# E-commerce Pre-sales & After-sales Agents
# ======================================================================

_CATEGORY_KEYWORDS: dict[str, str] = {
    "键盘": "keyboard", "keyboard": "keyboard",
    "耳机": "audio", "音箱": "audio", "audio": "audio", "headphone": "audio", "speaker": "audio",
    "扩展坞": "accessory", "dock": "accessory", "支架": "accessory", "stand": "accessory",
    "挂灯": "lighting", "灯": "lighting", "lamp": "lighting", "light": "lighting",
    "充电": "power", "氮化镓": "power", "charger": "power",
}

VLMDescriptorFn = Callable[[str], dict[str, Any]]


def default_vlm_descriptor(image_ref: str) -> dict[str, Any]:
    """Deterministic local stub simulating MiniCPM-V visual defect pre-screening."""
    lower = image_ref.lower()
    if any(k in lower for k in ("water", "liquid", "wet", "进水", "进液")):
        return {
            "backend": "minicpm-v-stub",
            "image_ref": image_ref,
            "summary": "疑似液渍或防潮试纸变色痕迹，建议人工重点核查是否属于进液人为损坏。",
            "suspected_human_damage": True,
            "confidence": 0.72,
        }
    if any(k in lower for k in ("crack", "drop", "dent", "碎", "跌落", "划痕")):
        return {
            "backend": "minicpm-v-stub",
            "image_ref": image_ref,
            "summary": "检测到壳体边角疑似外力磕碰/开裂痕迹，建议结合 SN 码与签收时效复核。",
            "suspected_human_damage": True,
            "confidence": 0.76,
        }
    return {
        "backend": "minicpm-v-stub",
        "image_ref": image_ref,
        "summary": "未发现明显外力摔痕或进液痕迹，倾向非人为外观状态，请以售后检测中心复核为准。",
        "suspected_human_damage": False,
        "confidence": 0.68,
    }


def check_after_sales_eligibility(
    days_since_delivery: int | None,
    *,
    has_quality_defect: bool = False,
    is_human_damage: bool = False,
    is_sealed_hygiene_opened: bool = False,
    packaging_intact: bool = True,
    has_order_and_sn: bool = True,
    warranty_months: int = 12,
) -> dict[str, Any]:
    if not has_order_and_sn:
        return {
            "eligible": False, "action": "manual_verification",
            "reason_zh": "无法核验有效订单号或 SN 序列号，请补充凭证后再进入售后流程。",
            "shipping_payer": "pending", "restocking_fee_cap_pct": 0.0,
        }
    if is_human_damage:
        return {
            "eligible": False, "action": "paid_repair",
            "reason_zh": "属于人为损坏（如进液、跌落变形、私自拆修），不符合免费退换/保修条件，可提供付费维修报价。",
            "shipping_payer": "customer", "restocking_fee_cap_pct": 0.0,
        }
    if days_since_delivery is None:
        return {
            "eligible": True, "action": "policy_guidance",
            "reason_zh": "未提供签收天数，以下基于 7 天无理由 / 15 天质量问题 / 三包质保政策给出指引。",
            "shipping_payer": "depends_on_reason", "restocking_fee_cap_pct": 0.0,
        }
    days = max(0, int(days_since_delivery))
    if has_quality_defect:
        if days <= 15:
            return {
                "eligible": True, "action": "free_exchange_or_refund",
                "reason_zh": f"签收 {days} 天内非人为性能故障，符合 15 天质量问题退换政策，可免费换新或全额退款。",
                "shipping_payer": "merchant", "restocking_fee_cap_pct": 0.0,
            }
        if days <= warranty_months * 30:
            return {
                "eligible": True, "action": "warranty_repair",
                "reason_zh": f"已过 15 天退换期，仍在 {warranty_months} 个月质保期内，可享受免费寄修或以换代修。",
                "shipping_payer": "merchant", "restocking_fee_cap_pct": 0.0,
            }
        return {
            "eligible": False, "action": "paid_repair",
            "reason_zh": f"已超出 {warranty_months} 个月质保期限，可申请付费检测维修。",
            "shipping_payer": "customer", "restocking_fee_cap_pct": 0.0,
        }
    if days > 7:
        return {
            "eligible": False, "action": "reject_no_reason",
            "reason_zh": f"已签收 {days} 天且无性能故障，超过 7 天无理由退货期限。",
            "shipping_payer": "customer", "restocking_fee_cap_pct": 0.0,
        }
    if is_sealed_hygiene_opened:
        return {
            "eligible": False, "action": "reject_hygiene_opened",
            "reason_zh": "入耳式耳机等贴身卫生密封品类已拆封激活且无质量问题，不支持 7 天无理由退货。",
            "shipping_payer": "customer", "restocking_fee_cap_pct": 0.0,
        }
    fee_cap = 0.0 if packaging_intact else 5.0
    reason = (
        f"签收 {days} 天内完好未损，符合 7 天无理由全额退货条件。"
        if packaging_intact
        else f"签收 {days} 天内无质量问题但原包装不完整，经确认后可扣除最高 5% 必要包装损耗。"
    )
    return {
        "eligible": True, "action": "no_reason_refund",
        "reason_zh": reason, "shipping_payer": "insurance_or_customer",
        "restocking_fee_cap_pct": fee_cap,
    }


# ======================================================================
# English Tutor (ESL Grammar Diff + SM-2-lite VocabBook on NexusDB)
# ======================================================================

_COMMON_STOP = frozenset({
    "about", "after", "again", "already", "always", "because", "before", "being",
    "better", "between", "could", "during", "every", "first", "going", "great",
    "having", "hello", "other", "people", "really", "right", "should", "since",
    "still", "thank", "thanks", "their", "there", "these", "thing", "think",
    "those", "today", "tomorrow", "where", "which", "while", "would", "yesterday",
})

_BUILTIN_GLOSS: dict[str, str] = {
    "bottleneck": "瓶颈，制约效率的关键环节",
    "trade-off": "权衡取舍",
    "refactor": "重构代码/结构",
    "latency": "延迟，响应耗时",
    "throughput": "吞吐量",
    "scalability": "可扩展性",
    "resilient": "有弹性的，具备容错恢复能力",
    "idempotent": "幂等的（重复执行结果一致）",
    "observability": "可观测性（日志/指标/链路）",
    "blocker": "阻塞项",
    "sprint": "敏捷迭代周期",
    "deployment": "部署上线",
    "retrieval": "检索",
    "architecture": "架构",
    "consistent": "一致的/持续的",
    "debugging": "调试排查",
    "pipeline": "流水线",
    "quantifiable": "可量化的",
}

_GRAMMAR_RULES: list[tuple[re.Pattern[str], str, str, str]] = [
    (re.compile(r"\bmore better\b", re.IGNORECASE), "better", "形容词比较级不可叠加，去掉多余的 more。", "grammar"),
    (re.compile(r"\bI am agree\b", re.IGNORECASE), "I agree", "agree 是动词，直接说 I agree，无需加 am。", "grammar"),
    (re.compile(r"\bdiscuss about\b", re.IGNORECASE), "discuss", "discuss 为及物动词，直接接宾语，不加 about。", "collocation"),
    (re.compile(r"\breturn back\b", re.IGNORECASE), "return", "return 已包含“返回”含义，避免重复。", "conciseness"),
    (re.compile(r"\bvery like\b", re.IGNORECASE), "really like", "very 不能修饰动词 like，应改用 really like。", "collocation"),
    (re.compile(r"\bopen the light\b", re.IGNORECASE), "turn on the light", "电器开关用 turn on / turn off。", "chinglish"),
    (re.compile(r"\blearn knowledge\b", re.IGNORECASE), "gain knowledge", "地道搭配为 gain / acquire knowledge。", "chinglish"),
    (re.compile(r"\bin the internet\b", re.IGNORECASE), "on the internet", "表示“在网上”固定使用介词 on。", "preposition"),
    (re.compile(r"\byesterday I go\b", re.IGNORECASE), "yesterday I went", "yesterday 提示过去时，go 改为 went。", "tense"),
    (re.compile(r"\bsuggest me to\b", re.IGNORECASE), "suggest that I", "英语中一般说 suggest that I ... 或 advise me to ...。", "grammar"),
    (re.compile(r"\b(he|she|it)\s+don't\b", re.IGNORECASE), r"\1 doesn't", "第三人称单数搭配 doesn't。", "agreement"),
    (re.compile(r"\b(he|she)\s+go\b", re.IGNORECASE), r"\1 goes", "第三人称单数一般现在时加 -es。", "agreement"),
    (re.compile(r"(?<![A-Za-z])i(?![A-Za-z])"), "I", "第一人称代词 I 始终大写。", "mechanics"),
]


def analyze_grammar(text: str) -> dict[str, Any]:
    corrected = text.strip()
    issues: list[dict[str, str]] = []
    for pat, repl, reason_zh, category in _GRAMMAR_RULES:
        m = pat.search(corrected)
        if not m:
            continue
        orig = m.group(0)
        sugg = pat.sub(repl, orig)
        if orig == sugg:
            continue
        corrected = pat.sub(repl, corrected)
        issues.append({"original": orig, "suggestion": sugg, "reason_zh": reason_zh, "category": category})
    if corrected and corrected[0].islower():
        fixed = corrected[0].upper() + corrected[1:]
        issues.append(
            {
                "original": corrected.split()[0],
                "suggestion": fixed.split()[0],
                "reason_zh": "句首单词首字母建议大写。",
                "category": "mechanics",
            }
        )
        corrected = fixed
    import difflib

    diff = "\n".join(
        difflib.unified_diff(
            text.strip().splitlines(), corrected.splitlines(),
            fromfile="original", tofile="improved", lineterm="",
        )
    )
    return {
        "original": text.strip(),
        "corrected": corrected,
        "has_changes": corrected != text.strip(),
        "issues": issues,
        "diff": diff,
    }


# ======================================================================
# Slide Deck Planner (Markdown + single-file zero-CDN HTML presentation)
# ======================================================================


@dataclass
class Slide:
    title: str
    bullets: list[str] = field(default_factory=list)
    notes: str = ""
    layout: str = "content"


@dataclass
class SlideDeck:
    topic: str
    subtitle: str
    author: str
    slides: list[Slide]

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "subtitle": self.subtitle,
            "author": self.author,
            "slide_count": len(self.slides),
            "slides": [
                {"title": s.title, "bullets": s.bullets, "notes": s.notes, "layout": s.layout}
                for s in self.slides
            ],
        }


def build_slide_deck(
    topic: str,
    notes: str = "",
    *,
    audience: str = "研发与业务团队",
    author: str = "Nexus Agent OS",
    gateway: ModelGateway | None = None,
) -> dict[str, Any]:
    clean_topic = topic.strip() or "Nexus Agent OS 专题汇报"
    subtitle = f"面向 {audience} 的结构化演示大纲"
    sections: list[tuple[str, list[str]]] = []
    cur_t = ""
    cur_pts: list[str] = []
    for raw in (notes or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        hm = re.match(r"^#{1,3}\s+(.+)$", line)
        if hm:
            if cur_t or cur_pts:
                sections.append((cur_t or "核心要点", cur_pts))
            cur_t = hm.group(1).strip()
            cur_pts = []
            continue
        bm = re.match(r"^(?:[-*•]|\d+[.)、])\s+(.+)$", line)
        cur_pts.append(bm.group(1).strip() if bm else line)
    if cur_t or cur_pts:
        sections.append((cur_t or "核心要点", cur_pts))
    if not sections:
        sections = [
            ("背景与核心问题", ["明确业务痛点与统一平台目标", "界定受众与单机/分布式边界"]),
            ("五合一架构方案", ["统一 SQLite 状态库 + 中央 PII 脱敏网关", "文档→Diff→KG→RAG 与 DAG 工作流联动"]),
            ("验证与下一步", ["汇总端到端实测指标", "确认多服务与 GPU 扩展里程碑"]),
        ]

    content_slides: list[Slide] = []
    for idx, (sec_t, pts) in enumerate(sections, 1):
        for part in range(0, len(pts), 4):
            grp = pts[part : part + 4]
            total_parts = (len(pts) + 3) // 4
            stitle = sec_t if total_parts == 1 else f"{sec_t}（{part // 4 + 1}/{total_parts}）"
            content_slides.append(
                Slide(title=stitle, bullets=grp, notes=f"第 {idx} 节提示：结合实测数据阐述「{sec_t}」。")
            )

    slides = [
        Slide(title=clean_topic, bullets=[subtitle, f"主讲：{author}"], notes=f"开场点题：{clean_topic}", layout="cover"),
        Slide(title="目录与议程", bullets=[s.title for s in content_slides[:6]], notes="预览演示结构", layout="agenda"),
        *content_slides,
        Slide(
            title="总结与行动项",
            bullets=["以统一 SQLite 与强制脱敏网关保障可控落地", "关键结论均附带来源引用与审计追踪", "Q&A 与下一步扩展路线"],
            notes="重申关键指标与行动项",
            layout="summary",
        ),
    ]
    if gateway is not None and gateway.default_provider != "local_deterministic":
        res = gateway.complete(
            f"用不超过 40 字写开场备注：主题={clean_topic}，章节={[s.title for s in content_slides[:5]]}",
            component="slide_planner",
            action="cover_note",
        )
        slides[0].notes = res.text

    deck = SlideDeck(topic=clean_topic, subtitle=subtitle, author=author, slides=slides)
    return {
        **deck.to_dict(),
        "markdown": slide_deck_to_markdown(deck),
        "html": slide_deck_to_html(deck),
    }


def slide_deck_to_markdown(deck: SlideDeck) -> str:
    parts = [f"# {deck.topic}\n\n> {deck.subtitle} · 主讲：{deck.author}"]
    for i, s in enumerate(deck.slides, 1):
        lines = [f"## {i}. {s.title}", *[f"- {b}" for b in s.bullets]]
        if s.notes:
            lines.append(f"\n<!-- Speaker Notes: {s.notes} -->")
        parts.append("\n".join(lines))
    return "\n\n---\n\n".join(parts) + "\n"


def slide_deck_to_html(deck: SlideDeck) -> str:
    total = len(deck.slides)
    blocks: list[str] = []
    for i, s in enumerate(deck.slides, 1):
        st = html.escape(s.title)
        sn = html.escape(s.notes)
        lis = "\n".join(f"<li>{html.escape(b)}</li>" for b in s.bullets)
        cls = f"slide slide-{html.escape(s.layout)}" + (" active" if i == 1 else "")
        if s.layout == "cover":
            inner = f'<p class="eyebrow">NEXUS AGENT OS DECK · {total} SLIDES</p><h1>{st}</h1><ul class="meta">{lis}</ul>'
        else:
            inner = f'<header><span class="badge">{i:02d}/{total:02d}</span><h2>{st}</h2></header><ul class="bullets">{lis}</ul>'
        blocks.append(f'<section class="{cls}"><div>{inner}</div><aside class="notes"><strong>备注：</strong>{sn}</aside></section>')
    title_esc = html.escape(deck.topic)
    joined = "\n".join(blocks)
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title_esc}</title><style>
*{{box-sizing:border-box}}body{{margin:0;font-family:"Microsoft YaHei","PingFang SC",system-ui,sans-serif;background:#0b1120;color:#0f172a;min-height:100vh;display:flex;flex-direction:column}}
main{{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}}
.slide{{display:none;width:min(1020px,100%);aspect-ratio:16/9;background:#fff;border-radius:14px;padding:48px 60px;flex-direction:column;justify-content:space-between;box-shadow:0 24px 64px rgba(0,0,0,.4)}}
.slide.active{{display:flex}}.slide-cover{{background:linear-gradient(135deg,#0f172a,#1e3a8a);color:#f8fafc}}
.eyebrow{{letter-spacing:.14em;font-size:12px;color:#93c5fd;margin:0 0 16px}}.slide-cover h1{{font-size:clamp(30px,4vw,48px);margin:0 0 20px}}
.meta{{list-style:none;padding:0;color:#cbd5e1;font-size:18px;line-height:1.8}}
.badge{{display:inline-block;background:#dbeafe;color:#1d4ed8;font-weight:700;font-size:12px;padding:4px 10px;border-radius:999px;margin-bottom:10px}}
h2{{font-size:clamp(24px,3vw,34px);margin:0 0 18px;padding-bottom:10px;border-bottom:2px solid #e2e8f0}}
.bullets{{font-size:clamp(16px,1.9vw,21px);line-height:1.7;color:#1e293b;padding-left:24px}}.bullets li{{margin-bottom:8px}}
.notes{{display:none;padding:10px 14px;border-radius:8px;background:#f1f5f9;color:#475569;font-size:13px}}body.show-notes .notes{{display:block}}
footer{{display:flex;justify-content:space-between;align-items:center;padding:10px 22px;background:#0f172a;color:#cbd5e1;font-size:13px;border-top:1px solid #1e293b}}
button{{background:#1e293b;color:#fff;border:1px solid #475569;border-radius:6px;padding:5px 12px;cursor:pointer;margin-left:6px}}
@media print{{body{{background:#fff}}main{{display:block;padding:0}}.slide{{display:flex!important;width:100%;height:100vh;border-radius:0;box-shadow:none;page-break-after:always}}footer{{display:none!important}}}}
</style></head><body><main>{joined}</main>
<footer><span id="c">1 / {total} · ←/→ 翻页 · N 备注 · P 打印</span><div><button onclick="go(-1)">上一页</button><button onclick="go(1)">下一页</button><button onclick="document.body.classList.toggle('show-notes')">备注</button><button onclick="window.print()">打印 PDF</button></div></footer>
<script>const S=[...document.querySelectorAll('.slide')];let i=0;const R=()=>{{S.forEach((e,k)=>e.classList.toggle('active',k===i));c.textContent=`${{i+1}} / ${{S.length}} · ←/→ 翻页 · N 备注 · P 打印`}};const go=d=>{{i=Math.max(0,Math.min(S.length-1,i+d));R()}};document.addEventListener('keydown',e=>{{if(e.key==='ArrowRight'||e.key===' ')go(1);if(e.key==='ArrowLeft')go(-1);if(e.key.toLowerCase()==='n')document.body.classList.toggle('show-notes');if(e.key.toLowerCase()==='p')window.print()}});R();</script></body></html>"""


# ======================================================================
# Sentinel Radar (GitHub + HN Offline/Live Fetcher + Incremental Diff + Mail)
# ======================================================================


def _fp(data: dict[str, Any]) -> str:
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def render_eml_message(
    subject: str,
    markdown_body: str,
    *,
    sender: str = "nexus-sentinel@example.local",
    recipients: tuple[str, ...] = ("ops@example.local",),
    attachment_path: Path | None = None,
) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg["Date"] = formatdate(localtime=False)
    msg["Message-ID"] = make_msgid(domain="nexus-agent-os.local")
    msg["X-Mailer"] = "nexus-agent-os/1.0"
    msg.set_content(markdown_body, subtype="plain", charset="utf-8")
    escaped = html.escape(markdown_body)
    msg.add_alternative(
        f"<!doctype html><html><body style='font-family:Microsoft YaHei,system-ui,sans-serif;max-width:820px;margin:0 auto;padding:16px'>"
        f"<pre style='white-space:pre-wrap;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:16px'>{escaped}</pre></body></html>",
        subtype="html",
        charset="utf-8",
    )
    if attachment_path and attachment_path.is_file():
        msg.add_attachment(attachment_path.read_bytes(), maintype="text", subtype="markdown", filename=attachment_path.name)
    return msg


def deliver_email(
    subject: str,
    markdown_body: str,
    *,
    eml_path: str | Path | None = None,
    dry_run: bool = True,
    send_real: bool = False,
    smtp_host: str = "",
    smtp_port: int = 465,
    smtp_user: str = "",
    smtp_password: str = "",
    sender: str = "nexus-sentinel@example.local",
    recipients: tuple[str, ...] = ("ops@example.local",),
    attachment_path: Path | None = None,
) -> dict[str, Any]:
    msg = render_eml_message(subject, markdown_body, sender=sender, recipients=recipients, attachment_path=attachment_path)
    if dry_run or not send_real:
        if eml_path is None:
            return {"mode": "skipped", "status": "dry-run skipped (no eml_path)", "eml_path": ""}
        target = Path(eml_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(msg.as_bytes())
        return {"mode": "dry_run", "status": f"dry-run saved {target.name}", "eml_path": str(target)}
    host = smtp_host or os.getenv("SMTP_HOST", "")
    user = smtp_user or os.getenv("SMTP_USERNAME", "")
    pw = smtp_password or os.getenv("SMTP_PASSWORD", "")
    if not host:
        raise ValueError("SMTP_HOST required when send_real=True and dry_run=False")
    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL(host, smtp_port, timeout=20.0, context=ctx) as server:
        if user:
            server.login(user, pw)
        server.send_message(msg)
    return {"mode": "sent", "status": f"sent via {host}:{smtp_port}", "eml_path": ""}


class SentinelService:
    """Incremental GitHub + HN intelligence radar persisting directly to NexusDB."""

    def __init__(
        self,
        db: NexusDB,
        gateway: ModelGateway,
        data_dir: str | Path,
        *,
        output_dir: str | Path | None = None,
    ) -> None:
        self.db = db
        self.gateway = gateway
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir) if output_dir else self.data_dir.parent / ".nexus_out" / "sentinel"

    def _load_subscriptions(self) -> dict[str, Any]:
        sub_path = self.data_dir / "sentinel" / "subscriptions.example.json"
        if sub_path.is_file():
            return json.loads(sub_path.read_text(encoding="utf-8"))
        return {"github": {"repos": []}, "hacker_news": {"enabled": True, "keywords": ["agent", "llm", "python"], "min_score": 50, "max_stories": 10}}

    def _fetch_offline(self, wave: int = 1) -> dict[str, Any]:
        base = self.data_dir / "sentinel" / "fixtures"
        fx_dir = (base / "updates_wave2") if wave == 2 else base
        repos = json.loads((fx_dir / "github_repos.json").read_text(encoding="utf-8"))
        issues = json.loads((fx_dir / "github_issues_prs.json").read_text(encoding="utf-8"))
        releases = json.loads((fx_dir / "github_releases.json").read_text(encoding="utf-8"))
        hn = json.loads((fx_dir / "hackernews_stories.json").read_text(encoding="utf-8"))
        subs = self._load_subscriptions()
        kws = [k.lower() for k in subs.get("hacker_news", {}).get("keywords", [])]
        min_score = int(subs.get("hacker_news", {}).get("min_score", 0))
        filtered_hn = [
            s for s in hn
            if not s.get("dead") and not s.get("deleted")
            and int(s.get("score", 0)) >= min_score
            and (not kws or any(k in str(s.get("title", "")).lower() for k in kws))
        ]
        return {
            "source_mode": f"offline_wave{wave}",
            "repos": repos,
            "issues_prs": issues,
            "releases": releases,
            "hn_stories": filtered_hn,
            "warnings": [],
        }

    def _fetch_live(self, github_token: str | None = None) -> dict[str, Any]:
        subs = self._load_subscriptions()
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "nexus-agent-os/1.0"}
        tok = (github_token or os.getenv("GITHUB_TOKEN", "")).strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"

        def _get(url: str) -> Any:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        repos, issues, releases, warnings = [], [], [], []
        for target in subs.get("github", {}).get("repos", [])[:5]:
            name = target["full_name"]
            try:
                repos.append(_get(f"https://api.github.com/repos/{name}"))
                raw_issues = _get(f"https://api.github.com/repos/{name}/issues?state=all&per_page=5")
                for it in raw_issues:
                    it["repo"] = name
                    issues.append(it)
                raw_rels = _get(f"https://api.github.com/repos/{name}/releases?per_page=3")
                for rel in raw_rels:
                    rel["repo"] = name
                    releases.append(rel)
            except Exception as exc:
                warnings.append(f"{name}: {exc}")

        hn_stories = []
        try:
            ids = _get("https://hacker-news.firebaseio.com/v0/topstories.json")[:20]
            kws = [k.lower() for k in subs.get("hacker_news", {}).get("keywords", [])]
            for sid in ids:
                try:
                    raw = _get(f"https://hacker-news.firebaseio.com/v0/item/{int(sid)}.json")
                    if raw and raw.get("type") == "story" and raw.get("title"):
                        if not kws or any(k in raw["title"].lower() for k in kws):
                            hn_stories.append(raw)
                except Exception:
                    continue
        except Exception as exc:
            warnings.append(f"HN: {exc}")

        return {
            "source_mode": "live",
            "repos": repos,
            "issues_prs": issues,
            "releases": releases,
            "hn_stories": hn_stories,
            "warnings": warnings,
        }

    def run_cycle(
        self,
        *,
        mode: str = "offline",
        wave: int = 1,
        send_real: bool = False,
        eml_path: str | Path | None = None,
    ) -> dict[str, Any]:
        started = utc_now_iso()
        bundle = self._fetch_live() if mode == "live" else self._fetch_offline(wave=wave)
        report_id = self.db.create_sentinel_report(bundle["source_mode"], started)

        repo_deltas: list[dict[str, Any]] = []
        for repo in bundle["repos"]:
            full_name = str(repo["full_name"])
            prev = self.db.get_sentinel_repo_snapshot(full_name)
            stars = int(repo.get("stargazers_count", 0))
            forks = int(repo.get("forks_count", 0))
            prev_stars = int(prev["stargazers_count"]) if prev else None
            prev_forks = int(prev["forks_count"]) if prev else None
            repo_deltas.append(
                {
                    "full_name": full_name,
                    "stars": stars,
                    "stars_delta": 0 if prev_stars is None else (stars - prev_stars),
                    "forks": forks,
                    "forks_delta": 0 if prev_forks is None else (forks - prev_forks),
                }
            )
            self.db.upsert_sentinel_repo_snapshot(repo, started)

        new_items: list[dict[str, Any]] = []
        updated_items: list[dict[str, Any]] = []
        unchanged = 0

        def _process(etype: str, ekey: str, repo_name: str, title: str, fp_payload: dict[str, Any], raw: dict[str, Any]) -> None:
            nonlocal unchanged
            digest = _fp(fp_payload)
            existing = self.db.get_sentinel_item(etype, ekey)
            if existing is None:
                new_items.append({"type": etype, "key": ekey, "repo": repo_name, "title": title})
            elif existing["fingerprint"] != digest:
                updated_items.append({"type": etype, "key": ekey, "repo": repo_name, "title": title})
            else:
                unchanged += 1
            self.db.upsert_sentinel_item(
                entity_type=etype, entity_key=ekey, repo=repo_name,
                fingerprint=digest, title=title, payload=raw, seen_at=started, report_id=report_id,
            )

        for it in bundle["issues_prs"]:
            kind = "pr" if ("pull_request" in it and it["pull_request"] is not None) else "issue"
            repo_name = str(it.get("repo", ""))
            ekey = f"{repo_name}#{it['number']}"
            _process(
                kind, ekey, repo_name, str(it.get("title", "")),
                {"title": it.get("title"), "state": it.get("state"), "comments": it.get("comments"), "updated_at": it.get("updated_at")},
                it,
            )

        for rel in bundle["releases"]:
            if rel.get("draft"):
                continue
            repo_name = str(rel.get("repo", ""))
            ekey = f"{repo_name}@{rel.get('tag_name', '')}"
            _process(
                "release", ekey, repo_name, str(rel.get("name") or rel.get("tag_name", "")),
                {"tag": rel.get("tag_name"), "name": rel.get("name"), "published_at": rel.get("published_at")},
                rel,
            )

        for st in bundle["hn_stories"]:
            ekey = f"hn:{st['id']}"
            _process(
                "hn", ekey, "hacker_news", str(st.get("title", "")),
                {"title": st.get("title"), "url": st.get("url"), "author": st.get("by")},
                st,
            )

        signal_lines = [f"- [{x['type'].upper()}] {x['key']}: {x['title']}" for x in (new_items + updated_items)[:8]]
        prompt = "生成开源与 AI 工程每日 Sentinel 简报，提炼关键变更：\n" + ("\n".join(signal_lines) if signal_lines else "本轮无新增或更新条目（增量去重生效）。")
        gw = self.gateway.complete(prompt, component="sentinel_radar", action=f"brief:{bundle['source_mode']}")

        md_lines = [
            f"# Nexus Sentinel 雷达简报 #{report_id}（{bundle['source_mode']}）",
            "",
            f"- 时间：`{started}` · 新增：`{len(new_items)}` · 更新：`{len(updated_items)}` · 去重跳过：`{unchanged}`",
            f"- 摘要引擎：`{gw.provider}` (`{gw.model}`)",
            "",
            "## 智能摘要（经中央隐私网关脱敏）",
            gw.text,
            "",
        ]
        if repo_deltas:
            md_lines.append("## 仓库指标变化")
            for rd in repo_deltas:
                md_lines.append(f"- `{rd['full_name']}`: ★ {rd['stars']} ({rd['stars_delta']:+d}) | Fork {rd['forks']} ({rd['forks_delta']:+d})")
            md_lines.append("")
        if new_items:
            md_lines.append("## 新增条目")
            md_lines.extend(f"- [{it['type']}] `{it['key']}` {it['title']}" for it in new_items[:12])
            md_lines.append("")
        if updated_items:
            md_lines.append("## 更新条目")
            md_lines.extend(f"- [{it['type']}] `{it['key']}` {it['title']}" for it in updated_items[:12])
        md = "\n".join(md_lines) + "\n"

        out_eml = eml_path if eml_path is not None else (self.output_dir / f"sentinel_report_{report_id}.eml")
        mail = deliver_email(
            f"[Nexus Sentinel] #{report_id} +{len(new_items)} / ~{len(updated_items)}",
            md,
            eml_path=out_eml,
            dry_run=not send_real,
            send_real=send_real,
        )
        diff_data = {"new_items": new_items, "updated_items": updated_items, "warnings": bundle["warnings"]}
        self.db.finalize_sentinel_report(
            report_id,
            new_count=len(new_items),
            updated_count=len(updated_items),
            unchanged_count=unchanged,
            repo_deltas=repo_deltas,
            diff_data=diff_data,
            summary_markdown=md,
            summary_engine=f"{gw.provider}:{gw.model}",
            eml_path=mail["eml_path"],
            mail_status=mail["status"],
        )
        return {
            "report_id": report_id,
            "source_mode": bundle["source_mode"],
            "new_count": len(new_items),
            "updated_count": len(updated_items),
            "unchanged_count": unchanged,
            "repo_deltas": repo_deltas,
            "new_items": new_items,
            "updated_items": updated_items,
            "summary_markdown": md,
            "gateway": gw.to_dict(),
            "mail": mail,
        }


# ======================================================================
# Unified AgentStudio Facade
# ======================================================================


class AgentStudio:
    """Dispatches requests across all Nexus agents over shared DB, Knowledge, and Gateway."""

    def __init__(
        self,
        db: NexusDB,
        knowledge: KnowledgeEngine,
        gateway: ModelGateway,
        data_dir: str | Path,
        *,
        vlm_descriptor: VLMDescriptorFn | None = None,
    ) -> None:
        self.db = db
        self.knowledge = knowledge
        self.gateway = gateway
        self.data_dir = Path(data_dir)
        self.vlm_descriptor = vlm_descriptor or default_vlm_descriptor
        scen_path = self.data_dir / "scenarios.json"
        self.scenarios: dict[str, Any] = json.loads(scen_path.read_text(encoding="utf-8")) if scen_path.is_file() else {}
        self.ensure_seeded()

    def ensure_seeded(self) -> None:
        prod_path = self.data_dir / "products.json"
        if prod_path.is_file() and not self.db.search_products(limit=1):
            self.db.load_products_json(prod_path)
        pol_dir = self.data_dir / "policies"
        if pol_dir.is_dir() and self.knowledge.rag.stats()["chunk_count"] == 0:
            self.knowledge.seed_policies_dir(pol_dir)

    def list_scenarios(self) -> list[dict[str, Any]]:
        return [
            {
                "id": sid,
                "title": meta["title"],
                "title_zh": meta["title_zh"],
                "role": meta["role"],
                "opening": meta["opening"],
                "focus": meta["focus"],
            }
            for sid, meta in self.scenarios.items()
        ]

    def knowledge_qa(self, query: str, *, top_k: int = 4) -> dict[str, Any]:
        rag = self.knowledge.query(query, top_k=top_k, include_kg=True)
        citations = rag["citations"]
        triples = rag["kg_triples"]

        def _local() -> str:
            if not citations and not triples:
                return "知识库中暂无直接匹配内容，请先摄入文档或换用关键词检索。"
            lines = ["已检索知识库与知识图谱并给出引用："]
            for idx, h in enumerate(citations, 1):
                lines.append(f"{idx}. {h['snippet']} {h['citation']} (score={h['score']:.2f})")
            if triples:
                lines.append("\n关联知识图谱三元组：")
                for t in triples[:5]:
                    lines.append(f"- ({t['subject']}) —[{t['predicate']}]→ ({t['object']})")
            return "\n".join(lines)

        gw = self.gateway.complete(
            f"问题：{query}\n引用片段：{json.dumps(citations[:3], ensure_ascii=False)}\nKG三元组：{json.dumps(triples[:5], ensure_ascii=False)}",
            system="你是企业知识库问答助手，只能依据引用与三元组回答，并保留 [文件名 | 章节] 引用。",
            component="agent:knowledge_qa",
            action="answer",
            fallback_fn=_local,
        )
        return {
            "agent": "knowledge_qa",
            "answer": gw.text,
            "citations": citations,
            "kg_triples": triples,
            "gateway": gw.to_dict(),
        }

    def ecommerce_presales(self, query: str) -> dict[str, Any]:
        lower = query.lower()
        sku_match = re.search(r"\b([A-Z]{2,5}-[A-Z0-9-]+)\b", query, re.IGNORECASE)
        matched: list[dict[str, Any]] = []
        if sku_match:
            exact = self.db.get_product_by_sku(sku_match.group(1))
            if exact:
                matched = [exact]
        price_m = re.search(r"(?:不超过|低于|预算|under|below|<=?)\s*(\d+(?:\.\d+)?)\s*(?:元|cny)?", lower)
        max_price = float(price_m.group(1)) if price_m else None
        cat = next((c for kw, c in _CATEGORY_KEYWORDS.items() if kw in lower), None)
        if not matched:
            if cat or max_price is not None:
                matched = self.db.search_products(category=cat, max_price=max_price, limit=6)
            else:
                # Strictly bound LIKE parameter — completely immune to SQL injection!
                matched = self.db.search_products(keyword=query.strip(), limit=6)
        policy_hits = []
        if any(k in lower for k in ("发货", "物流", "顺丰", "包邮", "发票", "shipping", "invoice")):
            policy_hits = self.knowledge.query(query, top_k=2, metadata_filter={"category": "shipping"})["citations"]

        def _local() -> str:
            lines: list[str] = []
            if matched:
                lines.append(f"为您查询到 {len(matched)} 款匹配商品（参数化 SQLite 安全查询）：")
                for p in matched:
                    stock_lbl = f"现货 {p['stock']} 件" if p["in_stock"] else "暂时缺货"
                    lines.append(f"- **{p['name']}** (`{p['sku']}`) | ¥{p['price_cny']:.0f} | {stock_lbl} | 质保 {p['warranty_months']} 月")
            else:
                lines.append("暂未在商品库匹配到对应型号，可尝试输入 SKU（如 `KB-87-PRO`、`HD-ANC-3`）或品类（键盘/耳机/扩展坞/挂灯/充电器）。")
            if policy_hits:
                lines.append("\n物流/发票参考：")
                lines.extend(f"- {h['snippet']} {h['citation']}" for h in policy_hits)
            return "\n".join(lines)

        gw = self.gateway.complete(
            f"用户提问：{query}\n商品查询：{json.dumps(matched, ensure_ascii=False)}\n政策引用：{json.dumps(policy_hits, ensure_ascii=False)}",
            system="你是严谨的电商售前顾问，只能依据提供的商品库存与政策片段作答。",
            component="agent:ecommerce_presales",
            action="answer",
            fallback_fn=_local,
        )
        return {
            "agent": "ecommerce_presales",
            "answer": gw.text,
            "products": matched,
            "citations": policy_hits,
            "gateway": gw.to_dict(),
        }

    def ecommerce_aftersales(
        self,
        query: str,
        *,
        days_since_delivery: int | None = None,
        has_quality_defect: bool | None = None,
        is_human_damage: bool | None = None,
        is_sealed_hygiene_opened: bool = False,
        packaging_intact: bool = True,
        has_order_and_sn: bool = True,
        sku: str | None = None,
        image_ref: str | None = None,
    ) -> dict[str, Any]:
        lower = query.lower()
        defect = has_quality_defect if has_quality_defect is not None else any(
            k in lower
            for k in (
                "坏", "故障", "失灵", "不充电", "断连", "质量", "无声", "杂音",
                "异响", "黑屏", "不开机", "卡死", "defect", "broken", "silent",
            )
        )
        lower_no_neg = lower.replace("非人为", "").replace("不是人为", "").replace("无进水", "").replace("未进水", "")
        human = is_human_damage if is_human_damage is not None else any(
            k in lower_no_neg for k in ("进水", "进液", "摔", "跌落", "人为", "拆机", "liquid", "water", "drop")
        )
        vlm = None
        if image_ref:
            vlm = self.vlm_descriptor(image_ref)
            if vlm.get("suspected_human_damage") and is_human_damage is None:
                human = True
        warranty_months = 12
        if sku:
            prod = self.db.get_product_by_sku(sku)
            if prod:
                warranty_months = int(prod["warranty_months"])
                if prod.get("hygiene_sealed") and ("拆封" in query or "opened" in lower):
                    is_sealed_hygiene_opened = True
        elig = check_after_sales_eligibility(
            days_since_delivery,
            has_quality_defect=defect,
            is_human_damage=human,
            is_sealed_hygiene_opened=is_sealed_hygiene_opened,
            packaging_intact=packaging_intact,
            has_order_and_sn=has_order_and_sn,
            warranty_months=warranty_months,
        )
        rag = self.knowledge.query(query, top_k=3, metadata_filter={"category": ["returns", "warranty"]}, include_kg=True)
        if not rag["citations"]:
            rag = self.knowledge.query(query, top_k=3, include_kg=True)

        def _local() -> str:
            lines = [f"**资格判定（{elig['action']}）**：{elig['reason_zh']}", f"运费归属：{elig['shipping_payer']}"]
            if vlm:
                lines.append(f"\n**视觉预检（{vlm['backend']}）**：{vlm['summary']}")
            if rag["citations"]:
                lines.append("\n**引用政策依据**：")
                lines.extend(f"{i}. {h['snippet']} {h['citation']}" for i, h in enumerate(rag["citations"], 1))
            return "\n".join(lines)

        gw = self.gateway.complete(
            f"售后问题：{query}\n资格判定：{json.dumps(elig, ensure_ascii=False)}\n视觉预检：{json.dumps(vlm, ensure_ascii=False)}\n政策引用：{json.dumps(rag['citations'], ensure_ascii=False)}",
            system="你是电商售后顾问，必须保留 [文件名 | 章节] 政策引用，严禁超出政策承诺赔付。",
            component="agent:ecommerce_aftersales",
            action="triage",
            fallback_fn=_local,
        )
        return {
            "agent": "ecommerce_aftersales",
            "answer": gw.text,
            "eligibility": elig,
            "vlm_report": vlm,
            "citations": rag["citations"],
            "kg_triples": rag["kg_triples"],
            "gateway": gw.to_dict(),
        }

    def english_tutor(self, user_message: str, *, scenario_id: str = "interview") -> dict[str, Any]:
        if not user_message.strip():
            raise ValueError("user_message must not be empty")
        sid = scenario_id if scenario_id in self.scenarios else next(iter(self.scenarios), "daily")
        scenario = self.scenarios.get(sid, {"title": "Daily", "title_zh": "日常", "role": "coach", "sample_expressions": [], "follow_ups": []})
        feedback = analyze_grammar(user_message)
        saved_vocab: list[dict[str, Any]] = []
        lower_msg = user_message.lower()
        for expr in scenario.get("sample_expressions", []):
            if expr["phrase"].lower() in lower_msg:
                saved_vocab.append(self.db.add_vocab_word(expr["phrase"], expr["meaning"], expr["example"], sid))
        for tok in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", user_message):
            low = tok.lower()
            if low in _COMMON_STOP or len(low) < 6:
                continue
            if low in _BUILTIN_GLOSS or len(low) >= 8:
                if not any(v.get("word") == low for v in saved_vocab):
                    meaning = _BUILTIN_GLOSS.get(low, f"来自 {scenario['title_zh']} 场景的重点词汇")
                    saved_vocab.append(self.db.add_vocab_word(low, meaning, user_message.strip(), sid))
            if len(saved_vocab) >= 5:
                break

        sample_expr = (scenario.get("sample_expressions") or [{}])[0]
        follow_ups = scenario.get("follow_ups", [])
        follow_up = follow_ups[len(user_message) % len(follow_ups)] if follow_ups else "Could you elaborate on that?"

        def _local() -> str:
            praise = "Great point—your message is clear." if not feedback["has_changes"] else f'Good effort! More natural phrasing: "{feedback["corrected"]}"'
            tip = f' Try: "{sample_expr["phrase"]}" ({sample_expr["meaning"]}).' if sample_expr else ""
            return f"{praise}{tip} Next: {follow_up}"

        gw = self.gateway.complete(
            f"Scenario: {scenario['title']}\nLearner: {user_message}\nDraft: {feedback['corrected']}",
            system=f"You are an encouraging English mentor ({scenario['role']}).",
            component="agent:english_tutor",
            action="coach",
            fallback_fn=_local,
        )
        return {
            "agent": "english_tutor",
            "scenario": sid,
            "scenario_title": scenario["title_zh"],
            "answer": gw.text,
            "feedback": feedback,
            "saved_vocab": saved_vocab,
            "gateway": gw.to_dict(),
        }

    def slide_planner(self, topic: str, notes: str = "", *, audience: str = "研发与业务团队") -> dict[str, Any]:
        return build_slide_deck(topic, notes, audience=audience, gateway=self.gateway)

    def dispatch(self, agent: str, query: str, **kwargs: Any) -> dict[str, Any]:
        key = agent.strip().lower()
        if key == "knowledge_qa":
            return self.knowledge_qa(query, top_k=int(kwargs.get("top_k", 4)))
        if key == "ecommerce_presales":
            return self.ecommerce_presales(query)
        if key == "ecommerce_aftersales":
            return self.ecommerce_aftersales(
                query,
                days_since_delivery=kwargs.get("days_since_delivery"),
                has_quality_defect=kwargs.get("has_quality_defect"),
                is_human_damage=kwargs.get("is_human_damage"),
                is_sealed_hygiene_opened=bool(kwargs.get("is_sealed_hygiene_opened", False)),
                packaging_intact=bool(kwargs.get("packaging_intact", True)),
                has_order_and_sn=bool(kwargs.get("has_order_and_sn", True)),
                sku=kwargs.get("sku"),
                image_ref=kwargs.get("image_ref"),
            )
        if key == "english_tutor":
            return self.english_tutor(query, scenario_id=str(kwargs.get("scenario_id", "interview")))
        if key == "slide_planner":
            return self.slide_planner(query, notes=str(kwargs.get("notes", "")), audience=str(kwargs.get("audience", "研发与业务团队")))
        raise ValueError(f"Unknown agent '{agent}'")
