# Nexus Agent OS · 企业级自托管 AI 数字员工与文档智能平台

将 **文档智能解析与知识图谱**、**动态 DAG 工作流与 24h 数字员工**、**开源情报 Sentinel 雷达**、**多智能体 Hybrid RAG 工作台** 与 **隐私脱敏 LLM 路由/显存估算/评测网关** 五大能力真正融合成 **一个共享 WAL SQLite 数据库、一个强制脱敏网关、一套统一 CLI 与一个 5-Tab Zero-CDN Web 控制台** 的自托管旗舰平台。

> 核心运行时仅依赖 **Python 3.10+ 标准库 + `pypdf`**（用于电子 PDF 提取），在 Windows / Linux 单机开箱即跑，无需 Docker、Redis、Neo4j、Node.js 或 GPU 即可验证全链路跨模块协同。

## 为什么是“五合一融合”，而不是拼盘 Monorepo？

- **1 个共享 WAL SQLite 数据库（`nexus_state.db`）**：17 张业务表全部打通——文档摄入后自动建图并写入 BM25+TF-IDF 切片表；DAG 工作流节点直接调用知识库、多智能体、Sentinel 雷达和邮件投递；每次调用的脱敏统计、评测分数与长连接重连快照全部落盘可追溯。
- **1 个强制隐私脱敏模型网关（`nexus/gateway.py`）**：所有出站到 `ollama | openai_compat | deepseek | local_deterministic` 的请求无条件先经 `email / id_card / bank_card / phone` 脱敏，`audit_log` 仅保存脱敏预览。
- **3 条真实跨模块预置工作流（`workflows/`）**：
  1. `wf_doc_to_rag_brief.json`：摄入文档 v1/v2 → 清洗去模板与 Diff → 抽取双语 KG 并导出 JSONL/GraphML/Cypher → Hybrid RAG 联合检索 → PII 脱敏网关摘要 → 生成离线 HTML 演示文稿与 dry-run `.eml`。
  2. `wf_daily_sentinel_employee.json`：Sentinel 离线/实时采集 → SQLite 增量 Diff 去重 → 隐私网关生成研报 → `.eml` 归档与 HMAC-SHA256 飞书签名卡片预览。
  3. `wf_aftersales_triage.json`：飞书 HMAC-SHA256 签名事件（防重放 + 幂等）→ 瞬态抖动自动重试恢复 → RAG 政策引用 + KG 关联 + 售后状态机 + VLM hook → 脱敏回复与签名卡片。

## 系统架构图

```mermaid
flowchart TB
    UI["Zero-CDN 5-Tab Web 控制台 (nexus/static/index.html)"] --> API["ThreadingHTTPServer REST API (nexus/server.py)"]
    CLI["统一 CLI (python -m nexus.cli)"] --> OS["NexusOS Facade"]
    API --> OS

    subgraph CORE["核心融合层"]
        WF["DAG 编排器 + DigitalEmployee + TCP Collector (orchestrator.py)"]
        AG["多智能体工作台 + Sentinel 雷达 (agents.py)"]
        KN["文档清洗 → Diff → KG → Hybrid RAG (knowledge.py)"]
        GW["强制 PII 脱敏网关 + VRAM + Eval (gateway.py)"]
        DB[("单一 WAL SQLite: nexus_state.db (17 Tables)")]
    end

    OS --> WF & AG & KN & GW & DB
    WF -->|"doc_ingest / kg_extract / rag_query"| KN
    WF -->|"agent_ask / slide_export / sentinel_fetch"| AG
    WF -->|"gateway_llm"| GW
    AG --> KN & GW & DB
    KN --> GW & DB
    GW --> DB

    subgraph EXT["可选扩展与部署蓝图"]
        RS["Rust PyO3 加速 (extensions/rust_ext/)"]
        GPU["Unsloth QLoRA 微调 (extensions/gpu_finetune/)"]
        DK["Docker Compose: Redis / Celery / Neo4j / Ollama (deploy/)"]
    end

    WF -.-> RS
    GW -.-> GPU
    OS -.-> DK
```

## 快速开始

```powershell
# 1. 运行全链路跨模块演示（串联全部 5 大域与 3 条工作流）
PYTHONDONTWRITEBYTECODE=1 python -m nexus.cli demo

# 2. 启动 5-Tab 离线 Web 控制台
python -m nexus.cli serve --host 127.0.0.1 --port 8780
# 浏览器访问 http://127.0.0.1:8780

# 3. 运行集成测试套件
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p "test_*.py" -v
```

## 5-Tab 控制台一览

1. **总览与 DAG 工作流**：交互式 SVG 拓扑图、实时步骤状态高亮、死信队列（DLQ）、飞书 HMAC-SHA256 签名与重复重放幂等模拟器。
2. **文档、Diff 与知识图谱**：一键摄入样例 PDF（OCR 回退）/ v1 / v2、彩色 Unified Diff、可点击 SVG 知识图谱浏览器、JSONL / GraphML / Cypher 导出、BM25+TF-IDF + KG 联合检索。
3. **多智能体工作台**：知识库 RAG+KG 问答、电商售前（SQLite 参数化防注入）、电商售后（政策引用 + 资格状态机 + MiniCPM-V hook）、英语私教（语法 Diff + SM-2-lite 生词本）、PPT 大纲与单文件 HTML 演示文稿预览。
4. **Sentinel 雷达与长连接**：Wave 1 基线 / 重复去重 / Wave 2 增量对比简报、`.eml` dry-run 归档、`Med-Claw` 风格 TCP Flaky 断线重连实时演示。
5. **隐私脱敏、显存与评测**：PII 实时脱敏（含可逆占位符）、网关调用审计表（零明文 PII 落盘）、1B–32B 显存对比 SVG 柱状图、EM / Token F1 / ROUGE-L / JSON Schema / Safety 离线评测 Harness。

## 诚实的运行边界说明

| 能力 | 单机默认模式（已在本机实测） | 生产/硬件扩展模式（保留接口与蓝图） |
| --- | --- | --- |
| 存储与检索 | 单一 WAL SQLite + 内存/持久化 Hybrid RAG | `deploy/docker-compose.yml`（Neo4j 5 + Redis + Celery） |
| 模型推理 | `local_deterministic` 确定性离线响应 | `ollama` / `openai_compat` / `deepseek` 经强制脱敏网关接入 |
| PDF OCR / 视觉 | `pypdf` 电子页直提 + 低文本检测 + `MockOCRAdapter` / VLM stub | `Tesseract` / `PaddleOCR` / `MiniCPM-V` HTTP 接口 |
| 邮件 / 飞书 | RFC-5322 `.eml` dry-run + 飞书卡片签名预览 | 配置 `SMTP_*` 真发信与 `deploy/feishu_openclaw_adapter.py` |
| Rust 加速 | Python stdlib Kahn 拓扑排序 | `extensions/rust_ext/`（PyO3，本机已通过 `cargo check --offline`） |
| GPU 微调 | 1B–32B 第一性原理显存估算 + `--dry-run` 配置校验 | `extensions/gpu_finetune/train_unsloth_qlora.py`（需 CUDA GPU） |

详细部署步骤与环境变量说明见 [docs/ARCHITECTURE_AND_DEPLOY.md](docs/ARCHITECTURE_AND_DEPLOY.md)。

## 开源许可

[MIT License](LICENSE) © 2026 苏炜炜
