# Nexus Agent OS 架构设计与部署指南

## 1. 五合一融合设计理念

`nexus-agent-os` 将 5 个原本分散的独立工程重构为共享基础设施的统一平台：

- **单一 WAL SQLite 状态库（`nexus/db.py`）**：统一托管 18 张核心表（含 v2.0 新增的 `react_runs`），贯穿 `documents`、`document_chunks`、`doc_diffs`、`kg_triples`、`workflows`、`workflow_runs`、`workflow_steps`、`dead_letters`、`webhook_events`、`sentinel_items`、`sentinel_repo_snapshots`、`sentinel_reports`、`vocab_book`、`products`、`eval_runs`、`audit_log`、`collector_snapshots`、`react_runs`。
- **v2.0 扩展模块**：`nexus/mcp_server.py`（零依赖 MCP stdio JSON-RPC 2.0 服务端，配置示例见 `docs/MCP_CONFIG_EXAMPLE.json`）、`nexus/pptx_exporter.py`（纯标准库 ECMA-376 OpenXML `.pptx` 导出与校验器）、`nexus/rag_eval.py`（中英双语 RAG 5 策略消融评测）、`nexus/react_agent.py`（受 `max_steps`/`token_budget` 与脱敏约束的 ReAct 推理循环），以及 `server.py` 中的 `GET /openapi.json`（OpenAPI 3.1）与 `GET /metrics`（Prometheus 文本指标）。
- **单一强制隐私脱敏网关（`nexus/gateway.py`）**：任何调用 `ollama | openai_compat | deepseek | local_deterministic` 的出站请求均强制经过 `email / id_card / bank_card / phone` 正则脱敏，仅将脱敏后预览与计数写入 `audit_log`。同时集成 1B–32B GiB 显存估算器与离线评测 Harness。
- **单一知识引擎（`nexus/knowledge.py`）**：PDF（`pypdf` + 低文本扫描页检测 + 可插拔 OCR）/ Markdown / TXT → 滑动窗口去页眉页脚与去重 → `difflib` 增量 Diff → 双语三元组抽取与 JSONL/GraphML/Cypher 导出 → 中英双语 BM25 + TF-IDF Hybrid RAG（重启可从 `document_chunks` 直接恢复）。
- **单一多智能体工作台与雷达（`nexus/agents.py`）**：`knowledge_qa`、`ecommerce_presales`（严格参数化 SQL 防注入）、`ecommerce_aftersales`（RAG 政策引用 + 资格状态机 + MiniCPM-V hook）、`english_tutor`（语法 Diff + SM-2-lite 生词本）、`slide_planner`（Markdown + 单文件离线 HTML 演示文稿）、`sentinel_radar`（GitHub/HN 离线回放或实时抓取 + `.eml` 预览 / TLS SMTP）。
- **单一 DAG 编排器与长连接采集器（`nexus/orchestrator.py`）**：Kahn 拓扑排序与环检测（支持 `extensions/rust_ext` 可选 PyO3 加速）、`{{steps.x.y}}` 模板渲染、无 `eval()` 条件表达式、重试/指数退避/超时/DLQ 死信隔离、HMAC-SHA256 与飞书 Event v2 验签防重放幂等、`Med-Claw` 风格 TCP 断线自动重连采集器。

## 2. 单机零依赖运行

```powershell
# 1. 运行全模块联动演示（自动创建 .nexus_out/demo/nexus_demo.db）
python -m nexus.cli demo

# 2. 启动 5-Tab 离线 Web 控制台
python -m nexus.cli serve --host 127.0.0.1 --port 8780
```

浏览器打开 `http://127.0.0.1:8780` 即可体验全部 5 个标签页，无需 Node.js、Docker 或任何外网 CDN。

## 3. 常用 CLI 命令

```powershell
python -m nexus.cli ingest data/samples/sample_doc_v2.txt --version-tag v2
python -m nexus.cli ask "耳机签收 5 天左耳无声" --agent ecommerce_aftersales --sku HD-ANC-3 --days 5
python -m nexus.cli run-workflow wf_doc_to_rag_brief
python -m nexus.cli sentinel --mode offline --wave 2
python -m nexus.cli vram --compare
python -m nexus.cli eval
```

## 4. 真实接入外部模型 / 服务

| 能力 | 环境变量 / 配置 | 默认离线行为 |
| --- | --- | --- |
| Ollama 本地模型 | `OLLAMA_URL` / `OLLAMA_MODEL` | 不可达时回退 `local_deterministic` |
| OpenAI 兼容 / vLLM | `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | 强制脱敏后发送；失败回退 |
| DeepSeek API | `DEEPSEEK_BASE_URL` / `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` | 未配置密钥时安全回退 |
| 飞书 Webhook 签名 | `NEXUS_WEBHOOK_SECRET` | 默认开发密钥，上线务必替换 |
| TLS SMTP 真实发信 | `SMTP_HOST` / `SMTP_PORT` / `SMTP_USERNAME` / `SMTP_PASSWORD` | 默认仅写 `.eml` dry-run |
| GitHub / HN 实时雷达 | `GITHUB_TOKEN` + `--mode live` | 默认 `offline` fixture 回放 |

## 5. 可选多服务、Rust 与 GPU 扩展边界

- **Docker Compose（`deploy/docker-compose.yml`）**：默认启动 `nexus-os` 单容器；`--profile scale` 扩展 `redis`、`celery-worker`、`neo4j`；`--profile gpu` 扩展 `ollama`。本机未运行 Docker 时这些服务作为部署蓝图保留。
- **Rust PyO3 扩展（`extensions/rust_ext/`）**：纯 Rust 核心在零外部 crate 下支持 `cargo check --offline`；启用 `python` feature 编译后，DAG 校验自动委托至 `agent_flow_rs`。Windows 若未安装 MSVC C++ Linker，则自动平滑使用 Python stdlib 实现。
- **GPU QLoRA 微调（`extensions/gpu_finetune/`）**：`train_unsloth_qlora.py --dry-run` 可在纯 CPU 环境校验配置；真实 CUDA 训练需在 12GB–24GB+ NVIDIA 显卡上安装 `torch`、`unsloth`、`trl`、`bitsandbytes`。
