# 智能选股 Agent · 使用手册 / 运维手册

> 面向：项目 owner、后端/运维。覆盖安装、配置、启用、运行、运维与排障。
> 免责声明：本系统选股/指标/信号/回测/Agent 报告仅供研究与学习，**不构成任何投资建议**；模拟交易不对接真实券商。

## 1. 组成与隔离
- 代码自包含于 `app/agent/`；**默认不挂载、不影响主系统**（`AGENT_ENABLED=0`）。
- 依赖单独在 `requirements-agent.txt`（含 `langchain/langgraph/deepagents` 等），不并入主 `requirements.txt`。
- 主系统仍是 FastAPI + SQLite（`data/stock.db`）；Agent 会话/复盘用独立 `data/agent.db`；深度研究中间产物在 `data/agent_workspace/`。

## 2. 安装
```bash
cd quant
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt          # 主依赖
.venv/bin/pip install -r requirements-agent.txt    # Agent 依赖
```

## 3. 配置（.env，provider 无关）
```ini
# 总开关（默认关；开启后 mount /api/agent/* 与 /agent 页面）
AGENT_ENABLED=1
# 通用 OpenAI 兼容端点（DeepSeek / Qwen / OpenAI / vLLM 均可）
AGENT_LLM_BASE_URL=https://api.deepseek.com/v1
AGENT_LLM_API_KEY=sk-xxxx
AGENT_MODEL_STRONG=deepseek-chat
AGENT_MODEL_FAST=deepseek-chat
# 预算/上限
AGENT_MAX_CANDIDATES=30
AGENT_MAX_TOOL_CALLS=200
# 运行时加固
AGENT_MAX_CONCURRENCY=2
AGENT_RATE_MAX=30
AGENT_RATE_WINDOW=60
AGENT_AUDIT_LOG=app/logs/agent_audit.jsonl
# 功能灰度
AGENT_FEATURE_SELECT=1
AGENT_FEATURE_RESEARCH=1
# 存储 / 观测
AGENT_DB_PATH=data/agent.db
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
```
> 改 `.env` 后需**重启服务**生效。

## 4. 启用 Web（可选）
`main.py` 已内置受 `AGENT_ENABLED` 守卫的挂载（含 `/agent` 页面）。设置 `AGENT_ENABLED=1` 并重启即可：`/agent`（过程时间线 + 结果卡片）、`/api/agent/*`。

## 5. 运行方式
```bash
# 单票 PoC（工具 + grounding 校验 + 可选 LLM 报告）
.venv/bin/python scripts/agent_poc/run_poc.py --code 600000 [--report]

# 智能选股主链
.venv/bin/python scripts/agent_poc/run_select_demo.py --query "帮我找PE小于15、涨幅居前的银行股" [--json]

# 深度研究（子代理 + 虚拟文件 + 综合报告）
.venv/bin/python scripts/agent_poc/run_research_demo.py --query "对 600519 贵州茅台 和 000858 五粮液 做深度研究对比：技术面/基本面/风险" [--json]

# 离线评估（walk-forward，无需 LLM）
.venv/bin/python scripts/agent_eval/run_eval.py --out docs/stage1/progress/phase3-eval-report.md [--json]
```

## 6. HTTP 接口
| 方法/路径 | 说明 |
|---|---|
| `GET /api/agent/health` | 健康/配置/运行时（并发、限流、灰度、审计路径） |
| `POST /api/agent/select` | 自然语言选股主链（同步）；`{query, thread_id?}` |
| `POST /api/agent/select/stream` | 同上，SSE |
| `POST /api/agent/research` | 深度研究（同步） |
| `POST /api/agent/research/stream` | 深度研究 SSE |
| `GET /api/agent/runs/{id}` | 查询某次 run |

## 7. 运维要点
- **并发**：`AGENT_MAX_CONCURRENCY`（默认 2）；同步端点满载返回 **429**（`系统繁忙`）。
- **限流**：`AGENT_RATE_MAX`/`AGENT_RATE_WINDOW`（默认 30 次/60s）；超限 **429**。
- **预算**：`AGENT_MAX_CANDIDATES`/`AGENT_MAX_TOOL_CALLS` 控制单次成本。
- **审计**：`app/logs/agent_audit.jsonl`（run 起止、写操作、错误、降级）；建议按日轮转。
- **灰度**：`AGENT_ENABLED` 总开关；`AGENT_FEATURE_SELECT`/`AGENT_FEATURE_RESEARCH` 功能级。
- **降级**：无 LLM→503（前端提示）；限流/上游→数据版报告（degraded=true），不 500。
- **健康检查**：`GET /api/agent/health`。

## 8. 故障排查
| 现象 | 排查 |
|---|---|
| `/api/agent/*` 404 | `AGENT_ENABLED=1`？重启？agent 依赖已装？ |
| `LLM 未配置` 503 | 设 `AGENT_LLM_BASE_URL`/`AGENT_LLM_API_KEY`；模型名是否正确 |
| 报 `module 'app.agent' has no attribute ...` | 已修复为显式 `from .agent import config`；确认代码最新 |
| 429 频繁 | 放宽 `AGENT_RATE_MAX`/`AGENT_MAX_CONCURRENCY`，或前端节流 |
| 报告慢 | 推理型模型较慢；用更快模型/更强端点；用 SSE 流式 |
| 数据缺失(PE/PB/涨幅) | spot 快照覆盖有限；如实标注，非 bug |

## 9. 安全与合规
- 只读分析为主；写操作（加自选/模拟建仓）经 `interrupt`/人工确认，并审计留痕。
- 密钥只用 `.env`（gitignore），不入库；日志不打印明文 key。
- 报告固定附免责声明：仅供研究，不构成投资建议，模拟不实盘。
