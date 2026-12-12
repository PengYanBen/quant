# Phase 0 · 调研与 PoC — 进度 & 验收记录

- 日期：2026-12-12
- 阶段：Phase 0（调研与 PoC）
- 结论：**✅ 通过验收（PASS）**
- 关联方案：`docs/agent-stock-selection-architecture.md`（§12 Phase 0）

---

## 一、阶段目标
按架构方案 §12 Phase 0：
> 验证"工具 + 单 Agent"能否对**一只票**跑通"分析→报告"；交付可运行 PoC + 单票分析报告样例；
> 验收标准：**单票报告数值与 `/api/analyze` 一致（工具 grounding 校验通过）**。

## 二、交付物
| 位置 | 说明 |
|---|---|
| `app/agent/config.py` | Agent 配置：全部走环境变量，**provider 无关**（OpenAI 兼容）。换 DeepSeek/Qwen/OpenAI/vLLM 只改 `.env`。 |
| `app/agent/llm.py` | ChatOpenAI 强/快双模工厂（延迟构建；未配置返回 None 触发降级）。 |
| `app/agent/tools.py` | 只读工具层：`analyze_stock / get_quote / backtest_strategy`（核心）+ `screen_fundamental / run_strategy / scan_signals / market_overview / get_universe / get_feed`；统一返回信封 `{ok,data,meta{source,asof,stale,ts}}`，**绝不抛异常、绝不编数**。 |
| `app/agent/prompts.py` | 系统选股守则（grounding 铁律）、单票提示、报告模板、免责声明。 |
| `app/agent/state.py` | `AgentState` + `StockIntent`/`RankedStock` Pydantic 模型。 |
| `app/agent/graph.py` | 选股状态图骨架（Phase 1 完善）。 |
| `app/agent/memory.py` | 会话/复盘 KV（独立 `data/agent.db`，不污染行情库）。 |
| `app/agent/deep_agent.py` | Deep Agents 子图占位（Phase 2）。 |
| `app/agent/api.py` | `/api/agent/*` 路由（默认不挂载，避免影响主系统）。 |
| `app/agent/README.md` | 模块说明与使用指引。 |
| `scripts/agent_poc/run_poc.py` | **PoC 可运行脚本**：工具 grounding 校验 +（可选）LLM 报告。 |
| `requirements-agent.txt` | Agent 依赖（与主 `requirements.txt` 分离，锁定版本）。 |
| `.env.example` / `.gitignore` | 增 `AGENT_*` 占位；忽略 `.venv/`。 |

## 三、验收标准与结果
| 验收项 | 结果 |
|---|---|
| 单票报告数值与 `/api/analyze` 一致（grounding） | ✅ **PASS**（见下方逐字段） |
| 工具只读、返回统一信封、不抛异常 | ✅ 已实现并验证 |
| 无 LLM 时优雅降级（数据版报告，不空转） | ✅ 已验证 |
| 有 LLM 时生成可解释报告 | ✅ 已验证（provisioned deepseek-v4.1-flash） |
| 不影响主系统其它模块 | ✅ 主服务 8080 + 隧道保持 200，agent 默认不挂载 |

## 四、测试证据

### 4.1 Grounding 校验（工具 vs services.analyze 直取，600000 浦发银行）
```
✓ latest.DIF        tool=0.048     direct=0.048
✓ latest.DEA        tool=0.102     direct=0.102
✓ latest.MACD       tool=-0.108    direct=-0.108
✓ latest.K          tool=53.477    direct=53.477
✓ latest.D          tool=46.16     direct=46.16
✓ latest.J          tool=68.11     direct=68.11
✓ signals.recommendation  tool='观望'  direct='观望'
✓ signals.net_score       tool=0       direct=0
结果: ✅ PASS 数值 grounding 一致
```

### 4.2 LLM 单票报告（节选）
- 报告引用了筹码（获利比例 87.3%、平均成本 9.54、90% 区间）、MACD（DIF<DEA、柱为负）、K线形态（"上吊线"卖出形态），**每个数字均标注来源工具 + asof**。
- 诚实标注数据缺口：`get_quote` 该股实时快照字段缺失 → 明确写"缺失"而非编造估值。
- 未执行回测时说明原因，不臆造胜率。
- 结尾附固定免责声明。

### 4.3 数据可用性（Phase 1 前置）
- `services.get_spot()` 返回真实行情（含 price/pe/pb/industry）。
- `services.fundamental_screen(pe_max=20)` → 命中 13 只。
- `services.market_overview()` 正常。

## 五、遇到的问题与解决方案
| # | 问题 | 现象 | 解决方案 |
|---|---|---|---|
| 1 | 推理型模型 `reasoning_content` | deepseek-v4.1-flash 的 `content` 在 max_tokens 过小时为空，内容在 `reasoning_content` | 测试时给足 max_tokens；LLM 选型/接入保持 OpenAI 兼容，厂商差异在 `.env`/薄子类处理（方案 §3.3 已述） |
| 2 | 首次 LLM 报告 stdout 空 | Python 输出重定向到文件时缓冲，未 flush | 用 `-u`/结束后读日志；PoC 脚本可加 `flush=True`（Phase 1 采用流式/SSE，天然逐条输出） |
| 3 | `get_quote` 部分个股快照字段缺失 | spot 快照非全市场（本环境约 100 行），个别票不在其中 → 只有代码/名称 | 报告如实标注"缺失"（正确行为）；Phase 1 候选池采用"实时 spot ∪ 核心自选池"以扩大覆盖 |
| 4 | 生产 LLM key 未入库 | 仓库不能带密钥 | `.env` 驱动、gitignore；**本次测试使用环境预置模型**（tokenhub / deepseek-v4.1-flash），生产由用户填 DeepSeek/Qwen key |
| 5 | `app.agent` 为新包可能影响主系统 | 担心耦合 | 完全自包含，`__init__` 不 import 重依赖；默认不挂路由；主服务验证保持 200 |

## 六、已知限制（带入后续阶段）
- 只有日线数据；择时口径为收盘制。
- spot 快照在本环境为部分市场（~100 行），非全 A；基本面筛选覆盖有限（Phase 1 用"spot ∪ universe"缓解）。
- `graph.py` 为骨架，完整主链在 Phase 1 落地。

## 七、结论
Phase 0 **通过验收**：单票"工具 → grounding 校验 → 可解释报告"链路已跑通，数值与 `/api/analyze` **100% 一致**，无 LLM 可降级、有 LLM 可用，且不影响主系统。准予进入 Phase 1（MVP 智能选股）。
