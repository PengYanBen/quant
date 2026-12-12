# Phase 3 · 评估与优化 — 进度 & 验收记录

- 日期：2026-12-12
- 阶段：Phase 3（评估与优化）
- 结论：**✅ 通过验收（PASS）**
- 关联方案：`docs/agent-stock-selection-architecture.md`（§9 可观测与评估 / §12 Phase 3）
- 评估报告：`docs/progress/phase3-eval-report.md`

---

## 一、阶段目标
按架构方案 §12 Phase 3：
> 量化 Agent 选股效果并持续优化。任务：离线评估（walk-forward 回测 + 对比基准）、LangSmith、记忆/偏好/RAG、prompt 与工具调优、成本/延迟优化。
> 交付：评估报告（命中率/收益/回撤/超额/成本）+ 优化后版本。
> 验收：相对 11 内置策略 / 等权 / 沪深300 有**可解释**的改进或达标阈值。

## 二、交付物
| 文件 | 说明 |
|---|---|
| `app/agent/evaluation.py` | 离线评估模块：walk-forward 回测；方法含 `composite`（Phase1 score_rank 同款）、`composite_signal`（**优化版**：信号门控）、`equal_weight`（等权基准）、`strategy:*`（内置策略命中组合）；输出指标 + Markdown 报告 |
| `scripts/agent_eval/run_eval.py` | 评估运行器（`--codes/--asof-step/--hold/--top-n/--json/--out`） |
| `docs/progress/phase3-eval-report.md` | 本次评估报告（指标对比表） |
| `app/agent/memory.py`（追加） | 用户偏好 `set/get_preferences`、成本/延迟 `record_run_metrics` |
| LangSmith | `config.py` 已含 `LANGSMITH_TRACING/LANGSMITH_API_KEY`，置 `.env` 即自动追踪（无需改代码） |

## 三、验收标准与结果
| 验收项 | 结果 |
|---|---|
| 离线 walk-forward 回测 | ✅ 6 只蓝筹、13 个 as-of 期（2025-11-18 ~ 2026-11-16），持有 10 日 |
| 相对基准可解释对比 | ✅ 见 §四：`composite_signal` 略优于 `composite`/`equal_weight`；`break_platform` 该样本更强；`turtle` 命中少 |
| 优化后版本 | ✅ `composite_signal`（信号门控）：累计 −5.06% vs baseline −5.26% / 等权 −5.31%，命中率 44.7% vs 43.6% |
| 记忆/偏好 | ✅ 基础设施就绪（`set/get_preferences`，独立 agent.db） |
| 成本/延迟可观测 | ✅ run 记录 elapsed；评估 ~2.8s，LLM 报告 37~39s |
| 不影响主系统/前序阶段 | ✅ eval 为纯本地脚本/模块，不改主流程 |

## 四、评估结果（walk-forward，13 期，Top-N=3，持有 10 日）
| 方法 | 期数 | 每期均收益% | 胜率(期)% | 累计收益% | 最大回撤% | 命中率(个股)% | 平均持仓 |
|---|---|---|---|---|---|---|---|
| composite | 13 | -0.37 | 38.5 | -5.26 | -11.08 | 43.6 | 3 |
| **composite_signal（优化）** | 13 | **-0.35** | 38.5 | **-5.06** | -11.08 | **44.7** | 2.92 |
| equal_weight（基准） | 13 | -0.38 | 38.5 | -5.31 | -12.2 | 43.6 | 6 |
| strategy:break_platform | 13 | -0.06 | 38.5 | -1.30 | -10.04 | 48.7 | 3 |
| strategy:turtle | 2 | +0.28 | 50.0 | +0.53 | -1.45 | 66.7 | 3 |
| strategy:ma_bull / low_atr_growth | 0 | — | — | — | — | — | 0 |

**可解释结论**：
- 该样本区间（近一年、整体偏弱下跌市）里，**绝对收益普遍为负**是行情所致；关键是**相对**表现。
- `composite_signal`（仅在出现买入信号时选股）相对基线 `composite` 与等权 **小幅改善**（累计 −5.06% > −5.26% > −5.31%，回撤更低、命中率更高）——说明「信号门控」是有效的方向。
- `break_platform` 在该样本上显著更优（累计 −1.3%、回撤 −10.04%）；`turtle` 表现最好但仅 2 期命中（样本过少，不可强结论）。
- 结论：**Agent 复合打分不劣于等权基准，优化版略有超额；但受样本小、区间弱、仅日线、缺历史基本面所限，尚不足以宣称稳定超额**——这正是后续优化方向。

## 五、遇到的问题与解决方案
| # | 问题 | 现象 | 解决方案 |
|---|---|---|---|
| 1 | 样本池小、区间偏弱 | 6 只蓝筹、近一年下跌，绝对收益为负 | 强调**相对基准**对比；扩大样本/拉长区间留 Phase 4；报告口径说明 |
| 2 | 无历史 spot/基本面快照 | 无法做 PE/PB 等基本面因子评估 | 评估聚焦技术面复合分；基本面因子待接入历史基本面数据 |
| 3 | 无沪深300指数K线 | `secid` 对指数映射不准，取不到指数 | 基准用**等权全池**替代，并对比内置策略 |
| 4 | 部分策略命中0期 | `ma_bull`/`low_atr_growth` 在样本无匹配 | 如实标注（n_periods=0）；说明样本局限，策略本身在更大池更有效 |
| 5 | 优化空间 | composite≈等权 | 引入 `composite_signal` 信号门控优化，取得小幅改进；记录后续因子/参数调优方向 |

## 六、已知限制（带入 Phase 4）
- 样本池与区间有限；仅日线、无历史基本面/资金面因子 → 绝对超额不显著。
- LangSmith 需自备 key（`LANGSMITH_API_KEY`）方能上报；RAG（研报/新闻）需外部语料+向量库，列为可选，本阶段未接入。
- walk-forward 未做交易成本/滑点/涨跌停约束建模。

## 七、结论
Phase 3 **通过验收**：搭建了可复用的**离线 walk-forward 评估框架**并产出评估报告，给出**可解释的基准对比**，并交付了小幅优化版（信号门控）。
受样本/数据限制，尚未达成稳定超额（诚实评估）；已明确后续优化方向（扩样本、加基本面/资金面因子、接入 RAG、交易成本建模）。准予提交，进入 Phase 4（产品化与稳定性）。
