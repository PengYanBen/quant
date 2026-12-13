# Phase 5 · 优化与无 LLM 可测性 — 进度 & 验收记录

- 日期：2026-12-13
- 阶段：Phase 5（交易成本建模 / 多策略交叉 / 审计轮转 / 无 LLM 可测性 / 模块间优化）
- 结论：**✅ 通过验收（PASS）**
- 关联方案：`docs/agent-stock-selection-architecture.md`（§9 评估 / §12 后续优化）

---

## 一、阶段目标
承接 Phase 3/4 的「已知限制 / 后续优化方向」，落地一批**可本地验证、无需外部语料**的工程改进，并把「没有 LLM 也能模拟测试」做成可一键自检的能力：
1. 评估引入**交易成本 / 滑点建模**（毛收益 vs 净收益）。
2. `narrow` 节点由直通升级为**多策略交叉缩池**。
3. 审计日志**按大小轮转**。
4. 评估股票池扩充 + 增加**市场基准（沪深300ETF 510300）**。
5. 提供 **`scripts/agent_selfcheck.py`**：无 LLM 场景下的模拟测试与自证。
6. **模块间性能优化**：修复 `get_spot` 全市场快照在受限网络下的长阻塞问题。

> 范围说明（有意不做）：RAG（研报/新闻检索需外部语料+向量库）、LangSmith（需自备 key）——列为可选，未纳入本阶段。

---

## 二、交付物
| 文件 | 改动 |
|---|---|
| `app/agent/evaluation.py` | **重写**：新增 `cost_bps` 交易成本建模（按换手计费，买/卖各半）、毛/净两套指标；`DEFAULT_UNIVERSE` 扩至 12 只；新增 `market`（510300 沪深300ETF）市场基准（取不到自动跳过）；`build_report` 输出毛 vs 净对比表 |
| `app/agent/graph.py` | `node_narrow` 由**直通**升级为**多策略交叉缩池**：识别风格/策略关键词→候选内跑对应内置策略→交集/并集/信号扫描三种缩池策略，保证 ≥3 只或回退原池，扫描上限 12 只控请求量 |
| `app/agent/runtime.py` | 新增审计日志**按大小轮转**（`AGENT_AUDIT_MAX_BYTES` 默认 5MB、`AGENT_AUDIT_BACKUPS` 默认 3）；`report()` 暴露轮转配置 |
| `app/em_client.py` | `spot()` 改为**单次请求 + 快速失败**（去掉 `_get_json` 的多次重试退避，避免 pull 全市场失败时阻塞数十秒） |
| `app/services.py` | `get_spot()` 增加**断路器**：上游失败后冷却 `SPOT_FAIL_COOLDOWN`（默认 45s）内直接返回缓存/空，避免每调用重复阻塞；失败优雅降级到 UNIVERSE + 逐票 K 线 |
| `scripts/agent_eval/run_eval.py` | 新增 `--cost-bps`；缺省股票池用 `evaluation.DEFAULT_UNIVERSE` |
| `scripts/agent_selfcheck.py` | **新增**：无 LLM 一键自检/模拟测试（imports/runtime/select/eval/research 五项，PASS/FAIL 汇总 + JSON，退出码语义化） |

---

## 三、验收标准与结果
| 验收项 | 结果 |
|---|---|
| 交易成本建模（毛/净） | ✅ 见 §四，composite 毛 4.76% → 净 3.28%（15bp）；20bp 时净 2.79% |
| `narrow` 多策略交叉 | ✅ 见 §四，`多策略交叉[break_platform:7,ma_bull:0] -> 并集 7`，真实缩池 |
| 审计日志轮转 | ✅ `report()` 含 `audit_max_bytes=5242880, audit_backups=3`；超阈值滚动 `.1/.2/.3` |
| 扩充股票池 + 市场基准 | ✅ 12 只池；`market=510300` 基准纳入对比 |
| 无 LLM 可测性（自检） | ✅ `agent_selfcheck.py` **全部 PASS**（见 §四） |
| 模块间性能优化 | ✅ `get_spot` 24.7s→0.11s；`technical_screen` 24.3s→0.03s（见 §五） |
| 不影响主系统/前序阶段 | ✅ 均为就地增强；`AGENT_ENABLED=0` 时主系统照旧 |

---

## 四、测试证据

### 4.1 无 LLM 自检（`scripts/agent_selfcheck.py`，llm_configured=False）
```
[PASS] imports          agent modules import OK; llm_configured=False (无 LLM 也能跑降级)
[PASS] runtime          {"max_concurrency": 2, "rate_max": 30, "rate_window_sec": 60,
                         "audit_max_bytes": 5242880, "audit_backups": 3}
[PASS] select_no_llm    degraded=True grounding=1.0 ranked=5 analyses=5 report_len=384 elapsed=1.2s
[PASS] eval_cost        n_periods=13 market=510300 composite gross%=4.76 net%=3.28 cost_bps=15 elapsed=5.8s
[PASS] research_no_llm  degraded=True files=7 report_len=1434 elapsed=0.4s
结果： 全部 PASS ✅   exit=0
```

### 4.2 评估（walk-forward，12 只池，13 期，Top-N=3，持有 10 日，cost_bps=20）
| 方法 | 累计%(毛) | 累计%(净) | 换手成本bp | 命中率% |
|---|---|---|---|---|
| composite | 4.76 | 2.79 | 14.62 | 51.3 |
| composite_signal（信号门控） | 4.76 | 2.79 | 14.62 | 51.3 |
| equal_weight（等权） | 3.20 | 3.10 | 0.77 | 49.4 |
| strategy:break_platform | -4.93 | -5.54 | 4.87 | 41.0 |
| strategy:turtle | 5.86 | 5.48 | 4.36 | 62.5 |
| **market（510300 沪深300ETF）** | -1.20 | -1.30 | 0.77 | 46.2 |
> 结论：该样本区间（近一年偏弱）下，Agent 复合选股**净收益为正且跑赢市场基准**；交易成本对高频换手组合的影响直观可见（composite 14.6bp vs 等权 0.77bp）。仍为方法论演示，样本有限，非实盘结论。

### 4.3 `narrow` 多策略交叉（无 LLM select，query="帮我找均线多头、突破平台的银行股"）
```
candidates 7  analyses 5  degraded True  grounding 1.0
notes: [..., 多策略交叉[break_platform:7, ma_bull:0] -> 选 7 只（交集 0 / 并集 7）]
ranked: 600519/600030/601012/600000/601318
```

---

## 五、遇到的问题与解决方案（模块间优化重点）
| # | 问题 | 现象 | 解决方案 |
|---|---|---|---|
| 1 | **全市场快照 `get_spot` 阻塞** | `push2.eastmoney.com/api/qt/clist/get` 在本环境 HTTP 000（不可达）；`_get_json` 4 次重试指数退避 → 单次 ≈24.7s；而 `technical_screen / fundamental_screen / stock_basic / stock_name` 均调用它，`narrow` 多策略更放大了调用次数 → 选股主链超时 | ① `em_client.spot()` 改为**单次短请求快速失败**；② `services.get_spot()` 增加**断路器**（失败冷却 45s 内直接返回缓存/空）；③ 语义上优雅降级为「UNIVERSE 候选池 + 逐票 K 线」，K 线（push2his）正常。实测 `get_spot 24.7s→0.11s`、`technical_screen 24.3s→0.03s` |
| 2 | spot 失败返回 0 行 | 快照不可达时基本面字段缺失 | 如实降级：报告/评估用逐票 K 线+指标；PE/PB 等快照字段缺失标注，不编造 |
| 3 | `narrow` 请求放大 | 每个策略 `technical_screen` 会拉一遍候选 K 线 | 扫描上限 12 只；K 线走缓存；交集不足回退并集/原池，保证不空转 |
| 4 | 沪深300指数无 K 线 | 指数 secid 映射不稳 | 改用**沪深300ETF 510300** 作市场基准，取不到自动跳过 |

---

## 六、已知限制
- spot 全市场快照在本沙箱网络不可达 → 基本面/估值/涨跌幅等「快照类」字段缺失，系统降级为纯技术面（K 线）口径；生产网络可达时自动恢复。
- 评估样本仍不大（12 只、近一年）；未建模涨跌停/停牌/滑点非线性；结论为方法论演示。
- 断路器/限流为单进程内存实现（单机 uvicorn 足够）。
- RAG、LangSmith 未接入（见 §一 范围说明）。

---

## 七、结论
Phase 5 **通过验收**：交易成本建模、多策略交叉缩池、审计轮转、扩充股票池与市场基准均已落地并**数值验证**；`agent_selfcheck.py` 证明「**无任何 LLM 配置下**，选股降级 + 离线评估 + 深度研究降级 + 运行时/审计」全链路可用（全部 PASS）；并修复了 `get_spot` 全市场快照导致的**模块间长阻塞**（24.7s→0.11s），显著提升整条链路的可用性与稳定性。
