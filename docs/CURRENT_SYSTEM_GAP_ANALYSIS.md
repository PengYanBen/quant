# 当前系统差距分析（CURRENT SYSTEM GAP ANALYSIS）

> 本文基于对 **GitHub main 最新实际源码** 的逐文件审计（不是依据 README / 历史报告 / commit message 推断）。
> 审计基准 SHA：`0dc3ff21cf55e49d40294fc20b11d0875c41c5d3`
> 审计日期：2026-12-15
> 项目：`PengYanBen/quant` → 目标升级为 *Multi-Horizon Quantitative Prediction & Buy Decision System*

---

## 0. 审计范围（真实读取的文件）

`app/prediction/`：`models/runner.py`、`models/statistical/baseline.py`、`models/statistical/advanced.py`、`models/machine_learning/gbdt.py`、`models/ensemble/ensemble.py`、`models/_common.py`、`models/math_features.py`、`models/persistence.py`、`feature_engineering.py`、`data_adapter.py`、`schemas.py`、`multi_horizon.py`、`mh_repository.py`、`repository.py`、`api.py`、`multi_horizon_api.py`、`service.py`、`horizons.py`、`trading_calendar.py`、`trading_rules.py`、`security_status.py`、`backtest/walk_forward.py`、`backtest/compare.py`、`calibration/conformal.py`。
前端：`web/templates/prediction.html`、`web/static/js/prediction.js`。
CI：`.github/workflows/ci.yml`。测试：`tests/`。

---

## 1. 逐层「已实现 / 未实现」证据表

### Layer 1 · Market Data & Feature Engineering —— **部分实现（~55%）**

| 能力 | 状态 | 证据（代码路径） |
|---|---|---|
| OHLCV 行情 | ✅ | `data_adapter.load_history` → `services.get_kline`（东财 push2his 前复权） |
| 交易日历 | ✅ | `trading_calendar.py`：优先 `calendar_trade_date_hist_sina`，兼容旧名；fallback_weekday 标注非权威 |
| 技术指标特征 | ✅ | `feature_engineering.build_features`：25 维（ret1/logret/ma5-60/ema12-26/rsi14/macd*/kdj*/boll_width/atr14/vol20/vol_ratio/amount_chg/形态） |
| 特征版本可追踪 | ✅（弱） | `FEATURE_SCHEMA_VERSION="v2"` + 纳入模型指纹 `persistence.build_fingerprint` |
| 缺失/异常/停牌处理 | ✅ | `data_adapter` 硬校验：非有限值/非正价/负量/OHLC 关系/复权口径/新鲜度 → `ok=False` |
| 严格 PIT 特征可用时间 | ⚠️ 部分 | 特征因果滚动（仅用当前及以前），但**无逐特征「实际可用时间」落库**；无 `feature_snapshots` 表 |
| 量化评分 / AI 分析评分作为特征 | ❌ | 未见实现（grep 无量化评分/AI 评分特征列） |
| 基本面 / 新闻事件特征 | ❌ | 未见（`feature_engineering` 无相关列） |
| **六周期标签** | ❌ | `feature_engineering.build_labels` **仅 t+1**（y_high/y_low/y_close = log(次日/今)）。多周期仅 `multi_horizon` 用历史收益经验分布，非训练标签 |

### Layer 2 · Multi-Model Prediction Engine —— **部分实现（~60%）**

| 模型 | 状态 | 证据 |
|---|---|---|
| Ridge / Linear Regression | ❌ **缺失** | grep 无 ridge/linear |
| LightGBM 分位 | ✅（仅 T+1） | `gbdt.run_lightgbm`：high/low/close × P10/25/50/75/90，标签 t+1 |
| XGBoost 分位 | ✅（仅 T+1） | `gbdt.run_xgboost` 同上 |
| ARIMA | ✅（点预测 T+1） | `advanced.run_arima`：logret ARIMA(1,0,1) → next_close |
| GARCH / EGARCH | ✅（条件波动，仅 T+1） | `advanced._garch`：cond_vol_pct / annualized_vol |
| HMM | ✅（3 状态，仅 T+1） | `advanced.run_hmm`：state_probs / latest_state |
| Ensemble | ⚠️ 有，但**权重非 OOS** | `ensemble.build_ensemble`：默认 `weights = 1/n` 等权；样本级分布混合；未用 OOS 表现定权重 |
| Historical Baseline | ✅ | `statistical/baseline.predict_statistical`（Monte Carlo 经验 OHLC 分布）/ `multi_horizon`（历史收益经验分布） |
| **每模型×六周期独立训练** | ❌ | ML/ARIMA/GARCH/HMM 均基于「最后一行→次日」，**无多周期训练**；六周期仅 `historical_return_baseline` |
| 模型元数据完整落库 | ⚠️ 部分 | `persistence` 记录 model_version/data_asof/feature_version/指纹；**缺** training_start/end、feature_count、data_snapshot_id、validation_status/metrics 的**结构化**登记（无 model_registry / model_training_runs 表） |
| GARCH/HMM 不输出收益（合规） | ✅ | 二者仅输出波动/状态，未伪造收益 |

### Layer 3 · Prediction Distribution & Model Diagnostics —— **部分实现（~50%）**

| 能力 | 状态 | 证据 |
|---|---|---|
| 分位输出 P10–P90 | ✅ | baseline / gbdt / multi_horizon 均给分位 |
| 区间校准（共形） | ✅ | `calibration/conformal.py`：split-conformal qhat、coverage、fail-closed `widen_targets` |
| 区分「历史频率 vs 条件概率 vs 校准概率」 | ✅ 标注、⚠️ 能力 | `multi_horizon` 明确 `prob_up=历史无条件频率`、`confidence=启发式`，并 `interpretation` 标注；**但方向概率未经校准**（无校准后的条件概率模型） |
| 波动率/风险/市场状态输出 | ✅ | GARCH/EGARCH 波动、HMM 状态概率 |
| 统一分布对象 / 模型不确定性标准化 | ❌ | 各模型输出结构不一，无统一 `prediction_distributions` 落库 |

### Layer 4 · Buy Decision Engine —— **完全缺失（0%）**

| 能力 | 状态 | 证据 |
|---|---|---|
| 合理买入区间 / 最高买入价 | ❌ | grep `buy_price/buy_decision/买入区间` 无实现 |
| 悲观/中位/乐观目标价（决策口径） | ❌ | 仅预测分位，无决策层目标价 |
| 预期净收益（含佣金/印花税/滑点/涨跌停） | ❌ | 未实现交易成本模型 |
| 目标收益达成概率 / 风险收益比 / 止损参考 | ❌ | 未实现 |
| 不确定性不足时返回 N/A | ❌ | 决策层不存在 |

> 结论：**核心业务模块（Layer 4）尚不存在**，是本次升级的最大缺口。

### Layer 5 · Backtest & Performance Evaluation —— **部分实现（~45%）**

| 指标/能力 | 状态 | 证据 |
|---|---|---|
| MAE / RMSE / NMAE | ✅ | `walk_forward._point_metrics` |
| Direction Accuracy | ✅ | `walk_forward`（prob>=0.5 判定） |
| Pinball / Coverage80/50 / Width | ✅ | `walk_forward._quant_metrics` |
| 样本外 Compare + verdict | ✅ | `backtest/compare.run_compare`（daily_refit / rolling_refit） |
| IC / Rank IC | ❌ | 未见 |
| 概率校准 Brier（WF 内） | ⚠️ | 仅 `multi_horizon.evaluate_multi_horizon` 有 Brier；`walk_forward` 无 |
| 策略层 Gross/Net Return、Win Rate、Profit Factor、Max Drawdown、Sharpe、Turnover、交易成本 | ❌ | 无策略/净收益回测（Buy Decision 未实现） |
| Purge / Embargo | ❌ | 无重叠标签隔离（`multi_horizon` 相邻 T+N 前向窗口重叠未 purge/embargo） |
| 按市场状态/股票/模式多维评估 | ⚠️ | `multi_horizon` 可按 `(horizon, mode)` 分组；缺按 regime/strategy 维度 |

---

## 2. 数据库现状与缺口

**现有表**（`repository.py` + `mh_repository.py`）：
- `predictions`、`tasks`(含 progress)、`backtests`、`actuals`、`calibration`
- `mh_runs`、`mh_predictions`、`mh_outcomes`、`mh_training`

**缺口表**（目标系统需要、当前没有）：`feature_snapshots`、`model_registry`、`model_training_runs`、`prediction_distributions`、`model_validation_results`、`model_diagnostics`、`buy_decision_snapshots`、`strategy_backtest_runs`、`strategy_backtest_trades`。

## 3. API 现状与缺口

**现有**（`api.py` + `multi_horizon_api.py`）：`/health`、`/models`、`/run`、`/task/{tid}`、`/results`、`/history`、`/actuals`、`/backtest/run`、`/backtest/results`、`/metrics`、`/models/train`、`/models/artifacts`、`/horizons`、`/available-dates`、`/multi-horizon`、`/multi-horizon/task(+/{id})`、`/multi-horizon/records`、`/multi-horizon/pending`、`/settle`、`/outcomes`、`/evaluation/multi-horizon`。

**缺口**：买入决策 API、模型诊断 API、模型注册/训练/验证 API、策略回测（含成本净收益）API。

## 4. 前端现状与缺口

**现有**（`prediction.html` + `prediction.js`，P2-01 重构后）：统一入口表单 + 结果（每股票卡片 + 六周期矩阵 + 3 张 ECharts）+ 3 历史标签页（预测记录 / 实际兑现 / 周期评估）。
**缺口**：目标五标签页中缺 **Buy Decision（默认首页）**、**Model Arena**、**Model Diagnostics**、**Configuration & Data**；无 SHAP/诊断图。

## 5. CI 现状

`.github/workflows/ci.yml`：`core-syntax-and-selftest`（AST 全量 + `prediction_selftest` + `node --check`）、`core-pytest`、`ml-integration`（装 `requirements-prediction.txt` 跑真实 ML 分支）。绿灯只证明既有单元/契约通过，**不证明多周期模型有效或买入决策存在**。

---

## 6. 问题清单（P0 / P1 / P2）

### P0（阻断「可信预测+买入决策」目标）
- **P0-1 Buy Decision Engine 完全缺失**（Layer 4）。无买入区间/最高买入价/目标价/净收益/风险收益比/止损/N/A 规则。路径：无（需新建 `app/prediction/decision/`）。
- **P0-2 多周期缺乏训练型模型**：ML/ARIMA/GARCH/HMM 仅 T+1；六周期仅历史经验基线。`gbdt._xy` 标签 t+1；`multi_horizon.compute_horizon_prediction` 为经验分布。需按 horizon 建标签与训练。
- **P0-3 Ensemble 权重非 OOS**：`ensemble.build_ensemble` 默认等权，违反「权重须由独立 OOS 表现确定」。需 OOS 驱动权重表。
- **P0-4 缺 Ridge/Linear 可解释基准**：无线性模型与系数可解释性。
- **P0-5 方向概率未校准**：`prob_up` 为历史无条件频率（已诚实标注），缺经校准的条件上涨概率。
- **P0-6 模型注册/训练/验证无结构化落库**：无 `model_registry`/`model_training_runs`/`model_validation_results`。

### P1（可信度与评估完整性）
- **P1-1 Model Diagnostics 页面与能力缺失**（SHAP、特征重要性、残差、可靠性曲线、GARCH/HMM 诊断）。
- **P1-2 回测指标不全**：缺 IC/RankIC、WF 内 Brier、策略层 Net Return/Win Rate/Profit Factor/MaxDD/Sharpe/Turnover/交易成本。
- **P1-3 重叠标签 purge/embargo 缺失**：多周期 T+N 前向窗口重叠，验证集可能污染。
- **P1-4 特征快照/逐特征可用时间/数据快照ID 缺失**（严格 PIT 证据链不足）。
- **P1-5 Configuration & Data 标签页缺失**（模型参数/版本/数据源/训练窗口/费用配置的可视化）。

### P2（体验与延展）
- **P2-1 前端五标签页重构**（Buy Decision/Model Arena/Diagnostics/History/Config）。
- **P2-2 量化评分 / AI 评分 / 基本面 / 新闻事件特征**（数据源支持时）。
- **P2-3 按市场状态/策略维度的多维评估**。
- **P2-4 文档与验收自动化完善**。

---

## 7. 严格数据质量现状（诚实结论）

- 交易日历：✅ 用当前兼容 API（`calendar_trade_date_hist_sina`），fallback 标注非权威且严格模式拒绝。
- 停牌标签：✅（`multi_horizon` 按交易日历目标日 join，缺 K 线剔除并计数）。
- 未来泄漏：✅ 特征因果、标签仅训练用；严格 PIT 有 `validate_pit_eligibility`。
- 财务/新闻实际披露时间：❌ 未接入财务/新闻特征。
- 严格 PIT 数据版本证据：⚠️ 部分（有日历/复权/data_asof，无逐特征可用时间与 feature_snapshots）。
- 六周期标签成熟：⚠️ 仅经验分布层区分成熟度；训练型多周期标签未建。
- 重叠标签验证污染：❌ 未做 purge/embargo。
- 概率校准：⚠️ 区间有共形校准；方向概率未校准。
- Ensemble OOS 权重：❌ 等权。
- 历史评估模式隔离：✅（`(horizon, mode)` 分组）。
- 兑现重试：✅（retryable/终态区分）。
- 重复请求返回已有：✅（run_key 幂等复用）。
- 预测记录追溯兑现：✅（mh_predictions ↔ mh_outcomes）。

> **不可证明严格 PIT 完整可靠**：因缺逐特征可用时间快照与财务/新闻披露时间，严格 PIT 目前仅对「价格/技术特征」链路成立，对扩展数据源不成立——需在后续阶段补齐证据链，不得宣称已完整可靠。


---

## 8. Phase 1 进展更新（2026-12-15，基准 SHA 3f9e960）

- **Layer 1 已补齐关键地基（部分）**：新增 `app/prediction/label_engine.py`（六周期标签 + 成熟度 + 停牌分状态）、`feature_snapshot.py`（特征快照 + 逐特征 available_at + 版本不可变）、`pit_validation.py`（D1–D8 校验原语）、`phase1_store.py`（`feature_snapshots`/`multi_horizon_labels`/`calendar_versions`/`data_snapshot_metadata` 四表迁移）、`phase1_api.py`（build/list/pit 等 API）。测试新增 40 项，全量 132 passed。
- **P0-2（多周期训练型模型）仍开放**：本轮只做「标签地基」，未做 Ridge/LGBM/XGB/ARIMA 的六周期训练；但 `multi_horizon_labels`（仅 mature 可训练）已为 Phase 2 就绪。
- **P1-4（feature_snapshots/逐特征可用时间）部分完成**：价格/技术特征 available_at 已落库；财务/新闻特征未接入，PIT 证据仍限价格链。
- 详见 `docs/PHASE1_IMPLEMENTATION_REPORT.md`。


---

## 增量 12.2 差距修复（2026-12-16，基线 8739d90）

| 差距 | 12.2 前 | 12.2 后（工程能力） | 真实数据状态 |
|---|---|---|---|
| 预测时点与采集时点矛盾（15:00 vs 15:05） | 固定 15:00 推导，真实采集 15:05 后 → 样本永远不满足 PIT | 新增 `PREDICTION_SIGNAL_TIME`(默认15:05) + 持久化真实 `prediction_at`；前瞻样本用真实预测时间 | 工程 FIXED；真实样本累积 BLOCKED（无授权采集） |
| 无 Vendor Vintage 时无法积累可训练样本 | 无 vendor → 全部 `vendor_vintage_evidence_missing` | 新增 `local_capture_evidence`（与 vendor 区分），前瞻样本可用本地证据；历史回填仍拒绝 | 工程 FIXED；真实证据 0 |
| 采集→快照→标签→训练证据链断裂 | 标签/训练不含本地证据 id | `local_capture_evidence_id` 全链路传递；`build_multitarget_dataset_from_store` 校验 verified+内容哈希+`captured_at<=prediction_at`；provenance 记录 | 工程 FIXED |
| classify_pit 边界不严 | data_as_of 缺失/未来可判通过 | 五类加固；data_as_of 缺失→unknown；未来/特征/采集/供应商晚于预测→拒绝；vendor 缺失需本地证据 | 工程 FIXED |
| 状态口径混淆 | 初步时间分类可能被当完整 PIT | 分开统计：真实采集快照/ strict_pit_pass / forward_observed / historical_non_pit / unknown / invalid / 本地证据数；查询失败→unavailable | 工程 FIXED |
| 调度器停止可能误报 | `stop_scheduler` 返回 True | 返回真实 `{loop_stopped,active_run_tasks,all_stopped}`，活跃任务不丢引用、不谎报 | 工程 FIXED |
| 时间字段 naive | 多处 `datetime.now()` | 统一 `timeutil`（Asia/Shanghai，aware）；跨时区一致 | 工程 FIXED |

**仍未闭合（下一阶段/需授权）**：真实行情采集（需授权长期调度 `COLLECTOR_SCHEDULER_ENABLED=1`）；采集 HTTP 超时深层接线；真实样本累积→成熟→Strict PIT 训练集→买卖决策引擎。**当前真实行情/Vendor Vintage/Strict PIT 合格样本/成熟标签/生产训练/真实策略回测：全部 BLOCKED（未用测试数据伪造）。**
