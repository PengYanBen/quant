# Quant 买入决策系统 · 总体架构（QUANT BUY DECISION ARCHITECTURE）

> 目标：基于 `PengYanBen/quant`（审计基准 SHA `0dc3ff21cf55e49d40294fc20b11d0875c41c5d3`），把多周期预测升级为 **Multi-Horizon Quantitative Prediction & Buy Decision System**。
> 本文为**规划文档**（本轮不改业务代码）。系统目标是回答：①是否值得买 ②合理买入价格区间 ③选哪个周期 ④各模型未来收益/风险预测 ⑤为什么（特征重要性）⑥悲观/正常/乐观收益 ⑦可能亏损与回撤 ⑧历史策略是否有效。

---

## 0. 设计铁律（不可违背）

1. **先真实、可复现、可验证，再谈买入价格与预期收益。**
2. 禁止生成模拟预测数据、虚构模型指标、虚构特征重要性、虚构训练状态。
3. 模型未通过验证 / 样本不足 / 区间过宽 / 数据缺失 → 决策层返回 **N/A** 并给原因，不得强行给买入建议。
4. 严格 PIT 与 Current Model Replay 在数据、评估、决策、UI 全链路**强制隔离**。

---

## 1. 五层架构与数据流

```
                         ┌─────────────────────────────────────────────┐
                         │  Layer 5  Backtest & Performance Evaluation   │
                         │  (walk-forward, purge/embargo, net return)    │
                         └───────────────▲─────────────────────────────┘
                                         │ metrics / verdict
   ┌──────────────┐   ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
   │  Layer 1      │  │  Layer 2      │  │  Layer 3      │  │  Layer 4      │
   │ Data & Feature│─▶│ Multi-Model   │─▶│ Distribution &│─▶│ Buy Decision  │
   │ 工程(PIT)     │  │ Prediction    │  │ Diagnostics   │  │ Engine        │
   └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
          │                 │                 │                 │
   feature_snapshots   model_registry    prediction_          buy_decision_
   (逐特征可用时间)     model_training_     distributions        snapshots
                        runs / validation   model_diagnostics
```

**数据流不变量**：
- Layer1 产出的每条特征必须携带 `available_at`（该值在真实世界可被观测到的时间）；严格 PIT 只用 `available_at <= base_date` 的特征。
- Layer2 每个 `(model_id, horizon)` 独立训练、独立 OOS 评估，产出统一 `prediction_output`；
- Layer3 把各模型输出归一为统一分布对象（分位 + 概率(是否校准标注) + 不确定性）与诊断数据；
- Layer4 只消费 Layer3 已通过门禁的分布对象，产出买入决策快照（含计算依据）；门禁不满足→N/A；
- Layer5 用严格时间序列滚动样本外评估 Layer2/3/4，指标回写 `model_validation_results`、`strategy_backtest_*`。

---

## 2. 模块关系与现有代码映射

| 层 | 目标职责 | 现有代码（复用/改造） | 缺口（需新建） |
|---|---|---|---|
| L1 数据与特征 | OHLCV、日历、技术/量价/波动/趋势/状态特征、PIT 可用时间、特征版本 | `data_adapter.py`(DataQuality/校验)、`feature_engineering.py`(25维 v2)、`trading_calendar.py`、`models/math_features.py` | 逐特征 `available_at`、`feature_snapshots` 表、量化/AI/基本面/新闻特征 |
| L2 多模型 | Ridge/LGBM/XGB/ARIMA/GARCH/HMM/Ensemble/Baseline，每模型×每周期 | `models/statistical/*`、`models/machine_learning/gbdt.py`、`models/ensemble/ensemble.py`、`models/runner.py` | Ridge/Linear、多周期训练标签、OOS 权重、`model_registry/training_runs` |
| L3 分布与诊断 | 统一收益分布、风险/状态、校准、诊断 | `multi_horizon.compute_horizon_prediction`、`calibration/conformal.py` | 统一分布对象、模型诊断数据、条件概率校准 |
| L4 买入决策 | 买入区间/最高价/目标价/净收益/风险收益比/止损/N/A | （无） | 全新 `app/prediction/decision/` + `buy_decision_snapshots` |
| L5 回测评估 | 多维 OOS 指标 + 策略净收益 | `backtest/walk_forward.py`、`backtest/compare.py`、`multi_horizon.evaluate_multi_horizon` | IC/RankIC、策略净收益/Sharpe/MDD/Turnover、purge/embargo、regime 维度 |
| API | 统一 Schema/错误码/分页 | `api.py`、`multi_horizon_api.py` | 决策/诊断/注册/策略回测 API |
| 前端 | 五标签页 | `prediction.html/js`（1表单+3标签） | Buy Decision/Model Arena/Diagnostics/Config 标签与诊断图 |

---

## 3. 模型职责（分工，不越界）

| 模型 | 决策职责 | 输出 | 不做什么 |
|---|---|---|---|
| Ridge/Linear | 线性可解释基准、系数与显著性 | 收益点预测 + 系数/CI | 不宣称非线性能 |
| LightGBM | 非线性收益分位预测 | 6 周期 × P10..P90 | — |
| XGBoost | 独立树模型对照 | 6 周期 × P10..P90 | — |
| ARIMA | 时间序列收益基准 | 6 周期收益点/分布基准 | 不做波动/状态 |
| GARCH/EGARCH | 条件波动率/风险 | 波动率、风险区间 | **不输出收益预测**（符合模型含义） |
| HMM | 市场状态识别 | 状态概率、状态转移 | **不输出收益预测** |
| Ensemble | 基于 OOS 表现的融合 | 融合收益分布 | 权重不得用测试集确定 |
| Historical Baseline | 历史收益分布对照 | 经验分布分位 | 不冒充条件预测 |

---

## 4. 买入价格数学定义（架构级摘要；详版见 `BUY_DECISION_ENGINE_SPEC.md`）

**符号**：`P0`=当前价；`P50/P25/P10`=持有周期终点**价格**分布分位；`r_min`=用户最低净收益率；`c_buy`=买入综合成本率（佣金+滑点）；`c_sell`=卖出综合成本率（佣金+印花税+滑点）。

**最高可接受买入价（含成本，收益要求约束）**：

```
净收益 = [P_sell·(1 - c_sell)] / [P_buy·(1 + c_buy)] - 1  ≥  r_min
=>  P_buy  ≤  P_sell·(1 - c_sell) / [ (1 + r_min)·(1 + c_buy) ]
以 P50 作为期望卖出价：
P_buy_max = P50·(1 - c_sell) / [ (1 + r_min)·(1 + c_buy) ]
```

**合理买入区间**：`[P_buy_low, P_buy_max]`，其中 `P_buy_low` 由**风险约束**（止损距离/波动率/最大可承受回撤）反推，**不得**用「当前价 × 固定折扣」凑数；区间须给出可复现计算依据（分位、成本、约束、样本）。

**多情景目标价**：悲观=终点价 P10/P25（标注口径）、正常=P50、乐观=P75/P90。

> 注意：`P10` 是**持有期终点收益分布分位**，**不等于**持有期间最低价；止损参考必须结合 MAE、历史价格路径与波动率（见决策引擎规格），**禁止把 P10 直接当止损价**。

**数学示例（仅演示公式，非任何真实股票预测）**：
设 `P0=100, P50=108, r_min=5%, c_buy=0.08%, c_sell=0.18%`：
`P_buy_max = 108·(1-0.0018)/[(1.05)(1+0.0008)] ≈ 108·0.9982/1.05084 ≈ 102.6`。即若要求 5% 净收益且 P50 达 108，则买入价高于约 102.6 时预期净收益不足 5%。

---

## 5. 五模块详细设计（要点）

### 5.1 Layer 1 · 数据与特征工程
- 数据源：东财 push2his 前复权（可信兜底：腾讯 qfq）；财务/新闻（若接入须用**实际披露/发布时间**）。
- 特征分类：收益动量、均线/趋势、波动率(ATR/历史)、量价、形态、市场状态(HMM/指数)、量化评分、AI 评分、基本面、新闻事件。
- 每条特征 → `feature_snapshots(symbol, base_date, feature_version, features_json, available_at, source, data_asof)`。
- 缺失/异常/停牌：沿用 `data_adapter` 硬校验（ok=False 拒绝）；停牌按交易日历目标日 join、缺 K 线剔除。

### 5.2 Layer 2 · 多模型预测
- 标签：每个 horizon `N` 用「交易日历目标日 T+N 收盘」相对当前价的收益（`multi_horizon._forward_samples` 口径），按日期 join，缺 K 线剔除；train 标签必须已成熟。
- 训练/推理分离；每 `(model_id, horizon, model_version)` 独立产物 + `model_registry`/`model_training_runs` 记录。
- 详见 `MULTI_HORIZON_MODEL_STRATEGY.md`。

### 5.3 Layer 3 · 分布与诊断
- 统一 `prediction_output`：{quantiles P10/25/50/75/90, expected_return(口径显式), direction_prob(带 calibrated 标记), interval, uncertainty}。
- 诊断：Ridge 系数/残差、GBDT SHAP/重要性、Prediction 可靠性、GARCH 波动、HMM 状态、Feature 漂移（详见 `MODEL_DIAGNOSTICS_SPEC.md`）。

### 5.4 Layer 4 · 买入决策引擎
- 输入：Layer3 分布 + 现价 + 交易成本 + 用户风险收益约束 + 周期选择。
- 输出：买入区间、P_buy_max、悲观/中位/乐观目标价、预期净收益、目标达成概率、最大不利波动、止损参考、风险收益比、模型一致性、计算依据；门禁不满足→N/A。
- 详见 `BUY_DECISION_ENGINE_SPEC.md`。

### 5.5 Layer 5 · 回测与评估
- 滚动样本外（expanding/rolling walk-forward），重叠窗口 purge/embargo。
- 预测指标：MAE/RMSE/Direction/IC/RankIC/Pinball/Coverage/Calibration/Brier/vs Baseline。
- 策略指标：Gross/Net Return、Win Rate、Profit Factor、Max Drawdown、Sharpe、Turnover、Transaction Cost、Avg Holding、MAE/MFE。
- 详见 `IMPLEMENTATION_ROADMAP.md` 与 `DATABASE_AND_API_DESIGN.md`。

---

## 6. 与现有系统的复用关系（避免重复建设）

- **复用**：`multi_horizon` 六周期经验分布（作为 Historical Baseline）、`calibration/conformal`、`walk_forward` 点/分位指标、`mh_predictions/mh_outcomes`（预测记录与兑现）、`trading_calendar`、`trading_rules`、`data_adapter` 数据门禁、`repository` 任务/进度机制。
- **新增**：Ridge、多周期训练型模型、OOS 权重、买入决策引擎、模型诊断、策略回测、相关表与 API、五标签页前端。
- **不改动/不破坏**：既有 `statistical_mc` 主结果与既有 API 契约保持向后兼容，新能力以**新增**方式叠加。


---

## 7. Phase 1 交付更新（2026-12-15）

- Layer 1 数据流不变量正式落地：`feature_snapshots` 记录每次预测当时使用的特征与逐特征 `available_at`；`multi_horizon_labels` 记录每周期标签的目标交易日、价格来源、成熟状态与数据版本。
- PIT 门禁可执行：`strict_pit_eligible()` 综合校验特征可用时间/标签成熟/版本一致/数据版本证据/模式，不合格拒绝进入严格流程。
- 买入价格数学（§4 摘要）在 `app/prediction/decision/formulas.py` 以纯函数实现并测试（数学层，未实现引擎），详见 `BUY_DECISION_ENGINE_SPEC.md` §11。
