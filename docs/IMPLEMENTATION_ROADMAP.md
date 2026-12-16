# 实施路线图（IMPLEMENTATION ROADMAP）

> 规划文档。审计基准 SHA `0dc3ff21cf55e49d40294fc20b11d0875c41c5d3`。给出完整开发阶段、每阶段任务/文件范围/依赖/风险/验收标准，以及「完整开发顺序」与「需用户确认事项」。
> **本轮（Phase 0）只交付审计与规划文档，不改业务代码。**

---

## 0. 阶段总览与依赖

```
Phase0 审计+规划(本轮, docs) 
   └─▶ Phase1 Layer1 特征快照 + 多周期标签
          └─▶ Phase2 Layer2 Ridge + 多周期训练 + 模型注册
                 └─▶ Phase3 Layer3 统一分布 + 概率校准 + 诊断数据
                        └─▶ Phase4 Layer4 买入决策引擎
                               └─▶ Phase5 Layer5 回测指标 + 策略净收益
                                      └─▶ Phase6 API 补全
                                             └─▶ Phase7 前端五标签页 + 诊断页
                                                    └─▶ Phase8 CI/测试/文档/验收
```
（Phase1~5 为后端能力，Phase6 贯通 API，Phase7 前端，Phase8 收口。Phase2/3/4/5 可部分并行，但 Phase4 决策依赖 Phase3 分布，Phase5 评估依赖 Phase2/3/4。）

---

## Phase 0 · 审计与规划（✅ 本轮）
- **任务**：代码审计、架构分析、7 份设计文档（本目录）、GitHub 提交。
- **文件范围**：`docs/*.md`（7 份）。
- **验收**：7 文档齐全、基于真实源码、含 SHA；提交 main。**不改业务代码。**

## Phase 1 · Layer1 数据与特征（PIT 证据链 + 多周期标签）
- **任务**：
  1. 新增 `feature_snapshots` 表 + 写入逻辑（逐特征 `available_at`、`data_snapshot_id`、`feature_version`）。
  2. `feature_engineering.build_labels` 扩展为**多周期标签**（T+1..T+20，按交易日历目标日 join，缺 K 线剔除、成熟校验）。
  3. （可选）接入量化评分/AI 评分/基本面/新闻（仅当数据源支持，含实际披露/发布时间）。
- **文件**：`app/prediction/feature_engineering.py`、新增 `app/prediction/features/snapshot.py`、`mh_repository.py`/`repository.py`（建表）、迁移脚本。
- **依赖**：无（首层）。
- **风险**：多周期标签成熟度/停牌处理易错 → 复用 `multi_horizon._forward_samples` 口径 + 单测覆盖。
- **验收**：特征快照可溯源到 `available_at`；严格 PIT 只用 ≤base_date 特征；六周期标签分别成熟且缺行剔除有测试。

## Phase 2 · Layer2 多模型（Ridge + 多周期训练 + 模型注册）
- **任务**：
  1. 新增 Ridge/Linear（可解释基准，系数/CI/R²）。
  2. LightGBM/XGBoost/ARIMA 由「仅 T+1」扩展到**六周期独立训练**（标签来自 Phase1）。
  3. GARCH/EGARCH/HMM 保持风险/状态职责（不进收益融合）。
  4. `model_registry`/`model_training_runs` 落库；训练/推理分离（沿用 `persistence`）。
  5. Ensemble 权重**OOS 驱动**（禁用测试集调参）。
- **文件**：`models/runner.py`、`models/machine_learning/gbdt.py`、`models/statistical/*`、新增 `models/linear/ridge.py`、`models/ensemble/ensemble.py`、`models/persistence.py`、`service.py`、相关 repository。
- **依赖**：Phase1。
- **风险**：多周期训练成本高、过拟合、分位交叉 → 分位单调重排 + 样本下限 + walk-forward 校验。
- **验收**：六周期×{Ridge,LGBM,XGB,ARIMA} 均有独立产物与 OOS 指标；Ensemble 权重来自 OOS；训练失败透明标注。

## Phase 3 · Layer3 统一分布 + 概率校准 + 诊断数据
- **任务**：
  1. 统一 `prediction_distributions`（分位+expected_return(口径)+direction_prob(校准标记)+uncertainty）。
  2. 方向概率**校准**（Isotonic/Platt/Beta + 可靠性曲线 + Brier）。
  3. 诊断数据生产（Ridge/GBDT-SHAP/Prediction/GARCH/HMM/Feature），落 `model_diagnostics`（键含 data_snapshot_id）。
- **文件**：`calibration/*`、新增 `app/prediction/distribution.py`、`app/prediction/diagnostics/*`、`models/persistence.py`。
- **依赖**：Phase2。
- **风险**：SHAP 依赖可选（缺库需空态）；校准需独立样本外。
- **验收**：分布对象字段齐全且区分「历史频率/校准概率」；诊断图来源真实、可复现；SHAP 缺库时显式空态。

## Phase 4 · Layer4 买入决策引擎（核心）
- **任务**：实现 `BUY_DECISION_ENGINE_SPEC.md`：买入区间/最高买入价/多情景目标价/净收益(成本)/目标达成概率/最大不利波动/止损参考/风险收益比/模型一致性/N/A 七门禁；落 `buy_decision_snapshots`；参数调整触发重算。
- **文件**：新增 `app/prediction/decision/engine.py`、`decision/__init__.py`、repository（决策表）。
- **依赖**：Phase3（分布）。
- **风险**：公式口径/成本模型/止损定义易错 → 单元测试对照手算示例（§8）。
- **验收**：手算示例一致；七门禁各有用例；区间/止损/风险收益比可追溯；无「固定折扣」。

## Phase 5 · Layer5 回测与评估
- **任务**：
  1. 补 IC/RankIC、WF 内 Brier、概率校准指标。
  2. Purge/Embargo（重叠标签隔离）。
  3. 策略回测（含佣金/印花税/滑点/涨跌停/成交约束）→ Gross/Net Return、Win Rate、Profit Factor、MaxDD、Sharpe、Turnover、Average Holding、MAE/MFE，落 `strategy_backtest_*`。
  4. 按模型/周期/regime/股票/模式/策略多维评估。
- **文件**：`backtest/walk_forward.py`、`backtest/compare.py`、新增 `backtest/strategy.py`、repository。
- **依赖**：Phase2/3/4。
- **风险**：交易成本与 T+1/涨跌停约束复杂；重叠窗口污染 → 强制 purge/embargo 并记录。
- **验收**：指标齐全且可复现；净收益与手算一致；purge/embargo 有污染对照用例。

## Phase 6 · API 补全
- **任务**：实现 `DATABASE_AND_API_DESIGN.md` §5：buy-decision/model-registry/model-diagnostics/backtest-strategy/feature-snapshot；统一封装/错误码/分页。
- **文件**：`multi_horizon_api.py`/新增 `decision_api.py`、`diagnostics_api.py`。
- **依赖**：Phase2~5。
- **风险**：Schema 稳定性/分页/错误码一致。
- **验收**：OpenAPI 明确 Schema；N/A 与错误码分流；分页正确。

## Phase 7 · 前端五标签页 + 诊断页
- **任务**：`prediction.html/js` 升级为五标签页：**Buy Decision（默认首页，参数可调触发重算）**、**Model Arena（模型×六周期矩阵）**、**Model Diagnostics（真实诊断图）**、**History & Evaluation（记录/兑现/评估，A/B 隔离）**、**Configuration & Data（参数/版本/数据源/费用/窗口）**。
- **文件**：`web/templates/prediction.html`、`web/static/js/prediction.js`、新增 `prediction_diagnostics` 页、`app.css`（scoped）。
- **依赖**：Phase6 API。
- **风险**：无 Chromium 无法像素级验收 → 用渲染/契约/替代浏览器验证，如实标注。
- **验收**：五标签可用；参数调整真实重算；诊断图从真实接口取数；深浅色/窄屏兼容。

## Phase 8 · CI / 测试 / 文档 / 验收收口
- **任务**：全量 `pytest`、`prediction_selftest`、`node --check`；新增各阶段单测与 API 集成测试；更新实现文档；CI 保持三 job 绿。
- **验收**：全绿；文档与代码一致。

---

## 1. 完整开发顺序（推荐）

Phase0 → Phase1 → Phase2 → Phase3 → Phase4 → Phase5 → Phase6 → Phase7 → Phase8。
（若资源允许，Phase2 与 Phase3 部分并行；Phase4 必须等 Phase3 分布稳定；Phase7 必须等 Phase6 API。）

## 2. 各阶段通用验收标准

- 只新增、不破坏旧功能；旧测试保持通过。
- 任何预测/决策/指标均可追溯到真实数据（sample/data_snapshot_id/feature_version）。
- 无法验证处显式标注 N/A/原因，禁止伪造。
- 每阶段提交前跑全量 `pytest` + `node --check` + `prediction_selftest`。

## 3. 需用户确认事项（阻断性决策点）

1. **数据源范围**：是否接入基本面（财务按披露时间）/新闻（按发布时间）？若无权威逐日源，相关特征与 PIT 证据链将标注「不可用」，不强行纳入。
2. **交易成本假设默认值**：佣金率、印花税（当前 A 股卖出 0.05%）、滑点默认值，以及是否可配置。
3. **风险约束默认值**：`r_min`、`dd_max`、`rr_min` 的默认档位。
4. **模型范围优先级**：是否先做 Ridge+LightGBM+XGBoost+ARIMA 六周期，GARCH/HMM 仅诊断（建议是）。
5. **训练算力/时限**：多周期×多模型训练窗口与频率（daily_refit 成本高）。
6. **是否允许放宽 `PREDICTION_MAX_STOCKS`** 以支撑「全市场选股」（当前默认 20）。
7. **SHAP 依赖**是否纳入 `requirements-prediction.txt`（影响诊断页 B 组）。

## 4. 风险登记（Top）

| 风险 | 影响 | 缓解 |
|---|---|---|
| 多周期训练过拟合/泄漏 | 预测不可信 | 严格 walk-forward + purge/embargo + 独立 OOS |
| 方向概率偏差 | 决策误导 | 校准 + 可靠性/Brier；未校准显式标注 |
| 交易成本/涨跌停/停牌建模偏差 | 策略净收益失真 | 明确成本模型 + 状态规则 + 压力测试 |
| 数据源 PIT 证据不足（财务/新闻） | 严格 PIT 不成立 | 标注不可用/降级，不宣称完整可靠 |
| 本机无 Chromium | 视觉验收缺失 | 渲染/契约/替代浏览器验证 + 如实报告 |


---

## 5. Phase 1 完成状态（2026-12-15）

- **Phase 1（Feature Snapshots + Multi-Horizon Labels）已完成**：交付 `label_engine.py`、`feature_snapshot.py`、`pit_validation.py`、`phase1_store.py`（4 表迁移/回滚）、`phase1_api.py`（API）、`decision/formulas.py`（§9 数学修订）+ 6 个测试文件（40 tests）。全量 132 passed。
- 详见 `docs/PHASE1_IMPLEMENTATION_REPORT.md`。
- **Phase 2 开始前依赖**：以 `multi_horizon_labels`（仅 mature）为训练标签源、`feature_snapshots` 为特征源、`pit_validation` 为准入闸门；风险：purge/embargo 未实现、财务/新闻 PIT 未接入、数据版本为追溯标识非内容快照。


---

## 增量 12.2 小结与增量 13 路线（2026-12-16）

### 12.2 已交付（工程能力）
- P0-01 统一预测事件时间（`PREDICTION_SIGNAL_TIME`=15:05、持久化 `prediction_at`、训练优先用真实预测时间）；
- P0-02 本地采集证据 `local_capture_evidence`（哈希重算校验，与 vendor 区分）；
- P0-03 采集→快照→成熟标签→训练证据链全链路关联（`local_capture_evidence_id`）；
- P0-04 Strict PIT 五类加固 + 状态口径分离；
- P1-01 调度器停止诚实化；P1-02 时间字段统一为 timeutil（Asia/Shanghai）。

### 增量 13：买卖决策引擎（下一阶段，本次仅规划）
> 产品是**买卖决策**（买入价区间/最高买价/卖出价/净收益/风险），不是模型涨跌百分比。复用 `app/prediction/decision/formulas.py`（`solve_buy_range/build_exit_plan/order_buy_cost/order_sell_proceeds/order_net_pnl/feasible_stop_order/_scenarios`），禁止重造公式。

1. **buy_decision service**：输入（现价+行情时间、所选周期、各模型分位、样本外验证/校准状态、波动率、MAE/MFE、模型一致性、真实成本、板块/ST/涨跌停规则、资金/股数、最低目标净收益率、最大可承受亏损、风险收益比约束）→ 输出（推荐周期及理由、合理买入区间、最高可接受买价、建议买入价及依据、低于目标时的等待条件、当前价是否已无优势）。
2. **sell_decision service**：P10/P25/P50/P75/P90 目标价、首选卖出价、止盈价、止损参考价（依真实路径 MAE/波动/最大亏损，修复 `solve_buy_range` 中 `mae_pctl` 固定 0.0）、双边成本保本价、持有期限/时间退出、各价位净收益/净利润、最大不利波动与风险收益比。**P10 是持有期终点收益分位，不等于最低价；止损用真实路径 MAE。**
3. **数据**：新表 `buy_decision_snapshots`（decision_id/symbol/base_time/prediction_snapshot_id/model_ver/feature_ver/horizon/cost_ver/rule_ver/risk_params/formula_ver/calc_trace/buy_range/max_buy/primary_sell/stop/breakeven/net_return/max_adverse/status(OK/NA/BLOCKED)/reason）。每次决策必落库，可解释可复算可回测。
4. **API**（向后兼容新增）：`POST /decision/buy`、`/decision/sell`、`/decision/full`、`GET /decision/{id}`、`GET /decision/history`。
5. **UI**：预测中心「买卖决策」卡片；数据/成本/规则不足→显示 N/A/BLOCKED 原因，不显示貌似精确推荐价。
6. **真实交易回测**（不以 MAE/RMSE/方向准确率充当策略证据）：真实成交价、双边佣金(含最低佣金)、印花税、过户费、滑点、整手约束、涨跌停/停牌/ST/上市初期规则、止盈止损触发顺序(同日高低双触发保守处理)、超期时间退出；输出总/年化收益、净利润、胜率、盈亏比、Profit Factor、最大回撤、Sharpe、平均持有、交易次数、MAE/MFE、分市场状态表现；严格区分 `fixture_backtest` 与真实 Strict PIT 回测。

### 验收前置（强依赖 12.2）
真实 PIT 样本可稳定累积（需授权采集）→ 成熟标签 → Strict PIT 训练集 PASS → 预测分位数/校准 → 买卖决策引擎；任一环缺证据 → 决策输出 BLOCKED。


---

## 增量 13（2026-12-16，基线 31f8eba）：买卖决策引擎（fixture 级已落地）

**已交付（工程能力，复用 `decision/formulas.py`）**：`decision/schemas.py`、`risk_analyzer.py`、`horizon_selector.py`、`decision_builder.py`（买入/卖出/解释）、`decision_service.py`（校验→风险→买卖→周期选择→解释→持久化）、`decision_repository.py`（`buy_decision_snapshots` 33 字段）、`decision_api.py`（`/api/prediction/decision/{full,buy,sell,history,id,horizons}`）。
- 买入区间反向求解（涨跌停带内逐 tick，满足 P50 净收益≥r_min / 最大亏损 / 净RR / 止损可执行(含真实MAE) / 整手·资金）；P10 悲观情景超最大可接受亏损→NA 拒绝推荐。
- 执行性仅在「真实成本证据 + 市场规则证据确认 + 资金/整手/tick + 求解器复算」全通过时 OK，否则 ESTIMATE_ONLY/INSUFFICIENT/BLOCKED。
- 修复 P1-01（MAE 真实纳入，不再固定 0）、P0-03（本地证据字段级严格校验，去除宽泛回退）。

**下一轮（Increment 14 建议）**：
1. `prediction_events` 预测事件表 + 真实 `prediction_at` 截止注入 PIT（补 P0-01/P0-02）。
2. 前端预测中心五区（周期比较/买入/卖出/收益风险/决策依据），消费 `/decision/full`；无资格整区 BLOCKED。
3. 真实交易策略回测引擎（成交价/双边成本/涨跌停/停牌/ST/T+1/止盈止损顺序/时间退出；输出收益·胜率·盈亏比·PF·回撤·Sharpe·MAE/MFE）；区分 fixture / historical_non_pit / strict_pit 回测。
4. 授权长期采集积累真实 Strict PIT → 生产训练资格 → 正式买卖推荐（此前一律 BLOCKED）。

**真实数据状态**：真实行情 0、Strict PIT 样本 0、生产模型资格/正式买卖推荐/真实回测 全部 BLOCKED（未用 fixture 冒充生产）。
