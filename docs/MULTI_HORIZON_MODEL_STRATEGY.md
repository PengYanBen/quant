# 多周期模型策略（MULTI_HORIZON_MODEL_STRATEGY）

> 规划文档。审计基准 SHA `0dc3ff21cf55e49d40294fc20b11d0875c41c5d3`。定义「六周期 × 模型」的适配矩阵、训练/预测目标、OOS 验证与 Ensemble 策略。

---

## 1. 六周期定义（来自 `app/prediction/horizons.py` 实际配置）

| 周期 | trading_days | flat_threshold | minimum_training_samples | 标签定义 |
|---|---|---|---|---|
| T+1 | 1 | 0.005 | 120 | close_to_close_return |
| T+2 | 2 | 0.007 | 120 | close_to_close_return |
| T+3 | 3 | 0.009 | 110 | close_to_close_return |
| T+5 | 5 | 0.011 | 100 | close_to_close_return |
| T+10 | 10 | 0.016 | 80 | close_to_close_return |
| T+20 | 20 | 0.022 | 60 | close_to_close_return |

> 标签 = `目标日(T+N交易日)收盘 / 基准日收盘 - 1`；目标日由 `trading_calendar.next_trading_day` 计算，按日期 join 个股 K 线，目标日缺 K 线（停牌/缺行）或标签未成熟 → 该样本剔除（沿用 `multi_horizon._forward_samples` 口径）。**所有周期标签必须分别成熟，不得混用。**

---

## 2. 模型 × 六周期适配矩阵

✅=直接可用/需扩展训练；⚙=需新增多周期训练；🟡=仅作风险/状态（跨周期通用但不产收益）；❌=不适用。

| 模型 | 收益预测 | 风险/波动 | 市场状态 | T+1 | T+2 | T+3 | T+5 | T+10 | T+20 | 现状 |
|---|---|---|---|---|---|---|---|---|---|---|
| Ridge / Linear | ✅ | – | – | ⚙ | ⚙ | ⚙ | ⚙ | ⚙ | ⚙ | **缺失，需新增** |
| LightGBM | ✅ 分位 | – | – | ✅(现仅T+1) | ⚙ | ⚙ | ⚙ | ⚙ | ⚙ | 仅 T+1，需扩展到六周期 |
| XGBoost | ✅ 分位 | – | – | ✅(现仅T+1) | ⚙ | ⚙ | ⚙ | ⚙ | ⚙ | 同上 |
| ARIMA | ✅ 基准 | – | – | ✅ | ⚙ | ⚙ | ⚙ | ⚙ | ⚙ | 现 T+1 点预测，扩展为各周期序列基准 |
| GARCH / EGARCH | – | 🟡 条件波动 | – | 🟡 | 🟡 | 🟡 | 🟡 | 🟡 | 🟡 | 现 T+1 波动；**不产收益**，风险输入给决策/止损 |
| HMM | – | – | 🟡 状态概率 | 🟡 | 🟡 | 🟡 | 🟡 | 🟡 | 🟡 | 现 3 状态；**不产收益**，作为状态条件特征/regime 分组 |
| Ensemble | ✅ 融合收益 | – | – | ⚙(OOS权重) | ⚙ | ⚙ | ⚙ | ⚙ | ⚙ | 现等权、样本混合；需 OOS 权重表 |
| Historical Baseline | ✅ 经验分布 | – | – | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 已支持六周期（`multi_horizon`） |

**结论**：当前只有 `Historical Baseline` 覆盖六周期；收益类模型（Ridge/LGBM/XGB/ARIMA/Ensemble）需**按 horizon 建立训练与标签**；GARCH/HMM 仅作风险/状态输入。

---

## 3. 每个模型的训练与预测目标（规划）

| 模型 | 训练目标（标签） | 预测目标 | 每周期独立 | 备注 |
|---|---|---|---|---|
| Ridge/Linear | `y = T+N收益`（对特征做标准化） | 点预测 + 系数/CI | 是 | 提供可解释基准与方向（符号） |
| LightGBM | 分位回归：对 `y_{T+N}` 训练 P10/25/50/75/90 | 分位预测 | 是 | 分位单调重排（`_common.build_price_targets`） |
| XGBoost | 同上（独立对照） | 分位预测 | 是 | 与 LGBM 并列，不预设更优 |
| ARIMA | `logret` 序列，按 horizon 做多步/滚动预测 | 收益点/分布基准 | 是 | 与 ML 对比基准 |
| GARCH/EGARCH | 收益方差（GARCH(1,1)/EGARCH(1,1,1)） | 条件波动率/风险区间 | 跨周期 | 作为决策的风险/止损输入 |
| HMM | 收益+绝对收益观测，3 状态 | 状态概率/转移矩阵 | 跨周期 | 作为 regime 特征/分组维度 |
| Ensemble | 依成员 OOS 表现加权 | 融合分布 | 是 | 权重见 §5 |
| Historical Baseline | 历史 `T+N` 收益经验分布 | 分位+无条件频率 | 是 | 对照基准，非条件预测 |

**模型元数据（每个 `(model_id, horizon, model_version)` 必记录）**：`model_id, model_version, horizon, training_start, training_end, training_sample_count, feature_count, training_timestamp, prediction_timestamp, data_snapshot_id, feature_version, model_parameters, prediction_output, validation_status, validation_metrics`。（当前 `persistence` 仅部分记录：model_version/data_asof/feature_version/指纹；缺 training 窗口、feature_count、validation_metrics 结构化登记 → 见 `DATABASE_AND_API_DESIGN.md`。）

---

## 4. OOS 验证策略

1. **纯时间顺序滚动样本外**（expanding 或 rolling walk-forward）：训练/校准窗口严格早于测试窗口，测试逐日（或逐周期步长）推进。
2. **重叠标签隔离**：对 `T+N`（N>1）相邻前向窗口重叠，训练集与测试集之间施加 **Purge（训练标签成熟期不得越过测试起点）** 与 **Embargo（测试窗之后留缓冲）**，避免信息泄漏。
3. **Purge/Embargo 规则**：设测试起点 `t0`，则训练样本的标签成熟日必须 `<= t0 - embargo`；`embargo = max(N_i)` 交易日。
4. **每模型每周期独立评估**：MAE/RMSE/Direction/IC/RankIC/Pinball/Coverage/Brier，并与 Historical Baseline 比较。
5. **不达标即降级**：样本不足/训练失败/分位交叉超阈值/区间覆盖严重偏离 → `validation_status = failed/insufficient`，该模型该周期不进入决策主输出（可并列展示为「不可用/低置信」）。

---

## 5. 模型选择与 Ensemble 策略（OOS 驱动）

- **成员池**：Ridge、LightGBM、XGBoost、ARIMA（收益类）+ Historical Baseline（对照）。GARCH/HMM 不进收益融合（进风险/状态通道）。
- **权重确定（严禁测试集调参）**：在**独立 OOS 集**上，按各成员对目标周期收益分布的样本外表现（首选负 Pinball / 负 MAE，或对数分数）用**加权/逆误差/约束最小化**确定权重；权重表落 `model_registry`/`prediction_distributions`，可复现、可追溯。
- **融合方法**：沿用 `ensemble` 的**样本级分布混合**（`distribution_mixture_samples`），按 OOS 权重对各成员分布抽样后重算 P10..P90；成员<2 时退化为单模型并标注。
- **诚实原则**：不预设融合更优；仅当融合在 OOS 上稳定优于最佳独立模型时才作为主输出，否则并列展示（沿用现有 `compare` 的 verdict 数据裁定）。
- **概率**：方向概率必须**校准后**才展示（Isotonic/Platt/Beta + 可靠性曲线 + Brier）；未校准仅显示为「历史频率/未校准分数」。

---

## 6. 验收标准（本策略落地判据）

- 六周期 × {Ridge,LGBM,XGB,ARIMA} 均有独立训练产物与 OOS 指标；GARCH/HMM 有波动/状态诊断。
- Ensemble 权重来自独立 OOS，且提供「是否优于最佳独立模型」的数据裁定与证据。
- 每个 `(model, horizon)` 的 `validation_status` 明确（passed/failed/insufficient），未通过者不进入决策主输出。
- Purge/Embargo 生效可验证（构造重叠标签污染用例，隔离后指标变化被记录）。


---

## 7. Phase 1 交付更新（2026-12-15）

- 六周期**标签系统已实现**：`label_engine.compute_labels` 用交易日历确定 `target_date = next_trading_day(anchor, N)`，产出 `raw/adjusted_return`、`label_status`(pending/mature/unavailable/invalid)、`label_available_at`、`price_data_version`、`calculation_version`。
- 成熟度：仅 `mature` 可进入训练（`pit_validation.select_training_labels`）；六周期独立成熟。
- 该标签体系即 Phase 2「每模型×每周期独立训练」的标签源（待 Phase 2 接入 Ridge/LGBM/XGB/ARIMA 六周期训练与 OOS 权重）。
