# 模型诊断规格（MODEL DIAGNOSTICS SPEC）

> 规划文档。审计基准 SHA `0dc3ff21cf55e49d40294fc20b11d0875c41c5d3`。定义 **独立 Model Diagnostics 页面** 的全部诊断图、数据结构、统计定义与 UI 交互。
> **铁律**：所有图表必须来自**真实训练样本 / 验证样本 / 预测记录**；禁止用静态示例图替代真实数据。

---

## 0. 通用约定（每张图必须可追溯到真实数据）

每张诊断图的数据对象必须携带并在 UI 显示以下**数据溯源头**：

| 字段 | 含义 |
|---|---|
| `symbol` | 股票代码 |
| `base_date` | 基准日期（预测时点） |
| `horizon` | 预测周期 T+1..T+20 |
| `model_id` / `model_name` | 模型标识/名称 |
| `model_version` | 模型版本 |
| `sample_count` | 样本数量 |
| `sample_start` / `sample_end` | 样本时间范围 |
| `data_source` | 数据来源（如 eastmoney/tencent qfq） |
| `feature_version` | 特征版本 |
| `compute_note` | 计算方式（一句话口径） |
| `data_snapshot_id` | 数据快照 ID（对应 feature_snapshots） |

通用数据结构（后端返回，`model_diagnostics` 表/接口）：

```json
{
  "chart_id": "gbdt_feature_importance",
  "symbol": "600519", "base_date": "2026-12-10", "horizon": "T+5",
  "model_id": "lightgbm", "model_version": "v1",
  "provenance": {"sample_count": 640, "sample_start": "2024-01-02", "sample_end": "2026-12-09",
                 "data_source": "eastmoney_qfq", "feature_version": "v2", "data_snapshot_id": "fs-..."},
  "payload": { /* 见各图定义 */ },
  "empty": false, "reason": null
}
```

无数据/不可计算时返回 `empty=true` + `reason`（如「样本不足」「模型未训练」「该周期未启用」），前端显示空状态而非假图。

---

## A. Linear / Ridge 诊断

| 图 | chart_id | payload 结构 | 统计定义 |
|---|---|---|---|
| 特征-收益散点 + 拟合曲线 | `ridge_scatter_fit` | `{feature, x:[], y:[], fit_line:[{x,y}], r2}` | 单特征 x 对 T+N 收益 y，OLS 拟合；R²=1-SSE/SST |
| 回归系数图（含 95% CI） | `ridge_coef` | `{features:[], coef:[], ci_low:[], ci_high:[], intercept}` | 标准化系数 + 基于 (X'X)^-1·σ² 的标准误 → t 分布 CI |
| R² 摘要 | `ridge_r2` | `{r2, adj_r2, n, k}` | adj_r2 = 1-(1-R²)(n-1)/(n-k-1) |
| 残差分布 | `ridge_residual_hist` | `{bins:[], counts:[]}` | 残差 e=y-ŷ 直方图 + 正态参考 |
| 残差 vs 拟合值 | `ridge_resid_fitted` | `{fitted:[], resid:[]}` | 检查异方差/非线性 |
| 不同周期对比 | `ridge_horizon_compare` | `{horizons:[], r2:[], coef_top:{}}` | 各周期 R² 与主系数变化 |

## B. LightGBM / XGBoost 诊断

| 图 | chart_id | payload | 统计定义/来源 |
|---|---|---|---|
| Feature Importance | `gbdt_feature_importance` | `{features:[], gain:[], split:[]}` | 模型 `feature_importances_`（gain/split）；**真实训练产物**，不伪造 |
| SHAP Summary | `gbdt_shap_summary` | `{features:[], shap_matrix:[], sample_idx:[]}` 或 `{beeswarm:[{feature, values:[], shap:[]}]}` | 用 `shap.TreeExplainer` 对测试集计算；缺 shap 库则 empty+reason |
| SHAP Dependence | `gbdt_shap_dependence` | `{feature, feat_values:[], shap_values:[], interact_feature}` | 单特征 SHAP 值 vs 特征值 |
| SHAP Waterfall（单股） | `gbdt_shap_waterfall` | `{base_value, contributions:[{feature, value}], output}` | 单样本预测分解 |
| 单股预测贡献 | `gbdt_local_contribution` | `{symbol, base_value, top_features:[{f,v}]}` | 该股当前预测的特征贡献 |
| 周期特征重要性对比 | `gbdt_horizon_importance` | `{horizons:[], top_features:[], matrix:[]}` | 各周期 Top-K 重要性热力 |

> 依赖：`shap` 为**可选**；未安装则该组返回 `empty=true, reason="shap 未安装"`，**绝不用伪造数值填充**。

## C. Prediction 诊断

| 图 | chart_id | payload | 统计定义 |
|---|---|---|---|
| Predicted vs Actual | `pred_scatter` | `{pred:[], actual:[], y=x}` | 收盘 P50 vs 实际；对角线为完美线 |
| 残差分布 | `pred_residual_hist` | `{bins:[], counts:[]}` | e=actual-pred |
| 残差 vs 拟合 | `pred_resid_fitted` | `{fitted:[], resid:[]}` | — |
| Prediction Interval Coverage | `pred_pi_coverage` | `{nominal:[0.5,0.8], empirical:[], width:[]}` | 经验覆盖率 = P(p10<=a<=p90) |
| Quantile Calibration | `pred_quantile_calib` | `{quantiles:[], observed_freq:[], ideal:[]}` | 各分位预测频率 vs 名义 q（应≈对角线） |
| Probability Reliability Diagram | `pred_reliability` | `{prob_bins:[], pred_mean:[], obs_freq:[], brier}` | 概率分箱：预测均值 vs 实际频率；Brier=mean((p-y)²) |

## D. GARCH / EGARCH 诊断

| 图 | chart_id | payload | 定义 |
|---|---|---|---|
| 历史收益波动率 | `garch_hist_vol` | `{dates:[], ret:[], rolling_vol:[]}` | 滚动(如20日)标准差 |
| 预测条件波动率 | `garch_cond_vol` | `{dates:[], cond_vol:[]}` | 模型 `.forecast` 条件方差开方 |
| 实际 vs 预测波动率 | `garch_vol_compare` | `{dates:[], realized:[], predicted:[]}` | 已实现波动 vs 上一步预测 |
| 波动率残差诊断 | `garch_resid` | `{standardized_resid:[], acf:[]}` | 标准化残差 e/σ 与自相关 |

## E. HMM 诊断

| 图 | chart_id | payload | 定义 |
|---|---|---|---|
| 当前市场状态 | `hmm_current_state` | `{latest_state, state_name}` | `predict_proba` 末行 argmax |
| 各状态概率 | `hmm_state_probs` | `{states:[], probs:[]}` | 当前时刻后验概率 |
| 状态转移矩阵 | `hmm_transmat` | `{matrix:[[...]], states:[]}` | `transmat_` |
| 各状态收益/风险分布 | `hmm_state_dist` | `{states:[], mean_ret:[], vol:[], count:[]}` | 按 Viterbi 状态分组统计 |
| 状态识别稳定性 | `hmm_stability` | `{dates:[], state:[], switch_count}` | 状态切换频率 |

## F. Feature 诊断

| 图 | chart_id | payload | 定义 |
|---|---|---|---|
| 特征相关性矩阵 | `feat_corr` | `{features:[], matrix:[[...]]}` | Pearson 相关 |
| 特征分布 | `feat_dist` | `{feature, bins:[], counts:[]}` | 单特征直方图 |
| 特征漂移 | `feat_drift` | `{feature, train_mean, recent_mean, psi}` | PSI=(p-q)·ln(p/q) 求和 |
| 特征-目标关系 | `feat_target_rel` | `{feature, ic, rank_ic, scatter}` | Spearman/Pearson 相关 |
| 周期有效性对比 | `feat_horizon_ic` | `{horizons:[], ic:[], rank_ic:[]}` | 各周期 IC/RankIC |

---

## G. UI 交互设计

- **筛选栏**：股票代码、模型、周期、基准日期区间、数据来源；切换即重新请求真实数据。
- **分组 Tab**：A 线性 / B 树模型 / C 预测 / D 波动 / E 状态 / F 特征。
- **数据溯源条**：图上方固定显示 symbol/base_date/horizon/model/version/sample_count/sample 区间/来源/计算方式/data_snapshot_id；点击可查看所用样本 ID 列表。
- **空/失败状态**：模型未训练、样本不足、依赖缺失、周期未启用 → 明确文案 + 原因，不渲染假图。
- **交互**：hover 显示数值；Feature Importance 支持排序；SHAP beeswarm 支持按特征过滤；所有图支持导出 PNG（前端 canvas）。
- **性能**：SHAP/诊断按需在后台任务计算并缓存到 `model_diagnostics`（键=model+version+symbol+horizon+data_snapshot_id），避免每次重算。

## H. 验收标准

- 每个图表均带完整 provenance，且 provenance 与后端真实样本一致（抽样核对）。
- 缺库/缺数据时显示空状态+原因，**不存在任何硬编码示例数组**。
- Ridge 系数/CI、GBDT 重要性/SHAP、Prediction 覆盖/可靠性、GARCH/HMM 诊断、Feature 漂移均可复现（同一 data_snapshot_id 结果一致）。
