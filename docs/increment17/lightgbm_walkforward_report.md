# Increment 17 · LightGBM 受控 Walk-forward 研究报告

- run_id: `rsrch_896e3dc39c604bf2`  ·  strategy_version: `inc17_lgbm_v1`  ·  algorithm: `lgbm_quantile_v1`
- 耗时: 73.5s  ·  配置: {"universe": ["600000", "600519", "000001", "601318", "600036", "000002", "300750", "002415"], "horizons": [1, 3, 5], "mc_sims": 120, "pred_n_dates": 40, "refit_interval": 12, "n_estimators": 60}
- 隔离: {"tags": ["RESEARCH", "HISTORICAL_REPLAY"], "writes_production": false, "oos_eligible": false, "note": "研究样本，禁止计入正式 OOS/ELIGIBLE/STRICT_PRODUCTION"}

## 1. 数据覆盖

- 股票池 8 只，成功加载 8 只，跳过 0 只。
- 样本数（各模型，股票等权前总量）: {"statistical_mc": 864, "naive": 864, "lightgbm": 864}
- ⚠️ Survivorship Bias：股票池均为当前仍上市股票，不代表完整 A 股历史市场。

## 2. 模型准确性对比（close 点预测，股票等权）

| model | horizon | n | ew_MAE | ew_NMAE | ew_MAPE | ew_ret_MAE | ew_dir |
|---|---|---|---|---|---|---|---|
| statistical_mc | T+1 | 288 | 3.0167 | 0.01263 | 0.01263 | 0.01265 | 0.3889 |
| statistical_mc | T+3 | 288 | 5.0005 | 0.02175 | 0.02173 | 0.02181 | 0.3854 |
| statistical_mc | T+5 | 288 | 6.4616 | 0.02719 | 0.02719 | 0.02722 | 0.3819 |
| naive | T+1 | 288 | 2.9802 | 0.01264 | 0.01265 | 0.01266 | 0.3194 |
| naive | T+3 | 288 | 4.7523 | 0.02148 | 0.02148 | 0.02155 | 0.1667 |
| naive | T+5 | 288 | 6.1228 | 0.02654 | 0.02655 | 0.02653 | 0.1667 |
| lightgbm | T+1 | 288 | 3.0212 | 0.01307 | 0.01309 | 0.01310 | 0.3472 |
| lightgbm | T+3 | 288 | 5.2330 | 0.02218 | 0.02219 | 0.02222 | 0.3507 |
| lightgbm | T+5 | 288 | 8.4047 | 0.03141 | 0.03144 | 0.03130 | 0.3090 |

## 3. 区间质量对比（close，股票等权）

| model | horizon | cov80 | cov50 | width80 | relwidth80 | pinball |
|---|---|---|---|---|---|---|
| statistical_mc | T+1 | 0.7951 | 0.5035 | 8.0498 | 0.03931 | 1.09187 |
| statistical_mc | T+3 | 0.8889 | 0.5556 | 15.9084 | 0.07663 | 1.80419 |
| statistical_mc | T+5 | 0.8472 | 0.5556 | 21.1421 | 0.09753 | 2.33723 |
| naive | T+1 | 0.0347 | 0.0347 | 0.0000 | 0.00000 | 1.49012 |
| naive | T+3 | 0.0000 | 0.0000 | 0.0000 | 0.00000 | 2.37616 |
| naive | T+5 | 0.0035 | 0.0035 | 0.0000 | 0.00000 | 3.06142 |
| lightgbm | T+1 | 0.7014 | 0.4618 | 7.7011 | 0.03388 | 1.05456 |
| lightgbm | T+3 | 0.7188 | 0.4062 | 14.8685 | 0.06073 | 1.86888 |
| lightgbm | T+5 | 0.6840 | 0.3333 | 16.6848 | 0.07325 | 2.71542 |

> ⚠️ 覆盖率更高不必然更好：须同时看区间宽度与 Pinball Loss。

## 4. 路径极值（持有期最高/最低，core.evaluate_accuracy）

| model | horizon | pred_mfe | actual_mfe | mfe_bias | pred_mae | actual_mae | mae_bias |
|---|---|---|---|---|---|---|---|
| statistical_mc | T+1 | 0.0091 | 0.0111 | -0.0020 | 0.0098 | 0.0144 | -0.0046 |
| statistical_mc | T+3 | 0.0185 | 0.0208 | -0.0022 | 0.0177 | 0.0237 | -0.0059 |
| statistical_mc | T+5 | 0.0247 | 0.0275 | -0.0028 | 0.0242 | 0.0293 | -0.0051 |
| lightgbm | T+1 | 0.0103 | 0.0111 | -0.0007 | 0.0109 | 0.0144 | -0.0035 |
| lightgbm | T+3 | 0.0222 | 0.0208 | 0.0014 | 0.0193 | 0.0237 | -0.0043 |
| lightgbm | T+5 | 0.0294 | 0.0275 | 0.0019 | 0.0247 | 0.0293 | -0.0046 |

## 5. 逐周期裁定（LightGBM vs statistical_mc vs Naive）

- **T+1**: MAE — lgbm 3.0212 / mc 3.0167 / naive 2.9802 → lgbm<mc: False, lgbm<naive: False; pinball lgbm 1.05456 vs mc 1.09187 (lgbm<mc: True); cov80 lgbm 0.7014 / mc 0.7951; dir lgbm 0.3472 / mc 0.3889 / naive 0.3194
- **T+3**: MAE — lgbm 5.2330 / mc 5.0005 / naive 4.7523 → lgbm<mc: False, lgbm<naive: False; pinball lgbm 1.86888 vs mc 1.80419 (lgbm<mc: False); cov80 lgbm 0.7188 / mc 0.8889; dir lgbm 0.3507 / mc 0.3854 / naive 0.1667
- **T+5**: MAE — lgbm 8.4047 / mc 6.4616 / naive 6.1228 → lgbm<mc: False, lgbm<naive: False; pinball lgbm 2.71542 vs mc 2.33723 (lgbm<mc: False); cov80 lgbm 0.6840 / mc 0.8472; dir lgbm 0.3090 / mc 0.3819 / naive 0.1667

## 6. 结论（诚实回答 §八）

- LightGBM 点预测是否优于 statistical_mc（任一周期）: **False**
- LightGBM 点预测是否优于 Naive（任一周期）: **False**
- LightGBM 区间是否更有参考价值（pinball 优于 statistical_mc 任一周期）: **True**
- 表现较好的周期（按 NMAE 最小）: **T+1**
- 过拟合迹象: walk-forward 均为样本外；无随机打乱、无测试集调参。样本/股票数有限，结论仅供初步判断；不宜据此宣称统计显著。
- 是否建议继续接入 XGBoost: **否**（需 LightGBM 至少在点预测上同时优于 statistical_mc 与 Naive）
- 说明: 本轮为降规模真实数据受控对比（股票池 8 只、预测日约 40、周期 T+1/3/5）。当前股票池均为仍上市股票 → 存在 Survivorship Bias，不代表完整 A 股历史。

> 本报告由真实历史数据（qfq via tencent）Walk-forward 生成；区间为名义 P10–P90，未做共形校准；路径极值 P50 不等于止盈/止损成交概率，未据此强行套用路径止盈止损交易策略。
