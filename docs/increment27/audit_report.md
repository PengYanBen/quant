# Increment 27 — 预测页面空数据根因审计与最小闭环修复（审计报告）

- 基准：Increment 26.3.1，commit `45af8de54f0d2045c8f70f610539e8cfb4933de7`
- 分支：`increment13.9b-calibration-oos-closedloop`
- 结论：**未发现实际代码缺陷**。页面空值均为「正确的诚实状态」（NO_PREDICTION / OOS 样本不足 / 设计上无入场价值模型 / 真实预测 0 收益）。按 §六「未发现实际代码缺陷不得为完成任务改代码」，**本轮仅新增本审计报告与真实证据，不修改任何业务/前端代码**。
- 浏览器像素级 E2E：**NOT RUN**（本机 linux/arm64 无 Chrome/Chromium，且不支持自动下载；按约束不以 API 测试冒充浏览器 E2E）。真实"应用接口"端到端通过 FastAPI ASGI（TestClient）实测。

## 一、真实端到端（真实应用接口，股票 600000，资金 30000）

证据文件：`docs/increment27/center_600000.json`（决策中心 /center 真实响应）、`docs/increment27/multihorizon_600000.json`（多周期预测任务真实结果）、`docs/increment27/audit_run.log`（端到端运行日志）。

### 1) 决策中心 `/api/prediction/decision/center?symbol=600000&capital=30000` → HTTP 200
- 当前价 10.64（quote_time 2026-12-22T16:11:58，LATEST_MARKET_QUOTE）
- 采纳：statistical_mc（ESTIMATE），decision_basis=statistical_baseline_only，verification_grade=UNCALIBRATED_NOMINAL
- 各模型状态：statistical_mc=ESTIMATE；lightgbm/xgboost/arima/garch/hmm/ensemble 全部 **NO_PREDICTION**
- `model_reliability.status=BLOCKED`（无合格真实 OOS 样本 ELIGIBLE=0）；`actual_performance` 全 None

### 2) 多周期预测 `/api/prediction/multi-horizon/task`（POST→轮询→done）→ HTTP 200
- 600000 err=None；T+1/T+3/T+5 均 `model_status=ok`，expected_return=0.0，ret_lower/upper、pred_target、mfe/mae、样本数(~1400)、calib=True 均返回
  - T+1 目标日 2026-12-23：ret[-1.73%, +1.63%]，target=10.64，samples=1459
  - T+3 目标日 2026-12-25：ret[-3.04%, +2.77%]，samples=1415
  - T+5 目标日 2026-12-29：ret[-3.88%, +3.48%]，samples=1390

### 3) 关键根因验证（代码证据）
- `prediction_events.list_prediction_events()` 全表 = **0 条**（非"被错误过滤"，而是**尚未产生前向预测事件**）→ ML 模型 NO_PREDICTION 是真实状态。
- `multi_horizon.py`：`expected_return = p50 = float(np.quantile(rets, 0.5))`，`target_price = base_close*(1+expected_return)` → 0.0 是**真实历史收益中位数≈0**（该统计基线无方向性edge），非空、非bug。
- OOS：真实前向 ELIGIBLE 样本=0 → `actual_performance`/`model_reliability` 为空（等待标签成熟），未放宽任何门禁。

## 二、逐字段审计表
| 字段 | 后端来源 | 是否有数据 | 为空原因 | 是否修复 | 验证证据 |
|---|---|---|---|---|---|
| 当前价格 10.64 / 报价时间 | em 实时报价 f43/f86 + qfq 日线 | 有 | - | - | center.quote |
| 预测收盘价 P10/P50/P90（T+1 10.472/10.64/10.829…） | statistical_mc 蒙特卡洛路径 | 有 | - | - | horizons.T+1.quantiles.close |
| 预测最高价/最低价 | statistical_mc 路径 high/low | 有 | - | - | quantiles.high/low |
| 合理买入下限 | decision_builder.build_buy | **无** | 设计缺"入场价值/成交概率模型"（by design，如实置空） | 否（by design） | buy.reasonable_buy_low=None |
| 最高可接受买入价 | build_buy 反向求解 | 有 | - | - | T+1 10.33 / T+3 10.15 / T+5 10.03 |
| 目标卖出价/止盈1/止盈2 | build_sell（P50/P75/P90 终点情景） | 有 | - | - | T+5 10.664 / 10.878 / 11.083 |
| 止损价 | build_sell stop_ref | 有 | - | - | T+5 9.4459 |
| 保本卖出价 | build_sell 覆盖双边成本 | 有 | - | - | T+5 10.06 |
| 交易成本（佣金/印花税/过户费/滑点） | TradingCostConfig(server_managed_default) | 有 | - | - | calc_trace.cost / cost_breakdown |
| 预期净收益金额/率（T+5 +6.11%） | order_net_pnl | 有 | - | - | buy.net_return |
| 潜在亏损（-6.75% / 2024 元） | 止损距离 | 有 | - | - | overview.potential_loss_rate / buy.loss_amt |
| 风险收益比（1.015） | risk_analyzer | 有 | - | - | buy.net_rr |
| 模型历史表现 MAE/MFE | oos_evaluation.aggregate（仅 ELIGIBLE） | **无** | 真实前向 OOS 样本=0，等标签成熟 | 否（不可放宽门禁） | actual_performance=None; model_reliability=BLOCKED |
| ML 模型预测（lightgbm 等 6 个） | prediction_events | **无** | 无生产预测事件（prediction_events=0 条） | 否（非缺陷，未产生） | models 状态 NO_PREDICTION |
| 多周期预期收益 P50 | historical_return_baseline 中位数 | 有(≈0) | 真实中位数≈0（无方向性edge），非空 | - | expected_return=0.0 |

## 三、T+1/T+3/T+5 决策结果（statistical_mc，真实数据）
- T+1：买入上限 10.33，首选卖 10.64，止盈 10.732/10.829，止损 10.0701，保本 10.36，净收益 2.79%，潜在亏损 1105 元(-3.68%)，净RR 1.030
- T+3：买入上限 10.15，首选卖 10.653，止盈 10.823/10.977，止损 9.6955，净收益 4.74%，潜在亏损 1657 元(-5.52%)，净RR 1.016
- T+5：买入上限 10.03，首选卖 10.664，止盈 10.878/11.083，止损 9.4459，净收益 6.11%，潜在亏损 2024 元(-6.75%)，净RR 1.015

## 四、最终六问
1. **哪些空值正常**：ML 模型 NO_PREDICTION（前向预测事件尚未产生）、actual_performance/model_reliability（真实 OOS=0）、合理买入下限/preferred_entry_price（缺入场价值模型，by design）、多周期 expected_return=0.0（真实中位数≈0）。
2. **哪些是代码缺陷**：**未发现** —— 全部端点 HTTP 200、统计基线产出完整决策数据、无字段因数据传递/状态判断被错误清空；prediction_events=0 是"尚未产生"而非"被错误过滤"。
3. **哪些缺陷已修复**：无（未发现实际代码缺陷，按 §六 不修改代码）。
4. **哪些因模型尚未产生预测**：6 个 ML 模型全部 NO_PREDICTION —— prediction_events 表为零（虽有 4 个制品，但无前向预测事件持久化）。
5. **哪些必须等真实前向数据成熟**：actual_performance(MAE/MFE)、model_reliability、未来 VERIFIED_OOS —— 需真实前向采集 + 标签成熟（ELIGIBLE 样本）。
6. **系统现在能否给出完整买入/卖出/净收益/风险方案**：**能**（经统计基线 statistical_mc）——600000 已给出完整买卖价/止盈止损/保本/成本后净收益(+6.11%,T+5)/潜在亏损(-6.75%)/风险收益比(1.015)，但为 ESTIMATE 级、UNCALIBRATED_NOMINAL 名义估算；ML 模型尚无前向预测、无真实 OOS 验证。

## 五、状态区分
- **DONE**：逐字段审计 + 根因定位（真实 ASGI 端到端）+ 审计表归档；全量 pytest 1071 passed / prediction_selftest PASS=79 / compileall OK。
- **BLOCKED（系统状态，非本轮缺陷）**：真实前向 OOS 样本=0（历史验证指标为空）；ML 前向预测事件尚未产生（prediction_events=0）。
- **NOT RUN**：浏览器像素级 E2E 截图/控制台检查（环境无 Chromium）；不以 API 测试冒充浏览器 E2E。
- **未修改任何业务/前端代码**（未发现实际代码缺陷）。

## 六、复现命令
- 端到端：`cd /root/workspace/quant && .venv/bin/python /tmp/audit27.py`（FastAPI TestClient 真实 app；脚本内容见 `docs/increment27/audit_run.log` 头部调用）
- 全量：`PREDICTION_ENABLED=1 .venv/bin/python -m pytest tests/ -q`
- 自检：`.venv/bin/python scripts/prediction_selftest.py`
- 编译：`.venv/bin/python -m compileall -q app tests scripts`
