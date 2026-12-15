# MULTI_HORIZON_TEST_REPORT · 测试报告

## 1. 运行方式与结果

```
PREDICTION_ENABLED=1 python -m pytest tests/ -q
# 结果：71 passed（含既有 53 + 多周期新增 18）
```

既有回归（round5 认证/启动/共形/指纹/Compare/HMM/去重 + p2 fixtures）保持全绿，未因多周期改造回退。

## 2. 多周期新增测试（`tests/test_multi_horizon.py`）

全部为**真实行为测试**（合成数据 + 注入确定性交易日历，不依赖外部网络）：

| 组 | 用例 | 断言要点 |
|---|---|---|
| 周期配置 | `test_six_horizons` / `test_default_visible` / `test_resolve_unknown_raises` / `test_trading_days_map` | 六周期齐全；默认展示 T+1/T+3/T+5；未知周期抛错；trading_days 正确 |
| 交易日历 | `test_weekend_not_trading` / `test_friday_targets_skip_weekend` / `test_prev_trading_day` | 周末非交易日；周五 T+1→周一、T+5→下周五；前推正确 |
| 标签成熟度/模式 | `test_maturity_reduces_samples` / `test_mode_b_fewer_and_strict` / `test_insufficient_training_data` | 模式 B 样本更少（只取已成熟）；B 严格 A 非严格；样本不足→insufficient |
| **防未来泄漏** | `test_no_future_leakage_appending_rows` | 基准日之后追加行情，模式 B 输出**完全不变**（收益/样本数相等） |
| 持久化幂等 | `test_save_prediction_idempotent` / `test_outcome_idempotent` | 同 (symbol,base,horizon,mode) 只 1 行；旧快照/兑现不被覆盖 |
| 兑现 | `test_settle_due_and_skip_not_due` | 到期结算 settled；未到期跳过 |
| API（TestClient） | `test_horizons_endpoint` / `test_validation` / `test_multi_horizon_and_history` / `test_outcomes_and_eval_endpoints` | /horizons 200×6；非法代码/周期 400；多周期 POST 200 且历史可查；outcomes/eval 200 |

## 3. 引擎冒烟（合成数据）

- 周五基准 T+1 目标正确跳到周一（2026-10-30→2026-11-02）。
- 模式 A 样本数 > 模式 B（成熟度过滤生效）。
- 模式 B `is_strict_backtest=True`，`calibration_status=split_conformal`。
- 追加未来行：模式 B 期望收益/样本数不变；模式 A 变化（符合其非严格定义）。

## 4. 诚实说明

- 本环境**未安装 lightgbm/xgboost**，故多周期引擎以**价格类统计模型**（历史 N 日经验分布 + split-conformal）为主路径；ML 分周期模型本轮未启用（见实施报告"未完成项"）。
- `prediction_selftest.py` 为既有 T+1 自检，多周期能力由 `tests/test_multi_horizon.py` 覆盖，二者均纳入 CI。
- 未新增 SKIP；多周期测试不依赖可选 ML 依赖。
