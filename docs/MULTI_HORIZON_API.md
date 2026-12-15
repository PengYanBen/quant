# MULTI_HORIZON_API · 多周期预测 API

均挂载在现有 `/api/prediction` 之下（`PREDICTION_ENABLED=1` 时由 `main.py` 挂载），继承现有认证中间件与错误处理。

## GET /api/prediction/horizons

返回启用的六周期配置。

```json
{ "ok": true,
  "horizons": [ {"horizon_id":"T+1","trading_days":1,"display_name":"T+1","default_visible":true,
                 "flat_threshold":0.005,"minimum_training_samples":120, ...}, ... ],
  "default_visible": ["T+1","T+3","T+5"] }
```

## GET /api/prediction/available-dates?code=600000&start_date=&end_date=

返回该股票可用预测基准日期（按数据覆盖）。含 `count / min_date / max_date / latest / calendar_source`。

## POST /api/prediction/multi-horizon

请求：
```json
{ "symbols": ["600519","000858"], "base_date": "2026-10-30",
  "horizons": ["T+1","T+5","T+20"], "prediction_mode": "strict_point_in_time" }
```
- `base_date` 省略 → 最近交易日；未来日期 → 400；非交易日/越界 → 该股票报错（不静默改日期）。
- `prediction_mode`：`current_model_replay`（默认）或 `strict_point_in_time`（含同义别名）。
- `horizons` 省略 → 默认展示周期（T+1/T+3/T+5）；非法周期 → 400。
- 股票数量受 `PREDICTION_MAX_STOCKS` 限制。

响应（节选）：
```json
{ "ok": true, "run_id": "mhrun-...", "mode": "strict_point_in_time",
  "is_strict_backtest": true, "horizons": ["T+1","T+5","T+20"],
  "results": [ { "code":"600519","name":"...","base_date":"2026-10-30","mode":"strict_point_in_time",
     "horizons": { "T+5": {
        "horizon":"T+5","trading_days":5,"base_date":"2026-10-30","target_date":"2026-11-06",
        "expected_return":0.012,"predicted_target_price":20.5,
        "ret_lower":-0.02,"ret_upper":0.045,"price_lower":...,"price_upper":...,
        "prob_up":0.55,"prob_down":0.30,"prob_flat":0.15,
        "confidence_score":0.62,"expected_mfe":0.05,"expected_mae":-0.03,"risk_reward_ratio":1.6,
        "model_name":"horizon_statistical","model_status":"ok",
        "calibration_status":"split_conformal","calibration_applied":true,
        "is_strict_backtest":true,"prediction_mode":"strict_point_in_time",
        "sample_count":312,"training_cutoff_date":"2026-10-23",
        "feature_cutoff_date":"2026-10-30","data_vintage_status":"price_only_qfq",
        "future_leakage_guard":"only_matured_samples<=base_date;features_truncated_to_base"
     }, ... } } ] }
```

## POST /api/prediction/settle

结算已到期预测（幂等）。body 可选 `{"symbols":[...],"limit":200}`。返回 `{settled, pending_seen, skipped:[...]}`。未到期/缺行情/停牌 → 状态记录且不参与准确率统计。

## GET /api/prediction/outcomes?horizon=&symbol=&status=&start_date=&end_date=&limit=

返回预测兑现记录（`outcome_status`、`actual_return`、`pred_error`、`direction_correct` 等）。

## GET /api/prediction/evaluation/multi-horizon?horizon=&start_date=&end_date=

按周期统计已兑现表现：`direction_accuracy / mae / rmse / avg_actual_return / avg_pred_return / win_rate_actual_pos / n`。

## GET /api/prediction/history（扩展）

原 `/history` 扩展为：带 `horizon/symbol/base_date/mode/start_date/end_date/page>1` 任一参数时，返回**多周期历史快照**（`{ok, page, page_size, total, items}`）；否则维持旧行为（T+1 预测列表）。

> 注意：`horizon` 含 `+` 时 URL 需编码为 `%2B`（如 `?horizon=T%2B5`）；后端已对空格→`+` 做归一化容错。

所有接口遵守现有认证、输入校验与安全要求。
