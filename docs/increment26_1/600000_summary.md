# Increment 26.1 真实端到端验收 · 600000

- 实际调用: GET /card 处理器 `decision_api._build_card_payload('600000', 30000)`
- symbol=600000 name=浦发银行 board=main
- current_price=10.64 prev_close=10.5 quote_time=2026-12-22T16:11:58 price_class=LATEST_MARKET_QUOTE
- decision_basis=statistical_baseline_only adopted={'model_name': 'statistical_mc', 'model_version': 'unified_mc_v15_2', 'artifact_id': None, 'source': 'computed_estimate_on_real_kline'} best_horizon=T+5
- **整体 verification_grade=UNCALIBRATED_NOMINAL** reasons=['forward_oos_eligible=0', 'valid_nominal_distribution_without_validated_oos_calibration']
- 真实预测事件: 无（statistical_mc 为统计基线；REQUIRED_MODELS 均 NO_PREDICTION）
- 真实前向 OOS=0 → 等级只能 UNCALIBRATED_NOMINAL / CANNOT_VERIFY（无 VERIFIED_OOS）

完整 JSON: docs/increment26_1/600000_card_full.json
