# Increment 26.2 交付验收 — 交易决策前端闭环与 OOS 来源最终核验

## 一、两个遗留问题的实际核验结果（DONE）

### P0-01 OOS 历史表现来源真实性（已修复）
- 发现：`decision_card._horizon_perf()` 仅凭 `risk.mae_source == 'oos'` 字符串即认定“真实”，不足以证明来源。
- 修复（`decision_card.py` + `estimate_service.py`）：
  - `estimate_service._model_oos()` 增加返回 `sample_period`；
  - `_event_model_block()` 为每个周期附 `hd["oos_provenance"] = {source:"oos_aggregation", status, sample_count, sample_period, eligibility:"ELIGIBLE", include_fixtures:False, identity:{symbol,horizon,model_name,model_version,artifact_id,feature_version}}`（来源即 `oos_evaluation.aggregation_service.aggregate`，其只聚合 `eligibility_status=ELIGIBLE` 且 `include_fixtures=False` 的记录）；
  - `decision_card._horizon_perf()` 改为**必须**校验：`source=='oos_aggregation'`、`status=='OK'`、`sample_count>=MIN_OOS_SAMPLES(20)`、`sample_period` 非空、`eligibility=='ELIGIBLE'`、`include_fixtures is False`、`identity` 含 symbol/horizon/model_name/model_version——任一不满足 → `None`（fixture/研究/path-simulation/样本不足 全部排除）。绑定 symbol/horizon/model_name/model_version/artifact_id。
- 回归测试：`tests/test_increment26_2_oos_source.py`（仅 mae_source 字符串→None；完整来源证明→有值并携带 sample_count/sample_period/identity；样本不足/status!=OK/非ELIGIBLE/fixture/缺身份/缺周期→None；`_model_oos` 携带 sample_period）。

### P1-01 模型采纳候选资格（已修复）
- 检查：`select_adopted_model()` 原候选 = `source=='prediction_event' 且 status=='OK'`。
- 修复：新增 `_model_has_valid_oos()`；`select_adopted_model()` 现在**额外要求**「有真实 OOS MAE」且「至少一个周期有合格 `oos_provenance`（ELIGIBLE/非fixture/样本≥20/有样本期）」；**无 OOS 的模型不得进入采纳**，无可验证模型 → 回退 `statistical_baseline_only`（统计基线不冒充 ML/已验证）；选择仍为多准则字典序（MAE→net_rr→net_return，不只看净收益）。
- 回归测试：`tests/test_increment26_2_oos_source.py`（无 oos_provenance→不采纳；样本不足→不采纳；有效+低 MAE 被采纳；非 prediction_event 源被忽略）。

## 二、前端实际修改文件（DONE）
- `web/static/js/decision_center.js`：
  - 新增 **Module 0 可信等级** `renderCredibility(p)`：读取 `verification_grade` + `verification_grade_detail`，四状态中文说明（VERIFIED_OOS/WALK_FORWARD/UNCALIBRATED_NOMINAL/CANNOT_VERIFY）、降级原因、对应模型、对应周期、是否可作为历史验证结论；OOS=0 不显示 VERIFIED_OOS。
  - 新增 **模型×周期对比** `renderComparison(p)`：直接消费 `model_horizon_comparison`，展示 模型/版本/周期/状态/P10/P50/P90/最高买/目标卖/净收益/净RR/实际历史(MAE/MFE 或“暂无真实 OOS 表现”)/可信等级；NO_PREDICTION 如实标注；不平均冒充 Ensemble。
  - 价格图新增「目标卖」参考线（区分终点分布与止盈止损）。
  - `node --check` 语法通过。
- HTML/CSS：复用现有 `prediction.html`（`#dcBody`/`#dcEvidence` 等）与既有 `b-ok/b-warn/b-err/pc-table/dc-mod` 样式，未新建页面、不破坏其它模块。

## 三、验证结果（真实执行）
- 全量 pytest：**1059 passed**
- prediction_selftest：**PASS=79 FAIL=0 SKIP=0**
- compileall（app/tests/scripts）：**OK**

## 四、真实端到端验收（实际请求）
- 通过 FastAPI **ASGI TestClient** 对真实 `app.main:app` 发起请求：
  - `GET /prediction` → **200**（11,836 bytes，含 `dcBody` + `decision_center.js`）
  - `GET /api/prediction/decision/center?symbol=600000&capital=30000` → **200**，`ok=True`，name=浦发银行，**verification_grade=UNCALIBRATED_NOMINAL**，`model_horizon_comparison` 21 行；6 个 ML 模型（lightgbm/xgboost/arima/garch/hmm/ensemble）全部 **NO_PREDICTION**；`actual_performance` 全为 **None**（真实前向 OOS=0，如实不伪造）。
  - 证据：`docs/increment26_2/prediction_page.html`、`docs/increment26_2/600000_card.json`。
- 前端数据与 API 一致：前端直接渲染该 `/center` JSON，数值同源（例如 T+1 最高买 10.33 / 止盈 10.732 / 止损 10.0701；T+3 净收益 4.74%；T+5 最高买 10.03 / 净收益 6.11%）。

## 五、状态区分
- **DONE**：P0-01 / P1-01 代码修复 + `tests/test_increment26_2_oos_source.py` 回归；前端可信等级 + 模型×周期对比模块；全量 pytest 1059 / selftest 79 / compileall OK；真实 `/center` 与页面 200 端到端（TestClient）。
- **BLOCKED**：
  - **浏览器像素截图 / 实时控制台检查**——本沙箱 `linux/arm64` **无 Chrome/Chromium 二进制且不支持自动下载**（`browser_navigate` 报错），无法起 headless 浏览器；以「可访问预览」(TestClient 渲染的真实页面 HTML + 真实 `/center` JSON) 替代截图，JS 语法经 `node --check` 通过。
  - **VERIFIED_OOS**——真实前向 OOS 样本=0，需按真实交易日累积，非本轮可解；当前最高仅 UNCALIBRATED_NOMINAL。
- **NOT RUN**：PR 合并（按约束禁止）；真实 ML 模型预测事件缺失（NO_PREDICTION，属数据未积累）。

## 六、复现命令
- 全量测试：`cd /root/workspace/quant && PREDICTION_ENABLED=1 .venv/bin/python -m pytest tests/ -q`
- 端到端(真实 ASGI)：`python - <<'PY'` 用 `fastapi.testclient.TestClient(app).get('/prediction')` 与 `.get('/api/prediction/decision/center?symbol=600000&capital=30000')`。
