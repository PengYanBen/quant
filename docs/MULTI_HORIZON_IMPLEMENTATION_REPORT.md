# MULTI_HORIZON_IMPLEMENTATION_REPORT · 多周期预测实施报告

- 首版实现前基准 commit：`e3f021370be93a91313eda3d1eaa051c0eab4dd5`（main）
- 多周期首次提交：`993bd83512dc198c583d8bbda543581e038b5141`（main）
- 审查整改（多周期 round）：见 `docs/stage2/code-review-remediation-report-multihorizon.md`
- 日期：2026-12-15
- 分支：`main`

## 1. 新增文件

```
app/prediction/trading_calendar.py     A股交易日历（akshare 官方日历 + 工作日兜底）
app/prediction/horizons.py             六周期集中配置
app/prediction/multi_horizon.py        多周期引擎（标签成熟度/模式A·B/兑现/评估）
app/prediction/mh_repository.py        多周期持久化（新表，增量建表）
app/prediction/multi_horizon_api.py    多周期 API 路由
tests/test_multi_horizon.py            多周期回归测试
docs/multi_horizon_pre_implementation_audit.md
docs/MULTI_HORIZON_ARCHITECTURE.md
docs/HISTORICAL_PREDICTION_MODES.md
docs/POINT_IN_TIME_DATA_POLICY.md
docs/MULTI_HORIZON_API.md
docs/MULTI_HORIZON_TEST_REPORT.md
docs/MULTI_HORIZON_MIGRATION.md
docs/MULTI_HORIZON_IMPLEMENTATION_REPORT.md（本文件）
```

## 2. 修改文件

```
app/prediction/api.py        并入 multi_horizon_api 路由；扩展 /history 支持多周期过滤
web/templates/prediction.html 新增「多周期预测」卡片（日期/模式/周期/股票）
web/static/js/prediction.js   新增 mhRun / mhSettle / mhRender
README.md                     新增多周期功能与文档入口
```

## 3. 数据库迁移

增量建 4 表（`mh_runs / mh_predictions / mh_outcomes / mh_training`），`CREATE TABLE IF NOT EXISTS`，不删旧表。详见 `MULTI_HORIZON_MIGRATION.md`。

## 4. 新增 API

`GET /api/prediction/horizons`、`GET /api/prediction/available-dates`、`POST /api/prediction/multi-horizon`、`POST /api/prediction/settle`、`GET /api/prediction/outcomes`、`GET /api/prediction/evaluation/multi-horizon`、`GET /api/prediction/history`（扩展）。详见 `MULTI_HORIZON_API.md`。

## 5. 六周期实现情况

| 周期 | 配置 | 标签 | 预测 | 兑现 | 评估 |
|---|---|---|---|---|---|
| T+1/T+2/T+3/T+5/T+10/T+20 | ✅ 集中配置 | ✅ N 日前向收益 + 成熟度 | ✅ 每周期独立经验分布 + split-conformal | ✅ | ✅ |

六周期独立输出；新增 T+60 只需在 `horizons.DEFAULT_HORIZONS` 追加配置（A02）。

## 6. 模式 A / 模式 B 实现情况

- **模式 A（current_model_replay）**：✅ 实现。输入截断到基准日；使用「当前」全量已成熟经验分布 → 明确 `is_strict_backtest=False`、`future_leakage_guard` 标注含未来数据。
- **模式 B（strict_point_in_time）**：✅ 实现（**价格类**）。只用 `target_date<=base_date` 的成熟样本；`training_cutoff_date<=base_date`；满足条件时 `is_strict_backtest=True`。

## 7. 历史数据时点能力及限制（诚实）

- 价格类（前复权日线）：满足 PIT，可做严格历史模拟（`data_vintage_status=price_only_qfq`）。
- 基本面/新闻/行业/ST/指数成分/财报公告日：**无 PIT 数据源**，严格模式**禁用**。
- 幸存者偏差（现存股票池）未解决，文档标注。
- ⇒ 本系统「严格历史回测」**仅对价格类模型成立**；含基本面的严格回测需外部 PIT 数据源（未接入）。

## 8. 防未来数据泄漏测试结果

✅ `test_no_future_leakage_appending_rows`：基准日之后追加行情，模式 B 输出（期望收益、样本数）**完全不变**。✅ 样本成熟度过滤（`test_maturity_reduces_samples`、`test_mode_b_fewer_and_strict`）。✅ 样本不足 fail-honest（`insufficient_training_data`，不伪造高置信度）。

## 9. 模型训练 / 缓存测试结果

- 多周期以**统计模型**（历史经验分布）为主，无"训练"步骤；模型状态 `model_status`、校准状态 `calibration_status` 逐周期输出。
- 每周期独立标签/校准/状态，不共用（A09）。
- **未实现**：LightGBM/XGBoost 分周期分位模型的训练与跨周期模型指纹隔离（本环境未装依赖）。既有 T+1 模型缓存/指纹机制（round5）保持可用。

## 10. 预测兑现测试结果

✅ `test_settle_due_and_skip_not_due`：到期结算（含实际收益/误差/方向/实际 MFE·MAE）；未到期跳过；✅ `test_outcome_idempotent` 幂等不覆盖；✅ `test_save_prediction_idempotent` 历史快照不可覆盖。

## 11. 前端验证

`prediction.html` 新增多周期卡片（日期选择、模式下拉、六周期多选、代码、运行、结算、模式/严格提示）；`prediction.js` 增加 `mhRun/mhSettle/mhRender`。`node --check` 通过。运行经真实 `/api/prediction/multi-horizon` 返回渲染（禁写死数据）。

## 12. 全量测试结果

- `pytest tests/ -q` → **71 passed**（既有 53 + 新增 18）。
- Python 语法（ast 全量）通过；JS `node --check` 通过。
- CI（`.github/workflows/ci.yml`）已含 `python -m pytest tests/ -v`，多周期测试随之纳入；GitHub Actions 本环境无法本地触发，仅给出等价本地结果。

## 13. 已知问题 / 未完成事项（诚实）

1. **ML 分周期模型未实现**（lightgbm/xgboost 未安装）：当前仅价格类统计多周期引擎。这是相对原任务"每周期独立 ML 模型"的**主要缺口**，需在装有 ML 依赖的环境补：`gbdt` 按 horizon 构造 N 日标签 + 每周期产物指纹（horizon + label_version + feature_fp + data_fp）。
2. **PIT 数据仅价格类**：无基本面/新闻/ST/成分历史版本 → 严格回测仅价格类成立（已在报告与文档明确，未伪造）。
3. **Brier/概率校准指标**：评估已给出方向准确率/MAE/RMSE/胜率/均值收益；Brier 因未把逐条 `prob_up` 落库而未计算（后续在 `mh_outcomes` 存 `pred_prob_up` 即可补）。
4. **幸存者偏差**未解决。
5. 多周期预测当前**同步执行**（未接入后台任务队列）；股票多/周期多时耗时会线性增长，建议后续接入 `service._enqueue`。

## 14. 后续优化建议

- 补 ML 分周期模型 + 跨周期模型指纹隔离 + 每周期训练记录落 `mh_training`。
- 多周期预测接入后台任务（复用 `_enqueue`，规范化参数去重）。
- 评估页增加 Brier/校准曲线/六周期对比图；前端图表。
- 接入 PIT 基本面/新闻数据源以支持"含基本面的严格历史回测"。
- 幸存者偏差修正（历史成分/退市股）。


---

## 15. 多周期代码审查整改后状态（2026-12-15）

针对 `docs/stage2/quant_code_review_2026-12-15_multihorizon.md`（审查基准 `993bd8…`）的 P1/P2 问题已整改，详见 `docs/stage2/code-review-remediation-report-multihorizon.md`。要点：

- **本地/CI 区分记录**：本地已安装 `requirements-prediction.txt`（scipy/sklearn/statsmodels/arch/hmmlearn/lightgbm/xgboost），`prediction_selftest` = **PASS=81 / FAIL=0 / SKIP=0**；全量 pytest = **82 passed**（含多周期审查回归）。
- **交易日历**：改用 AKShare 正式名称 `calendar_trade_date_hist_sina`（旧名已移除），日历来源/覆盖/权威性写入快照；fallback 日历不再能通过严格 PIT。
- **标签期限**：前向标签改为按交易日历目标日与个股 K 线按日期 join（停牌/缺 K 线剔除），与目标日/兑现日统一定义。
- **概率口径**：模型如实命名 `historical_return_baseline`，`prob_up`=历史样本上涨频率、`confidence`=统计稳定度启发式，前端标签同步。
- **严格 PIT**：新增 `validate_pit_eligibility`，空结果/error/fallback 日历不得 `is_strict_backtest=True`。
- **兑现/评估**：兑现区分可重试/终态（临时缺数据不永久排除、校验 dq.ok）；评估按 `prediction_mode` 强制隔离 + Brier。
- **未完成（P2）**：P2-01 预测页整体工作流重构、P2-05 多周期后台任务化（当前同步执行）——为较大工程，列为后续。
