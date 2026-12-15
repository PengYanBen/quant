# 多周期预测系统 · 代码审查整改报告（multihorizon）

- 审查文档：`docs/stage2/quant_code_review_2026-12-15_multihorizon.md`
- 审查基准 commit：`993bd83512dc198c583d8bbda543581e038b5141`（main）
- 整改日期：2026-12-15
- 原则：先复现问题再修复；不删/弱化测试；不静默吞错；严格 PIT 限制在 API/前端可见；诚实标注未完成项。

## 0. 自检结果（真实执行）

- 全量 `pytest`：**88 passed / 0 failed / 0 error**（含 `tests/test_mh_review_fixes.py` 14 项：P1 系列 11 + P2-05 后台任务 3；API `TestClient` 用例需 `httpx`，本地已安装）。
- `prediction_selftest`：**PASS=81 / FAIL=0 / SKIP=0**（ML 依赖已安装，可选模型分支全部执行）。
- Python 语法（ast 全量 60 文件）：通过；JS `node --check prediction.js/app.js`：通过。

## 1. P1 整改（全部完成）

### P1-01 AKShare 交易日历接口名称过期 → 静默退化
- **根因**：调用 `tool_trade_date_hist_sina`（该版本已移除），异常被吞→退回工作日近似，节假日误判，且不阻断严格模式。
- **修复**（`trading_calendar.py`）：优先 `calendar_trade_date_hist_sina`，兼容旧名；记录 `source/version/coverage_start/coverage_end`；新增 `is_authoritative()`、`calendar_info()`、`coverage_covers()`；fallback 标记为**非权威**。
- **验证**：本环境实测 `source=akshare_sina, authoritative=True, coverage_end=2026-12-31`，`2026-10-01`（国庆）=非交易日；fallback 注入时 `is_authoritative=False` 且严格资格被拒（`calendar_not_authoritative`）。测试：`TestP101Calendar`、`TestP104PitEligibility::test_fallback_calendar_rejected`。

### P1-02 前向标签按个股行数偏移，与交易所 T+N target_date 不一致
- **根因**：`close[i+N]` 行偏移，遇停牌/缺 K 线时与日历 T+N 错位。
- **修复**（`multi_horizon._forward_samples`）：用 `next_trading_day(base,N)` 求目标日，按**日期 join** 个股 K 线；目标日缺 K 线（停牌/缺行）或标签未成熟→样本剔除并计数 `unavailable_samples`。统一“预测目标日 / 标签成熟日 / 兑现日”。
- **验证**：`test_target_uses_calendar_not_row_offset`：构造个股缺 2024-03-15，base 2024-03-13 的 T+3 用 2024-03-18 收盘（而非行偏移的 03-19）；base 2024-03-12 的 T+3 目标=缺失的 03-15→样本剔除。

### P1-03 “上涨概率/置信度”被当作条件预测概率
- **修复**：模型命名 `historical_return_baseline`；返回 `interpretation`（`prob_up`=历史样本上涨频率、`confidence_score`=统计稳定度启发式、`expected_return`=历史基线收益 P50）；前端表头改为「历史基线收益P50 / 历史样本上涨频率 / 统计稳定度」，并提示“非当前状态条件概率”。中期真正的条件预测模型（动量/波动/量价/walk-forward 校准）列入后续。
- **验证**：`TestP103Naming`。

### P1-04 严格 PIT 总状态过于宽松（空集合 all() 为 True 等）
- **修复**：新增 `validate_pit_eligibility(mode,dq,sample_count,min_samples,target_date)`，综合校验 模式/数据质量/qfq/日历权威性与覆盖/样本成熟度；`is_strict_backtest` 由此决定；`_overall_strict` **要求至少一个 ok 结果且全部严格**，空结果/error 时为 False；返回 `strict_eligibility_reasons[]`。
- **验证**：`TestP104PitEligibility`（空/error/mode-A/fallback 均 False）。

### P1-05 命中幂等分支却返回空 results
- **修复**：`mh_repository.get_predictions_by_run_id` 读取快照，`_rebuild_results` 重建完整结果；run_key 使用**解析后的实际基准日**（`_canonical_base`）；`save_run` 冲突时复用已有 run。
- **验证**：`TestP105Reuse::test_reuse_returns_full_results`（第二次 `reused=True` 且 results 非空，含 T+1/T+5）。

### P1-06 缺行情/缺 K 线兑现被永久排除，且不校验 DataQuality
- **修复**：兑现区分**可重试**（`retryable_no_data/retryable_missing_bar`）与**终态**（`settled/delisted_final/cancelled`）；`list_pending_predictions` 仅排除终态；`save_outcome` 允许可重试行被后续覆盖（终态不覆盖）；结算前校验 `dq.ok`。
- **验证**：`TestP106RetryableSettlement`（首次 bad dq→retryable 且仍在待结算；恢复后→settled）。

### P1-07 历史评估无法区分模式 A/B
- **修复**：`mh_outcomes` 增列 `prediction_mode/is_strict_backtest/model_name/model_version/prob_up/down/flat`；结算写入这些字段；`evaluate_multi_horizon(mode=...)` 按 `(horizon,mode)` 强制分组，从已存 `prob_up` 计算 Brier；API `/evaluation/multi-horizon`、`/outcomes` 支持 `mode` 过滤。
- **验证**：`TestP107EvalModeIsolation`（mode=B 只返回 B 组、Brier 非空；全量可含 A）。

## 2. P2 整改

- **P2-02（前端周期写死）**：`mhInit` 改为调用 `GET /horizons` 动态生成周期选择器，用 `default_visible` 作默认选中（接口不可用时才回退内置）。
- **P2-03（UTC 日期/未用 available-dates）**：改用本地年月日（`_localToday`）；输入代码后调用 `/available-dates` 设置 min/max 与最近交易日、显示日历来源；`/multi-horizon` 对 `base_date` 做真实日期校验（非法→400）。
- **P2-04（Conformal 覆盖率非样本外）**：`_conformal_interval` 改 train/calib/test 三段，calib 定 qhat、test 报**独立样本外** `oos_coverage`，状态 `split_conformal_oos_validated`。
- **P2-06（快照唯一键缺版本）**：`mh_predictions` 唯一键加入 `data_fingerprint`（数据源/复权/data_asof/model_version），旧快照保留、新版本形成新快照。
- **P2-07（报告过时）**：`MULTI_HORIZON_IMPLEMENTATION_REPORT.md` 更新基准 commit 与 CI/本地事实（见其 §15）。
- **P2-05（多周期后台任务化/进度）**：新增 `POST /api/prediction/multi-horizon/task`（立即返回 `task_id`，复用受限线程池+同参去重+队满 429）与 `GET /api/prediction/multi-horizon/task/{task_id}`（status/progress/result）；`run_multi_horizon` 增加 `progress_cb`，按 股票×周期 回报 percent/completed/total/current_stock；`tasks` 表增 `progress` 列 + `update_task_progress`；前端 `mhRun` 改为提交后台任务并轮询显示进度百分比。详见 §5。

## 3. 未完成 / 后续（诚实）

- **P2-01 预测页整体工作流重构**（合并新旧入口、卡片式结果、历史/兑现/评估标签页、数据质量上下文）：属较大前端工程，本轮仅做了局部改进（动态周期、日期、口径标注），整体重构列为后续。
- **真正的条件预测模型**（P1-03 中期）：当前仍为历史经验分布基线；条件特征 + walk-forward + 概率校准需独立迭代。
- 浏览器桌面/窄屏自动化截图测试：本环境无 Chromium，未做视觉验收（仅源码审查）。

## 4. 涉及文件

- 修改：`app/prediction/trading_calendar.py`、`mh_repository.py`、`multi_horizon.py`、`multi_horizon_api.py`、`web/static/js/prediction.js`、`docs/MULTI_HORIZON_IMPLEMENTATION_REPORT.md`
- 新增：`tests/test_mh_review_fixes.py`、`docs/stage2/code-review-remediation-report-multihorizon.md`
- 第二轮（P2-05）修改：`app/prediction/repository.py`（tasks.progress + update_task_progress）、`app/prediction/service.py`（pass_tid + start_multi_horizon_task）、`app/prediction/multi_horizon.py`（run_multi_horizon.progress_cb）、`app/prediction/multi_horizon_api.py`（_parse_run_params + /multi-horizon/task）、`web/static/js/prediction.js`（mhPollTask + 异步 mhRun）、`tests/test_mh_review_fixes.py`（TestP205BackgroundTask）。


## 5. 第二轮整改：P2-05 多周期预测后台任务化 + 进度（2026-12-15）

**背景**：首轮整改后 §3 记录 P2-05 仍为「同步串行，股票多/周期多时阻塞请求」。本轮完成该可验证切片。

**方案（复用既有后台任务基础设施，不另起炉灶）**
- `service._enqueue/_run_task` 增加 `pass_tid`：把 task_id 传入任务函数以写自身进度（默认 False，不影响既有 predict/train/backtest/compare 任务）。
- 新增 `service.start_multi_horizon_task(codes, base_date, horizon_ids, mode)`：复用受限线程池 + 同参去重 + `QueueFull`（队满→API 429）。
- `repository`：`tasks` 表增量迁移 `progress TEXT`；新增 `update_task_progress()`；`get_task()` 返回解析后的 `progress`。
- `multi_horizon.run_multi_horizon(..., progress_cb=None)`：按 股票×周期 上报 `stage/completed/total/percent/total_stocks/current_stock/elapsed`；`progress_cb` 为空时行为与旧版完全一致（同步端点 `/multi-horizon` 保持不变，向后兼容）。
- API 新增：`POST /api/prediction/multi-horizon/task`（立即返回 `task_id`）、`GET /api/prediction/multi-horizon/task/{task_id}`（`status/progress/result`）；校验逻辑抽 `_parse_run_params()` 与同步端点共用。
- 前端 `prediction.js`：`mhRun` 改为提交后台任务 + `mhPollTask` 轮询，状态栏显示「运行中 XX%（completed/total，当前代码）」，完成后渲染；超时/终止/失败明确提示。

**测试（tests/test_mh_review_fixes.py::TestP205BackgroundTask，全部通过）**
- `test_repository_progress_roundtrip`：`tasks.progress` 写入/读取往返。
- `test_run_multi_horizon_reports_progress`：`progress_cb` 被真实调用，末态 `stage=done / percent=100 / completed=total`，百分比单调不减。
- `test_start_multi_horizon_task_plumbing`：`start_multi_horizon_task` 经线程池异步执行，`get_task` 轮询得 `done`，`result` 与 `progress`（100%）正确。

**自检（真实执行）**
- 全量 `pytest`：**88 passed / 0 failed / 0 error**。
- `prediction_selftest`：**PASS=81 / FAIL=0 / SKIP=0**。
- Python ast（60 文件）：无错误；JS `node --check prediction.js/app.js`：通过。

**仍未完成（诚实）**：P2-01 前端整体工作流重构（本轮仅完成「多周期后台化 + 进度」这一可验证切片，未做新旧入口合并 / 历史-兑现-评估标签页重构）；P1-03 中期真实条件预测模型（条件特征 + walk-forward + 概率校准）；浏览器桌面/窄屏截图自动化（本环境无 Chromium）。
