# 增量13.8 · 自我检查报告（Self-Check）

> 任务收尾自检：对 13.7/13.8 的代码做回归与走查，发现问题即时修复，记录问题与处理方案，并提交 GitHub。

## 一、本次自检发现并修复的问题

### 问题 S1（本次自检发现，已修复）：OOS 只读路由前缀重复
- **现象**：`app/prediction/oos_evaluation/api.py` 的 `router = APIRouter(prefix="/api/prediction/oos")`，
  被 `app/prediction/api.py` 的父路由（`prefix="/api/prediction"`）再次 `include_router`，
  FastAPI 前缀会拼接 → 最终实际挂到 `/api/prediction/api/prediction/oos/*`（错误）。
- **发现方式**：用 `app.openapi()["paths"]` 做路由内省（最初用 `getattr(route,"path")` 误判为空，
  因为该 FastAPI 版本对 include 的子路由用惰性 `_IncludedRouter`，不暴露 `.path`——此为检查方法问题，
  不是路由缺失）。
- **修复**：改为与 `multi_horizon_api`/`phase1_api` 一致——**router 不带 prefix**，路由用相对路径 `/oos/*`。
- **验证**：`openapi()` 解析出 `['/api/prediction/oos/overview','/api/prediction/oos/aggregate','/api/prediction/oos/groups']`，无重复前缀。

## 二、开发过程中遇到的问题与处理（问题台账）

| # | 问题 | 处理方案 | 影响/验证 |
|---|---|---|---|
| 1 | P0-01-A：Walk-Forward 用 t+1 的证券状态/交易规则注入 t 时点预测（未来信息泄漏） | 预测侧改 as-of t；抽出 `_predict_day` 只读 `d.iloc[:t+1]`；加 PIT 审计 + 泄漏测试 | 修改未来 OHLC/ST 不再改变过去预测；4+ 泄漏测试通过 |
| 2 | 审计字段 `label_available_time = execution_time`，把执行日当标签可用时间 | 拆分 prediction_time / prediction_cutoff / execution_date / label_date / label_available_at / label_observed_at；无证据→null+UNKNOWN，不再用交易日冒充 | `label_available_at` 缺失 → OOS 不能生成有效样本 |
| 3 | 审计字段 `future_rows_read=False` 单一结论含糊（评估确实要读 t+1 标签） | 拆为 future_features/future_security_status/future_rule_used_for_prediction + future_label_used_for_evaluation | 明确区分预测输入/执行/标签评估三阶段 |
| 4 | P0-01-C：compare 训练截止写成 `_dstr`(t+1)，早于预测却记成晚一天 | 改 `trained_until/training_cutoff=_pstr`(预测时点)，补 training_sample_max_date/fingerprint/artifact_purpose | 训练截止 == 预测时点，绝不写成 t+1（有测试） |
| 5 | P0-02/P0-03：正式决策 MAE/MFE 从成熟标签读取并硬标 `oos_status=unverified`、`mae_source=matured_label_path`，与 risk_analyzer 要求真实 OOS 不匹配 | 新增 `_load_mae_mfe_provenance_from_oos`，正式 MAE/MFE 仅来自 OOS Evaluation 聚合；无 ELIGIBLE 样本→`{}`→`INSUFFICIENT_EVIDENCE` | **未放宽 risk_analyzer 门禁**，未把 matured_label_path 改成 oos 冒充 |
| 6 | 测试 helper `_install` 把「单个事件 dict」误判为「id→event 注册表」，导致 `get_prediction_event` 返回 None，验证器全部误判 REJECTED | 依据是否含 `prediction_event_id`/`label_id` 键判定单条 vs 注册表 | 13.8 的 30 项测试全绿 |

## 三、验证结果（本次收尾复跑）
- 全量回归：`PREDICTION_ENABLED=1 pytest tests/ -q` → **689 passed, 1 warning, 0 failed**。
- `python -m compileall app` → **OK**。
- OOS 只读路由：`/api/prediction/oos/{overview,aggregate,groups}`（无重复前缀）。
- 真实 OOS 样本：**0**；`OOS_STATUS=BLOCKED`（正确 fail-closed，非失败）。

## 四、诚实边界
- **GitHub CI 未观测**：本机无法确认 GitHub Actions 运行结果，仅本地回归为绿，不代 CI 结论。
- **真实数据仍缺**：无 vendor 发布时间源 / 历史实时预测-标签配对 / 券商成本配置 → 无真实 ELIGIBLE 样本，
  因此不产出任何 `preferred_entry_price` 等真实买卖价（按要求 fail-closed）。
- `decision_service._load_mae_mfe_provenance`（旧成熟标签版）已被 `_from_oos` 取代、不再被调用，保留仅为兼容。

## 五、Git 交付
- 分支：`increment13.6-p0-05-p0-02`（在 PR #2 分支继续，未改 main、未 force、未合并）。
- 本次自检提交：见 PR #2 最新 commit（路由前缀修复 + 本报告）。
