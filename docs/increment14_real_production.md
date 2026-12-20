# Increment 14 — 真实预测事件生产与 OOS 数据积累闭环

分支：`increment13.9b-calibration-oos-closedloop`　基线：`f8fe3d2cc10834ec96df1f1bc82c71ad340b3179`（PR #5 stacked，base=`increment13.9-decision-trading-intelligence`）

> 本增量**从代码审计阶段转入真实预测数据生产阶段**：在既有 `prediction_events / label_engine /
> maturity_service / oos_evaluation.pipeline / models.multitarget / collector` 之上，新增一层
> **可运行的真实生产编排**（producer / scheduler / status），不重造轮子、不绕过 Strict PIT、不伪造数据。

---

## 1. 新增文件与用途

| 文件 | 用途 |
|---|---|
| `app/prediction/production/__init__.py` | 包入口与设计说明 |
| `app/prediction/production/store.py` | 运行报告表 `prediction_runs` / `prediction_run_items` + **事件级幂等去重**（`prediction_event_exists`，因 `create_prediction_event` 本身无唯一约束） |
| `app/prediction/production/producer.py` | **P0 核心**：`produce_events(...)` —— 按 股票×周期×模型 逐条独立生成真实 `prediction_event`；真实快照 + 真实分布 + 制品绑定 + 去重 + BLOCKED 语义。默认真实 provider（`data_adapter` + 统计基准 + `multitarget` production 制品），可注入 provider 便于测试 |
| `app/prediction/production/pipeline.py` | 标签成熟 `mature_events`（真实行情 T+N 多目标/路径标签）+ OOS `run_oos` + `build_calibration` 封装 |
| `app/prediction/production/status.py` | **P1 生产监控**：全部真实 SQLite 查询的状态报告 |
| `app/prediction/production/scheduler.py` | **P0 调度**：`run_daily`（交易日门禁 → 生产 → 成熟 → OOS），幂等/可续跑 |
| `scripts/production_run.py` | CLI：`produce / mature / oos / daily / status` |
| `tests/test_increment14_production.py` | 17 个测试函数，覆盖任务书 §九 的 **18 个测试点**（隔离临时库 + fixture，不入生产统计） |
| `docs/increment14_real_production.md` | 本文 |

## 2. 真实预测生产流程架构

```
produce_events(symbols, trade_date, horizons, models)
  └─ per symbol：
       1) 真实行情  data_adapter.load_history(code)  (东财 push2his / qfq / 严格校验)
       2) 不可变快照  collector.snapshot_service.observe_and_snapshot
            ├ Data Snapshot + 本地采集证据(local_capture, verify 重算 hash)
            └ Feature Snapshot（绑定来源 Data Snapshot）
       3) PIT 门禁（唯一基于真实时间重算）：
            接受 strict_pit_pass / forward_observed / historical_non_pit
            拒绝 blocked（未来数据泄漏）/ unknown（不可验证）→ 不创建事件
       4) per horizon × per model（**独立**，不平均冒充独立模型）：
            statistical_mc / atr / naive → 真实行情直接计算（无制品）
            lightgbm / xgboost → 必须解析唯一 production 制品，否则 BLOCKED(no_production_artifact)
          去重（symbol,horizon,model,model_version,feature_version,artifact,预测日）→ 已存在则 skip
          → prediction_events.create_prediction_event(...)（真实快照id/分布/制品身份/PIT证据）
       5) 每任务写运行报告 prediction_runs + 逐条 prediction_run_items
```

要点：
- 严格执行 PIT：`prediction_cutoff` 传入快照，`data_as_of > cutoff`（未来数据）→ `blocked` 拒绝；Strict PIT 门槛**未降低**（OOS/训练仍要求 vendor vintage 证据，见 validator）。
- 每个模型独立事件、独立制品身份；不同模型/版本/feature_version/artifact 不混用。
- 事件级幂等去重（`store.prediction_event_exists`）；重复执行不重复创建。

## 3. 执行入口与使用方法

```bash
# 生产真实预测事件
python scripts/production_run.py produce --symbols 600000,000001 --horizons T+1,T+3 --models statistical_mc,lightgbm,xgboost
# 交易日调度（生产→成熟→OOS；非交易日自动跳过，--force 可补跑）
python scripts/production_run.py daily --symbols 600000 --horizons T+1
# 标签成熟 / OOS
python scripts/production_run.py mature --symbols 600000
python scripts/production_run.py oos --symbol 600000 --horizon T+1
# 生产状态报告（真实数据库计数）
python scripts/production_run.py status --json
```
均需 `PREDICTION_ENABLED=1`。Python 内亦可：`from app.prediction.production.producer import produce_events`。

## 4. 调度与恢复机制

- `scheduler.run_daily`：交易日门禁（`trading_calendar.is_trading_day`；非交易日不下单；日历不可用放行并标注）；
- 生产→成熟→OOS 三阶段；每阶段独立 try/except，单阶段失败不影响其余，错误如实记录。
- **幂等/断点续跑**：生产去重、标签幂等（label_id 由 symbol/anchor/horizon/price_data_version/calc_version 决定）、OOS 幂等（`INSERT OR IGNORE`）。中断后重跑同一日即从断点继续，不产生重复。
- 无复杂基础设施依赖：可单独命令行运行；如需常驻可外层 `while`/cron 驱动，复用既有 `collector.scheduler` 的进程锁思路。

## 5. 标签成熟机制

- anchor（预测基准日）取自真实 `prediction_event.data_as_of`；
- 用**当前最新真实行情**（覆盖到目标交易日）按交易日历算 T+N 目标日 OHLC + 持有期路径（复用 `label_engine.compute_multitarget_labels`）；
- 目标日未到 → `pending`；行情缺失/停牌 → `unavailable`（不生成成熟标签）；幂等保存、不覆盖历史。

## 6. OOS 自动评价流程

- `pipeline.run_oos` → 既有 `oos_evaluation.pipeline.run_oos_evaluation`：只消费**成熟真实标签** × 匹配的真实事件，逐事件逐模型独立评价；
- `validator` fail-closed：无 Strict PIT（vendor 发布时间证据）/无 production 制品/时间序不合法 → **BLOCKED**，绝不标 VALIDATED/ELIGIBLE；
- 指标保留 MAE/RMSE/方向/分位损失/覆盖率 + 路径 MAE/MFE（口径分离）；
- `build_calibration` 时间隔离 split-conformal，样本不足→INSUFFICIENT。

## 7. 真实行情端到端运行结果（2026-12-20，本沙箱真机）

环境事实：真实行情可达（东财 qfq）；今日为周日，最新交易日为 2026-12-18；**无真实 production 模型制品**（仅 fixture 制品）。

`produce_events(["600000"], trade_date=2026-12-18, horizons=["T+1"], models=["statistical_mc","lightgbm","xgboost"])`：

| 模型 | 结果 | 原因 |
|---|---|---|
| statistical_mc | **produced** | 真实行情直接计算，事件 `pe-250eba4a1ede42c8`，pit_status=`historical_non_pit`，close P50=10.41 |
| lightgbm | **BLOCKED** | `no_production_artifact`（无真实 production 制品） |
| xgboost | **BLOCKED** | `no_production_artifact` |

随后成熟/评价（真实库实测）：
- 标签：`pending=1`（T+1 目标日 2026-12-21 未到，`target_not_reached`）；`mature=0`；
- OOS：`labels_considered=0 / eligible=0`（无成熟标签）。

**真实数据库计数（实际查询）**：`prediction_events=1`、`multitarget_labels=1(pending)`、`oos_evaluations=0`、`prediction_runs=1`、`prediction_run_items=3`。

### 阻塞与缺口（如实）
- **真实 production 模型制品缺失**：LightGBM/XGBoost 无法产出事件（需先经 Strict 训练链生成 production 制品；当前无累计真实严格样本）。
- 数据时点：今日非交易日、数据为上一交易日（2026-12-18），PIT 如实判为 `historical_non_pit`（可复现、无未来泄漏），目标日未到 → 标签 pending。
- 以上均为**数据/制品供给问题，非代码缺陷**；代码链路完整并有测试覆盖（fixture 证明机制可跑通）。

## 8. 测试

- 新增 `tests/test_increment14_production.py`：17 函数覆盖 18 点（事件创建 / 无制品 BLOCKED / PIT 泄漏阻断 / 幂等去重 / 多模型独立 / 多周期 / 交易日计算 / 标签 pending→mature / 缺行情不成熟 / 标签幂等 / OOS 只消费成熟 / artifact 隔离 / 样本不足非 ELIGIBLE / 三阶段失败传播 / 调度门禁+续跑 / 状态与实际一致）。
- 全量：`PREDICTION_ENABLED=1 pytest tests/ -q` → **797 passed**（含本增量 17 + 既有 780）。
- fixture 走 `tmp_path` 隔离库，不进入生产 `data/prediction.db` 统计。
