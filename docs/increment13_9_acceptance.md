# Increment 13.9 — Decision & Trading Intelligence 验收报告

- 基线：`main` @ `c7d96b2817a16a5cf953f379f5fef9d4ee399919`（本地 HEAD 与 origin/main 完全一致，0/0 差异）
- 开发分支：`increment13.9-decision-trading-intelligence`（从最新 main 切出，不直接改 main，不使用 force push）
- 环境：Linux / arm64 / Python 3.11.16 / `quant/.venv`（主依赖 + ML 预测依赖已装并验证）

> 本报告严格区分「已修复/可计算」与「因真实证据不足而 BLOCKED」。不放宽任何证据门禁，不伪造 OOS 数据，不以合成数据冒充真实模型预测。

---

## 1. 本轮发现的问题（开工前已逐条在代码中核实仍存在）

| 编号 | 问题 | 结论 |
|---|---|---|
| P0-01 | 成本状态枚举不一致：Resolver 产出 `server_managed_default`，数学层 `_ALLOWED_COST_STATUS` 不含该值 | 仍存在 |
| P0-02 | `decision_service` 调 OOS 聚合仅传 `symbol+horizon`，跨模型/跨版本混合 MAE/MFE | 仍存在 |
| P0-03 | `build_server_bound_horizons` 把 `calibration_version` 赋给 `calibration_status` | 仍存在 |
| P0-04 | 价格只用 `quote_type=close`，无统一价格类型、无 LIVE_READY 明确门禁 | 仍存在 |
| P0-05 | `validator.validate` 直接信任调用方 `model_info`（training_cutoff/fingerprint/purpose 等） | 仍存在 |

## 2. 每个问题的根因

- **P0-01**：`formulas.py:27` `_ALLOWED_COST_STATUS={broker_verified,user_configured,estimated_default,missing}`，而 `decision_input_resolver.py` 的 `get_server_cost_config()` 设 `cost_status="server_managed_default"`；`formulas.validate_cost_config()`（:234）拒绝该值 → `solve_buy_range()`（:529）直接返回 `invalid_cost_config`，导致**服务器默认成本下任何买入求解都不可行**。另有命名漂移：配置层 `user_configured` 与证据层 `user_confirmed` 不一致。
- **P0-02**：`decision_service._load_mae_mfe_provenance_from_oos()`（旧 :78）只传 `symbol/horizon` 调 `aggregation_service.aggregate()`，而聚合函数虽支持按模型维度过滤，调用方未传 → 不同模型、不同模型版本的 MAE/MFE 被混算平均。
- **P0-03**：`decision_service.build_server_bound_horizons()`（旧 :329）`"calibration_status": ev.get("calibration_version")` —— 把版本字符串塞进状态字段；`_calib_ok()` 又以该字段判校准。
- **P0-04**：`decision_input_resolver.resolve_trusted_inputs()` 仅返回 `quote_type="close"` 与 `trading_price_status∈{RAW_TRADE_PRICE,ADJUSTED_ONLY_NOT_TRADABLE,ADJUSTMENT_UNKNOWN}`，缺统一「价格类型」，且 `decision_api._readiness_split()` 以 `RAW_TRADE_PRICE` 作为实时可执行依据 → 历史收盘价可能被判为可实时执行。
- **P0-05**：`oos_evaluation/validator.validate(prediction_event_id, label_id, model_info=...)` 把 `model_info` 的身份字段（`artifact_purpose/training_cutoff/training_dataset_fingerprint/model_version/algorithm_version`）当作事实直接采信，无服务端可信重读。

## 3. 修改的文件

| 文件 | 类别 | 说明 |
|---|---|---|
| `app/prediction/decision/formulas.py` | 改 | P0-01 统一成本状态枚举 |
| `app/prediction/decision/decision_service.py` | 改 | P0-02 聚合按模型维度；P0-03 校准语义拆分 + `_calib_ok` |
| `app/prediction/decision/decision_input_resolver.py` | 改 | P0-04 统一价格类型 + 执行资格 |
| `app/prediction/decision/decision_api.py` | 改 | P0-04 `_readiness_split`/`input_readiness` 改用价格类型 |
| `app/prediction/oos_evaluation/aggregation_service.py` | 改 | P0-02 pinball/市场状态聚合 + `aggregate_model_comparison` |
| `app/prediction/oos_evaluation/api.py` | 改 | P0-02 新增 `GET /api/prediction/oos/models` 模型对比接口 |
| `app/prediction/oos_evaluation/validator.py` | 改 | P0-05 按 artifact_id 从可信注册表重读 + 伪造检测 |
| `app/prediction/oos_evaluation/evaluation_service.py` | 改 | P0-05 透传 artifact_id |
| `app/prediction/models/multitarget.py` | 改 | P0-05 训练持久化后登记制品注册表 |
| `app/prediction/models/artifact_registry.py` | **新增** | P0-05 模型制品注册表（SQLite `model_artifacts`） |
| `tests/test_increment13_9_decision_trading.py` | **新增** | 16 类验收测试（23 用例） |

变更规模：9 个文件修改（+301/−35），2 个文件新增。

## 4. 修改前后的行为差异

- **P0-01**：修改前 `validate_cost_config(server_default)` 报 `invalid_cost_status(server_managed_default)`，买入求解全部不可行；修改后返回 `[]`（无冲突），服务器默认成本可参与**计算**但绝不进入已核验集合 → 决策落 `ESTIMATE_ONLY`，不冒充可执行。`broker_verified`/`user_confirmed` 仍可分列判定。
- **P0-02**：修改前 MAE/MFE 跨模型跨版本混合；修改后按 `symbol+horizon+model_name+model_version+feature_version+calibration_version` 独立聚合，新增模型 OOS 对比接口，各模型 MAE/MFE/Pinball/覆盖率/区间宽度/样本量/版本分列返回，样本不足→`INSUFFICIENT`。
- **P0-03**：修改前 `calibration_status` 被写成版本串；修改后拆成 `calibration_version / status / sample_count / period / coverage / expired / evidence_id` 七字段；仅有版本字符串而无独立 OOS 校准证据时状态为 `nominal_uncalibrated`（绝不显示为已校准），`_calib_ok` 要求「已验证且未过期」。
- **P0-04**：修改后引入统一价格类型 `{HISTORICAL_CLOSE, LATEST_MARKET_QUOTE, LIVE_EXECUTABLE_QUOTE, ADJUSTED_REFERENCE_PRICE, UNKNOWN}` 与 `execution_price_status`；历史快照只能得 `HISTORICAL_CLOSE/ADJUSTED_REFERENCE_PRICE`，执行资格为 `HISTORICAL_REFERENCE`，绝不 `LIVE_READY`；`LIVE_READY` 仅在真实可执行报价 + 报价时间 + 状态已知 + 规则确认 + 成本确认全部满足时成立。
- **P0-05**：修改前调用方可伪造 `model_info` 身份字段；修改后 `validator` 从 `model_artifacts` 可信表按 `artifact_id` 重读身份，调用方字段与之冲突→`REJECTED`（`artifact_identity_mismatch`），未注册→`BLOCKED`（`model_artifact_not_registered`）。

## 5. 数据库迁移情况

- 新增表 `model_artifacts`（模型制品注册表），位于 `PREDICTION_DB_PATH`（默认 `data/prediction.db`），与既有 `oos_evaluations` 同库不同表。
- 迁移为 `CREATE TABLE IF NOT EXISTS` + 逐列 `ALTER TABLE ADD COLUMN` 补列，**幂等**，不删除/不改写任何历史数据。
- 未修改 `oos_evaluations`、`stock.db`、`prediction.db` 既有表结构与数据。

## 6. API 变化

- 新增只读接口：`GET /api/prediction/oos/models?symbol=&horizon=&min_samples=` —— 按模型+版本独立返回 OOS 评价对比（`model_name/model_version/feature_version/calibration_version/sample_count/status/metrics{path_mae,path_mfe,pinball_loss,coverage_80,interval_width_80,...}`）。
- 既有 `/api/prediction/oos/{overview,aggregate,groups}` 保持兼容（`aggregate` 语义不变，仅 metrics 增补 `pinball_loss`/`market_state_distribution`）。
- 决策接口 `/api/prediction/decision/*` 结构保持兼容；`input_readiness` 增补 `price_class`/`execution_price_status`；`readiness`/`live_execution_readiness` 判定改为基于统一价格类型。

## 7. 新增测试（`tests/test_increment13_9_decision_trading.py`，23 用例）

覆盖第 3 节要求的 16 类：成本枚举一致性、各模型 OOS 独立聚合、版本不混、周期不混、`calibration_version≠status`、未验证实时价不能 `LIVE_READY`、伪造 `model_info` 不能过 OOS、买入价手工复核、卖出价手工复核、净收益与费用精确核算、最大亏损约束、跳空止损、T+1/T+3/T+5 时间退出（真实交易日历 `next_trading_day`）、价格涨跌停约束、无 OOS 正确降级 `INSUFFICIENT`、前端 API 契约与后端一致。全部为真实断言，未降低任何门禁。

## 8. 全量测试结果（实际运行输出）

- 新增测试：`pytest tests/test_increment13_9_decision_trading.py -q` → **23 passed**
- 全量：`PREDICTION_ENABLED=1 pytest tests/ -q` → **712 passed, 1 warning**（基线 689 + 新增 23）
- 编译：`python -m compileall -q app/` → **OK（exit 0）**
- ML 离线自检：`python scripts/prediction_selftest.py` → **PASS=82 FAIL=0 SKIP=0**

## 9. CI 结果

- 仓库已含 `.github/`（GitHub Actions）。本轮改动均为应用层 Python + SQLite，未引入新的系统依赖；全量单测、`compileall`、ML 自检均本地通过。
- 真实 CI（GitHub Actions）需推送分支后由远端触发；**本次提交在沙箱内完成，若沙箱无 GitHub 推送凭据，则 CI 未在远端实际运行**（见 §15 与交付说明），不虚报 CI 通过。

## 10. 当前真实 OOS 样本数量（实测）

`aggregation_service.overview(include_fixtures=False)` 实测：
```
OOS_SAMPLE_COUNT=0  ELIGIBLE_SAMPLE_COUNT=0  BLOCKED_SAMPLE_COUNT=0
REJECTED_SAMPLE_COUNT=0  OOS_STATUS=BLOCKED
```
即：**当前无任何通过准入的真实样本外评估记录**。

## 11. 真实模型是否参与正式预测

- 预测/决策链路本身已具备（多周期事件、模型竞技场、融合、Strict PIT、OOS、MAE/MFE），但**正式决策（`DECISION_OK`/`READY`）当前被证据门禁阻断**：无合格真实 OOS 样本、无独立校准证据、无实时可执行报价、服务器默认成本为估算（非券商核验）。因此**真实模型尚未产生"正式可执行"的买卖建议**，只到"可解释的估算 + 明确阻断原因"层级。

## 12. 是否能够产生真实买入价格

- **数学求解器可产出买入区间**（`solve_buy_range`，反向逐 tick 求解净收益/最大亏损/净 RR/整手/资金/涨跌停约束下的最高可行买入价），并给出合理买入上限=最高可接受价、拒绝原因、价格敏感度。
- 但受 P0-01 约束：**未核验成本（服务器默认）下结果为 `ESTIMATE_ONLY`，绝不标记 `READY`/可执行**。正式 `READY` 需券商核验成本 + 合格 OOS + 校准证据 → 当前 **BLOCKED**（诚实结论）。

## 13. 是否能够产生真实卖出价格

- `build_exit_plan` 可产出：止盈参考(P75/P90 终点情景，非承诺成交价)、首选卖出(P50)、止损(求解器独立 `stop_ref`，非 P10)、保本卖出价、时间退出日期(真实交易日历)。
- 但这些以“真实预测分布”为输入；**当前缺合格真实预测事件分布 + OOS** → 正式卖出计划 `INSUFFICIENT/BLOCKED`（诚实结论）。测试中已用手工数据验证公式与边界正确性。

## 14. 是否能够计算真实净收益

- **净收益/费用可精确、可复算**：`order_buy_cost/order_sell_proceeds/order_net_pnl` 已计入佣金最低收费、印花税、过户费、买卖双边滑点；`build_buy/build_sell` 输出 Bearish/Base/Bullish 场景的毛收益/净收益/净利润/成本明细，可由输入逐项重算（测试手工复核通过：1000 股 @100→108，佣金/印花税/过户费/滑点合计、净利 7787.92、毛收益 8000、净<毛）。
- 但“真实净收益”需以真实买入价/卖出价为前提；当前买卖价为估算级 → 净收益为**基于估算的可复算收益**，正式结论仍受证据门禁约束。

## 15. 目前仍然 BLOCKED 的原因

1. **无合格真实 OOS 样本**（ELIGIBLE=0）：`_load_mae_mfe_provenance_from_oos` 返回空 → `risk_analyzer` 判 `mae_evidence_missing` → 决策 `INSUFFICIENT`。
2. **无独立 OOS 校准证据库**：`calibration` 目前仅共形数学工具，无持久化“已验证/未过期”校准记录 → `calibration_status=nominal_uncalibrated`，`_calib_ok=False`。
3. **无实时可执行报价**：决策输入来自数据快照（历史收盘）→ `price_class=HISTORICAL_CLOSE`，`execution_price_status=HISTORICAL_REFERENCE`，绝不 `LIVE_READY`。
4. **成本为服务器默认估算**（`server_managed_default`，非券商核验）→ 只 `ESTIMATE_ONLY`，不 `READY`。
5. **交易日历/证券状态**等仍以可信快照为准，缺真实供应商实时字段时不判实时执行。

## 16. 下一阶段尚未解决的问题

- 建立**持久化校准证据库**（by model+version+horizon，记录 coverage/sample/period/expired），供 P0-03 的 `calibration_status` 真实来源。
- 打通**真实 OOS 生产闭环**：用真实预测事件 + 成熟真实标签生成 ELIGIBLE 样本，使 `_load_mae_mfe_provenance_from_oos` 产出 `OK`。
- 接入**券商核验成本**（`broker_verified` + 证据绑定）与**实时可执行报价**（带报价时间的 LIVE 源），使 `execution_price_status` 可达 `LIVE_READY`。
- 前端决策中心（Section 7）模块 A–F 的完整 ECharts 交互与「点击下钻计算依据」仍需增量实现（后端契约 `/api/prediction/decision/schema` 五区域 + `/oos/models` 已就绪，本轮未做大规模前端改造，如实标注）。

---

### 交付说明（分支/PR）

- 已在独立分支 `increment13.9-decision-trading-intelligence` 提交本轮全部改动，保留完整 Git 历史，**不合并、不改 main**。
- 目标仓库 `github.com/PengYanBen/quant` 为他人公有仓库；若沙箱不具备该仓库的推送凭据，**将如实说明并给出本地 commit 哈希与推送命令**，不伪造推送/PR/CI 结果。等待人工代码审查。
