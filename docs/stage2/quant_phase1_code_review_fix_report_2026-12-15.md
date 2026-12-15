# Quant Phase 1 代码审查整改报告

**整改对象：** 依据《Quant Phase 1 代码审查报告（2026-12-15）》  
**整改日期：** 2026-12-15  
**整改范围：** `app/prediction/` 严格 PIT 门禁、数据版本化、交易日历、标签引擎、买入决策数学层，及对应测试  
**基线提交：** `366945a`（main）  
**结论：** 报告中的 **P0（2 项）、P1（6 项）全部修复**，P2 中 P2-1/P2-2 已修复，P2-3/4/5 给出结论与后续方案。全量测试 **148 passed**。

---

## 1. 整改总览

| 编号 | 严重级 | 问题 | 状态 | 主要落点 |
|---|---|---|---|---|
| P0-1 | 阻断 | Strict PIT 未校验标签真实可用时间，存在未来标签泄漏 | ✅ 已修复 | `pit_validation.py`、`phase1_training.py`(新)、`phase1_api.py`、测试 |
| P0-2 | 阻断 | `price_data_version` 非内容指纹，行情修订被误判为同一版本 | ✅ 已修复 | `data_versioning.py`(新)、`label_engine.py`、`feature_snapshot.py`、`phase1_store.py` |
| P1-1 | 高 | 交易日历权威性未进入 Strict PIT 综合门禁 | ✅ 已修复 | `pit_validation.py`、`phase1_api.py`、`phase1_store.py`、测试 |
| P1-2 | 高 | API 允许客户端传 `today`，可人为改变成熟状态 | ✅ 已修复 | `phase1_api.py` |
| P1-3 | 高 | `buy_low` 被错误设为 `stop_ref`，买入区间语义不成立 | ✅ 已修复 | `decision/formulas.py`、测试 |
| P1-4 | 高 | 买入决策未纳入真实交易单位与费用规则 | ✅ 已修复 | `decision/formulas.py`、测试 |
| P1-5 | 高 | `solve_buy_range` 接收 P10 未使用，缺悲观情景 | ✅ 已修复 | `decision/formulas.py`、测试 |
| P1-6 | 高 | `available_at` 只有日期，无市场时点 | ✅ 已修复 | `feature_snapshot.py`、`label_engine.py`、`pit_validation.py`、测试 |
| P2-1 | 中 | `save_labels()` 返回尝试数而非真实新增/复用 | ✅ 已修复 | `phase1_store.py`、`phase1_api.py` |
| P2-2 | 中 | Feature Snapshot 允许任意传入 `feature_version` | ✅ 已修复 | `phase1_api.py`、`feature_snapshot.py` |
| P2-3 | 中 | 买入区间固定 300 点网格 / `cap*0.5` 下界 | ⚠️ 部分改进 | `decision/formulas.py`（入场下界语义修正，数值网格仍在，已加约束说明） |
| P2-4 | 中 | 停牌/延迟/退市仍依赖「目标日无 K 线」启发式 | ⏳ 结论保留 | 需权威逐日证券状态源，本次不臆造 |
| P2-5 | 中 | 缺统一训练集数据契约 | ✅ 已建立 | `phase1_training.py`(新) |

> 说明：P2-3/P2-4 涉及引入外部权威数据源与数值求解器，属于架构级增强，本次给出边界说明与建议，不作为本轮修复判定项（详见第 6 节）。

---

## 2. P0 修复详情

### P0-1：Strict PIT 训练 cutoff 必须同时约束特征与标签可用时间

**问题**：旧 `select_training_labels()` 仅按 `label_status == "mature"` 过滤；`strict_pit_eligible()` 只校验特征 `available_at`，未校验标签 `label_available_at <= prediction_cutoff`。导致「现在 mature」的历史标签（目标日在 cutoff 之后）被放进历史训练集，未来收益泄漏、回测虚高。

**修复**：
- 新增 `app/prediction/phase1_training.py`，提供 **训练数据集唯一入口**：
  - `build_training_samples(...)`：对每条样本强制校验 `label_status==mature` **且** `label_available_at <= prediction_cutoff`，同时校验日历权威性、数据版本证据、特征版本/特征 PIT。返回合格样本 + 逐条排除原因。
  - `build_training_dataset_from_store(...)`：从存储层加载标签后调用上述 builder，**在 repository/loader 层强制**，而非 API 展示层过滤。
- `pit_validation.py` 新增 `validate_label_availability()`；`strict_pit_eligible()` 在传入 cutoff 时强制校验标签可用时间；`select_training_labels(labels, prediction_cutoff=None)` 支持按 cutoff 过滤。
- `phase1_api.py` 新增 `POST /api/prediction/training-samples`（模型训练取样本入口）。

**核心判据**（一条样本须全部满足）：
```
feature_available_at <= prediction_cutoff
label_available_at   <= prediction_cutoff   ← 防未来标签泄漏
label_status == mature
feature_version == expected_feature_version（有快照时）
calendar authoritative 且覆盖 target_date
data_version_evidence 充分
```

**验证**：新增 5 类用例（`tests/test_phase1_pit_validation.py`）：
1. anchor 03-01、cutoff 03-01 → 全部目标日晚于 cutoff → 拒绝；
2. 同一 T+5 在 cutoff 03-11（>= 目标 03-08）时可用；
3. T+1 成熟可用、T+20 未成熟不可用（逐周期独立）；
4. 今天已过去不得使 cutoff 前未成熟标签变可训练；
5. 混入未来标签的训练集 `ok=False` 明确失败（不是只过滤列表）。

### P0-2：行情内容级指纹与版本化快照

**问题**：旧版本仅 `data_asof|source|adjust` 字符串，不含内容 hash。供应商修订历史 K 线但 asof/source/adjust 不变时，标签唯一键不变，`INSERT OR IGNORE` 保留旧标签，无法复现。

**修复**：
- 新增 `app/prediction/data_versioning.py`：
  - `content_hash(df)`：对规范化（date 升序、浮点 round 6 位、NaN/Inf→None）的 OHLCV 内容计算 SHA-256。
  - `source_version(df)` / `price_data_version(df)`：来源元数据 + `content=<hash>`。
  - `data_snapshot_fields(df)`：`content_hash / row_count / date_min / date_max / schema_version / fetched_at`。
- `label_engine.price_data_version` 与 `feature_snapshot.source_data_version` 均改为引用内容指纹 → 修订即产生新版本、新快照 id，不覆盖旧版本。
- `phase1_store.data_snapshot_metadata` 增列并做**幂等增量迁移**（`PRAGMA table_info` + `ALTER TABLE ADD COLUMN`），快照 id 引用 `content_hash`。

**验证**：`test_P0_2_content_hash_stability_and_revision`（同内容同 hash、改一根 K 线即版本/快照 id 变）、`test_P0_2_data_snapshot_metadata_persists_content_hash`（落库含 content_hash/row_count）。

---

## 3. P1 修复详情

### P1-1：交易日历权威性进入 Strict PIT
- `pit_validation.validate_calendar_authority()`：校验当前日历 `authoritative`、每条标签 `trading_calendar_version` 存在/权威/覆盖 `target_date`；`fallback_weekday`/`unknown` 版本一律拒绝。
- `phase1_api.build_labels` 落库 `save_calendar_version(calendar_info())`；`pit/validation` 端点加载 `calendar_versions_map()` 参与判定 → 形成「保存版本 → Strict PIT 核验」闭环。
- 验证：`test_P1_1_*`（非权威拒绝、fallback 版本拒绝、权威覆盖通过）。

### P1-2：移除生产 API 的 `today`
- `LabelBuildReq` 删除 `today` 字段；成熟度仅由系统时间 + 真实行情 + 数据版本决定。`today` 注入只保留在 `compute_labels()` 供内部测试。

### P1-3：`buy_low` 与 `stop_ref` 分离
- `formulas._entry_lower_bound()`：`buy_low` 由**悲观终点 P10** 独立求得（`min(buy_high, P10)`），与 `stop_ref`（波动/最大亏损求解的风险退出价）公式完全不同。
- 缺 P10 时 `buy_low=None` + `decision_status="partial_or_na"` + `reason="entry_lower_bound_not_established"`，**绝不用止损价填充买入下沿**。
- 验证：`test_P1_3_buy_low_independent_from_stop_ref`（改 P10 只动 buy_low、stop_ref 不变；buy_low≠stop_ref）、`test_P1_3_missing_p10_returns_partial`。

### P1-4：订单级交易成本与交易单位
- 新增 `TradingCostConfig`（佣金比例+**每笔最低收费**、卖出印花税、双边过户费、单边滑点、**1 手=100 股**、每笔固定费、版本/生效日）与订单级函数 `round_lot / order_buy_cost / order_sell_proceeds / order_net_pnl`。
- 明确「理论价≠可成交价」，成本仅作可见估算假设。
- 验证：`test_P1_4_min_commission_raises_small_order_cost`（小额触发最低佣金）、`test_P1_4_round_lot`。

### P1-5：P10 纳入悲观情景
- `solve_buy_range` 真正使用 P10，输出 `scenarios = {bearish(P10/P25), base(P50), bullish(P75/P90)}` 的终点价/净收益率/净盈亏；P10 仅作终点悲观情景，**不作止损价、不称持有期最低价**。
- 验证：`test_P1_5_scenarios_present_and_use_p10`（bearish<base<bullish，bearish 终点=P10）。

### P1-6：`available_at` 升级为带时区时间戳
- 快照 `available_at` / `per_feature_available_at`、标签 `label_available_at` 统一为 `YYYY-MM-DDT15:00:00+08:00`（日线收盘后可用）。
- `pit_validation._to_ts()` 统一按 `Asia/Shanghai` 比较：date-only cutoff 视为当日 EOD；带时刻 cutoff 可拦截盘中早于收盘的误用。
- 验证：`test_P1_6_intraday_cutoff_rejects_eod_feature`（09:30 cutoff 拒绝、EOD 放行）。

---

## 4. P2 修复与结论

- **P2-1 计数语义**：`save_labels()` 返回 `{input_count, inserted_count, reused_count, rejected_count}`（用 `INSERT OR IGNORE` 的 rowcount 判定）。`labels/build` 响应 `count` 保留为「已持久化条数」向后兼容，另给 `counts` 明细。
- **P2-2 特征版本注册**：`feature_snapshot.registered_feature_versions()` 仅含当前 schema 版本；API 传入未注册 `feature_version` → 400。
- **P2-3 买入区间网格**：本轮修正了「入场下界」语义（P1-3），但数值搜索仍用 300 点网格与 `cap*0.5` 下界。解析反解/有界数值求解器 + 价格 tick/涨跌停/流动性约束列入后续（Phase 4 决策引擎）。
- **P2-4 停牌/退市**：仍依赖「目标日无 K 线」启发式；已明确区分 `target_bar_missing_suspension`（区间内缺 K 线）与 `..._not_updated_or_delisted`（超出数据末端），但无权威逐日状态源，不臆造。
- **P2-5 训练集数据契约**：由 `phase1_training.build_training_samples` 统一输出（训练数据、排除原因、特征/标签版本、cutoff、数据快照引用），Phase 2 各模型必须经此读取。

---

## 5. 遇到的问题与解决方法（实施记录）

1. **测试环境缺 pytest**：容器初始为干净 Python 3.11，`No module named pytest` → `pip install pytest pytest-asyncio` 后解决。
2. **旧用例本身编码了 P0-1 缺陷**：`test_strict_eligible_happy_path_all_mature` / `test_pit_validation_endpoint_happy` 用 `cutoff=anchor` 却断言「合格」，正是报告指出的漏洞。→ 修正为 `cutoff` 晚于所有目标日（如 `2026-12-31`），使「合格」只在标签真实可用时成立；并新增 5 类泄漏用例覆盖反例。
3. **P1-6 时间戳导致断言失败**：原测试断言 `snap["available_at"] == anchor`（纯日期）。改为时间戳后断言失败 → 更新为 `anchor + "T15:00:00+08:00"` 并新增 `available_at_date` 便利字段与盘中 cut­off 用例。
4. **`data_snapshot_metadata` 旧库缺列**：`CREATE TABLE IF NOT EXISTS` 不会给已存在表加列 → 增加 `_ensure_columns()`（`PRAGMA table_info` 判定 + `ALTER TABLE ADD COLUMN`）做幂等增量迁移。
5. **`save_labels` 返回类型由 `int` 改 `dict`**：同步更新 `phase1_api.build_labels` 调用方，`count` 取 `inserted+reused` 保持向后兼容，另附 `counts` 明细，避免既有调用/测试破坏。
6. **`_save_data_snapshot` 初期漏传 symbol**：导致数据快照元数据 symbol 为空 → 修复函数签名 `_save_data_snapshot(df, symbol)` 并在调用处传入 `body.symbol`。
7. **路由「看不到」的假象**：本机 Starlette 版本把 `include_router` 的父对象存为 `_IncludedRouter`（无 `.path`），直接遍历 `app.routes` 取 `.path` 会误报缺失 → 改用 `TestClient` 实测确认 `pit/validation`、`training-samples` 均返回 200；并确认 `app/prediction/api.py` 已 `include_router(phase1_api.router)`。
8. **时区一致性**：统一 `Asia/Shanghai`，date-only 一律按「当日收盘后 EOD」解释，避免「同一天盘中/收盘」信息混用。

---

## 6. 验证与测试结果

- 全量测试：`python3 -m pytest tests/ -q` → **148 passed**（含新增/修订用例）。
- 模块导入：`PREDICTION_ENABLED=1 python3 -c "import app.main"` 正常，预测/多周期/Phase1 路由均已挂载。
- 端点实测（TestClient，全量 app）：
  - `GET /api/prediction/pit/validation` → 200
  - `POST /api/prediction/training-samples` → 200

**新增/修订测试覆盖点：**
- P0-1 泄漏 5 类用例；P0-2 hash 稳定性/修订/落库；
- P1-1 日历权威性 3 类；P1-6 盘中 vs EOD；
- P1-3 buy_low/stop_ref 独立性、缺 P10 partial；
- P1-4 最低佣金、整手；P1-5 三情景单调性。

**刻意保留（诚实声明）**：P2-3（数值求解器/价格 tick/涨跌停）、P2-4（权威逐日停复牌源）为架构级增强，本轮不臆造数据源，留待 Phase 4 / 数据源接入阶段。

---

## 7. 变更文件清单

**新增**
- `app/prediction/data_versioning.py` —— 内容级指纹/版本化（P0-2）
- `app/prediction/phase1_training.py` —— 训练数据集唯一入口（P0-1/P1-1/P2-5）
- `docs/stage2/quant_phase1_code_review_fix_report_2026-12-15.md`（本文件）

**修改**
- `app/prediction/pit_validation.py` —— 标签可用性/日历权威性/时间戳（P0-1/P1-1/P1-6）
- `app/prediction/label_engine.py` —— 内容版本 + 时间戳可用时点（P0-2/P1-6）
- `app/prediction/feature_snapshot.py` —— 内容版本 + 时间戳可用时点 + 版本注册（P0-2/P1-6/P2-2）
- `app/prediction/phase1_store.py` —— 元数据增列&迁移 + 日历版本映射 + 计数（P0-2/P1-1/P2-1）
- `app/prediction/phase1_api.py` —— 去 `today` + 日历闭环 + 训练样本端点 + 版本守卫（P1-2/P1-1/P0-1/P2-2）
- `app/prediction/decision/formulas.py` —— buy_low/stop_ref 分离 + 订单级成本 + 三情景（P1-3/P1-4/P1-5）
- `tests/test_phase1_pit_validation.py`、`tests/test_phase1_feature_snapshot.py`、`tests/test_phase1_api.py`、`tests/test_buy_decision_math.py`

---

## 8. 最终意见

本轮整改将「严格 PIT」从「只看标签当前是否 mature」提升为「在训练 cutoff 时点可证明特征与标签均真实可用」，并补齐数据内容指纹、日历权威性、时间点精度三类可复现性基础；买入决策数学层修正了买入区间与止损价的语义混淆，纳入真实交易单位/最低佣金，并输出悲观/正常/乐观三情景。P0/P1 全部通过测试验证。

仍不应据此宣称「预测已有效」——Phase 2 训练必须经统一 Training Dataset Builder 取 PIT 合格样本；P2-3/P2-4 的数值求解与权威停复牌数据仍待后续补齐。
