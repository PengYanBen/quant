# Increment 23 — FORWARD_CAPTURE 证据策略评审与实施边界确定

> 状态：**设计评审文档（本轮只改文档，不改业务代码、不产生代码提交）**。
> 分支：`increment13.9b-calibration-oos-closedloop` @ `7636045`（PR#5 线）；`main` 未改、未合并、未 force push、未删历史。
> 依据：Increment 20/21/22 的真实证据 + 当前分支实际代码（`app/prediction/collector`、`prediction_events`、`label_engine`、`phase1_store`、`strict_pit_gate`、`oos_evaluation`）。
> 本文所有字段名均对齐**实际代码中的列/键**（见附录 A）。凡标注「新增」者为当前代码**不存在**、需后续最小改动（本轮不实施）。

---

## §0 结论摘要（先给答案）

- **目标**：为"真实前向采集、但供应商无 `vendor_published_at`"的场景，设计一条**独立、可审计**的评估资格 `FORWARD_OOS_ELIGIBLE`，**不触碰、不降低** 现有 `STRICT_PRODUCTION` / Strict PIT / VERIFIED_RAW / CORP_VERIFIED / 正式 OOS 规则。
- **核心约束**：`local_capture_observed_at` **永不**冒充 `vendor_published_at`；`FORWARD_CAPTURE` **永不**自动升级为 `STRICT_PRODUCTION`；两条路径独立记录、独立 validator、独立 OOS 轨道。
- **能/不能**：能支持"真实前向 OOS"作为**独立于严格历史 OOS 的前向观测资格**；但**它不是严格历史回测**（无 vendor 发布时刻）。真正的前向 OOS 样本必须**等待采集启动后真实累积未来行情**——本机当前无累积，故今日 `FORWARD_OOS_ELIGIBLE` 计数 = **0（NOT RUN，等待真实时间）**。这与"不得降门禁、不得伪造"一致。
- **6 个验收问题速答**见 §13。

---

## §1 两条证据路径的定义

| 维度 | A. STRICT_PRODUCTION（现有，**不变**） | B. FORWARD_CAPTURE（新增，独立） |
|---|---|---|
| 资格名 | `ELIGIBLE`（`oos_evaluation.validator`） | **`FORWARD_OOS_ELIGIBLE`**（新 validator） |
| 可信时间证据 | `vendor_published_at`（`vendor_vintage_evidence` 表、verified） | `local_capture_observed_at`（`local_capture_evidence` 表、hash 复核 verified） |
| vendor 发布时刻 | **必需** | **禁止伪造；无则保持 NULL** |
| 证据模式 | `STRICT_PIT`（`classify_evidence_mode`=`_db_strict_pit`） | **新增 `FORWARD_CAPTURE`（新枚举）** |
| 用途分级 `usage_purpose` | `STRICT_PRODUCTION` | `FORWARD_OBSERVED`（沿用现有取值） |
| 历史回填 | 只接受历史时点可证可获得的数据 | **明确拒绝历史回填**（见 §5） |
| 能否升级为 STRICT | — | **永久不可**（代码已强制：`_db_strict_pit` 只认 vendor_vintage_evidence） |
| 是否进入正式 OOS / 生产决策 | 是 | **否**（独立轨道，永不进生产聚合） |

**定义**
- **A（STRICT_PRODUCTION）**：完全沿用现有实现与门禁。任何缺 `vendor_published_at` 或原规则认可证据者，继续 `BLOCKED`。本轮**不改一行**其判定逻辑。
- **B（FORWARD_CAPTURE）**：基于"系统真实采集并持久化、且在预测截止前已可用"的证据链。它证明的是**系统可用时间**（`local_capture_observed_at`），**不等于**供应商发布时间。只用于"采集启动后真实前向"的独立评估，标注 `evidence_mode=FORWARD_CAPTURE`、`oos_track=FORWARD`。

---

## §2 状态机与资格判定规则

### 2.1 事件状态机（FORWARD_CAPTURE）
```
captured               采集成功：local_capture_evidence(verified) + data_snapshot(immutable)
  → snapshot_frozen    快照冻结：content_hash 生成且不可变
  → event_created      prediction_event 绑定 input/feature snapshot（pit 由 compute_pit_status 计算）
  → label_captured     target_date 之后真实采集到目标行情并持久化（local_capture_observed）
  → label_matured      标签成熟：label_availability_source=local_capture_observed 且 target price 实采
  → forward_oos_eligible   全部 14 项通过
（任一步失败 → REJECTED/BLOCKED，落审计）
```

### 2.2 资格判定：14 项必要条件（任一失败即拒绝并返回 reason code）
| # | 必要条件（任务 §三） | 判定实现（复用现有函数/数据） | 失败 reason code |
|---|---|---|---|
| F1 | 数据来自真实采集，非 FIXTURE | `local_capture_evidence.evidence_type=local_capture` 且无 `is_fixture` 标记 | `FIXTURE_NOT_ALLOWED` |
| F2 | Collector 已启动并记录 `collector_activation_at` | 新增 `collector_activation` 表；`capture_at >= activation_at` | `NO_COLLECTOR_ACTIVATION` / `CAPTURE_BEFORE_ACTIVATION` |
| F3 | 采集时间 ≤ `prediction_cutoff_at` | `local_capture_observed_at <= prediction_cutoff` | `CAPTURE_AFTER_CUTOFF` |
| F4 | Feature 快照在截止前完成 | `feature_snapshots.computed_at <= prediction_cutoff` | `FEATURE_AFTER_CUTOFF` |
| F5 | 事件绑定不可变 Snapshot | `input_data_snapshot_id`+`feature_snapshot_id` 存在、绑定同一 data snapshot | `SNAPSHOT_MISSING`/`SNAPSHOT_BIND_MISMATCH` |
| F6 | 所有输入有 capture evidence | 每个源快照有 verified `local_capture_evidence` | `CAPTURE_EVIDENCE_MISSING` |
| F7 | Snapshot 内容哈希重算通过 | `phase1_store.verify_local_capture_evidence` 重算 `content_hash` 一致 | `CONTENT_HASH_MISMATCH` |
| F8 | 数据真实性 + 公司行为门禁通过 | Inc21 的 `verify_raw_baostock`/`verify_corp_actions` 结果（VERIFIED_RAW + CORP_VERIFIED）挂接为证据 | `RAW_NOT_VERIFIED`/`CORP_NOT_VERIFIED` |
| F9 | 标签来自预测后真实行情 | `target_date` 交易日 > 预测截止日；标签用 post-cutoff 行情 | `LABEL_NOT_FUTURE` |
| F10 | 标签已实际采集并持久化 | 新增 `multitarget_labels.label_availability_source=local_capture_observed` + `label_matured_at` 实采 + 绑定 `local_capture_evidence_id` | `LABEL_NOT_CAPTURED`/`LABEL_SOURCE_MISSING` |
| F11 | 标签与原始事件正确绑定 | symbol/horizon/anchor 与事件一致；`label_to_event` 关联（建议新增列 `prediction_event_id`） | `LABEL_EVENT_BIND_MISMATCH` |
| F12 | 模型/算法/特征版本完整 | `model_version`+`feature_version`+`algorithm_version`（统计基线由 `algo_metadata.algorithm_version` 提供） | `MODEL_VERSION_MISSING`/`ALGO_VERSION_MISSING` |
| F13 | 无未来数据泄漏 | `feature_available_at<=prediction_cutoff` 且 `label_available_at>=prediction_created_at` 且标签仅用 post-cutoff | `FUTURE_LEAK` |
| F14 | 无重复预测样本 | 去重键 `(symbol, anchor_date, horizon, model, model_version, feature_version, prediction_cutoff)` | `DUPLICATE_SAMPLE` |

> 判定顺序 fail-fast；输出 `code` 列表 + 人读原因（§8）。

---

## §3 数据结构及字段映射

### 3.1 时间/证据字段映射（任务术语 → 现有代码位置 → 状态）
| 任务术语 | 现有代码字段/位置 | 现状 | 变更 |
|---|---|---|---|
| `vendor_published_at` | `prediction_events.vendor_published_at`；`vendor_vintage_evidence.vendor_published_at` | 存在；Baostock 为 NULL | 保留（不伪造） |
| `local_capture_observed_at` | `local_capture_evidence.captured_at` / `fetched_at`；`data_snapshot_metadata.fetched_at` | 存在（Asia/Shanghai ISO） | 增 UTC+tz+raw 派生视图（§4） |
| `feature_computed_at` | `feature_snapshots.computed_at` / `available_at`；`prediction_events.feature_available_at` | 存在 | 保留 |
| `prediction_cutoff_at` | `prediction_events.prediction_cutoff` | 存在 | 保留 |
| `prediction_created_at` | `prediction_events.created_at`（epoch）/ `prediction_completed_at` | 存在 | 保留 |
| `target_date` | `multitarget_labels.target_date` | 存在 | 保留 |
| `label_available_at` | `multitarget_labels.label_available_at` | 存在，但**当前=目标日15:00 推导** | FORWARD 路径改为"实际采集可用时刻" |
| `label_matured_at` | — | **缺失** | **新增列**（实际采集 target bar 的时刻） |
| `label_availability_source` | — | **缺失**（仅 oos validator 从 dict 读取，DB 无列） | **新增列** |
| `adjust_factor_version` | `data_snapshot_metadata.adjust_factor_version`（列存在）；`local_capture_evidence.adjust_factor_version` | 列存在，Baostock **为 NULL** → 证据校验失败 | **采集时填充**（真实 adjust_factor 派生 sha256） |
| `collector_activation_at` | — | **缺失** | **新增表 `collector_activation`** |
| 标签采集证据绑定 | `multitarget_labels.local_capture_evidence_id` | 列存在，调用方需传入 | 前向标签必须填 |
| 标签↔事件绑定 | — | 无外键（validator 按身份匹配） | **建议新增列** `multitarget_labels.prediction_event_id` |

### 3.2 需新增的最小结构（本轮不实施，仅设计）
```sql
-- 1) Collector 启动时间（区分历史回填 vs 前向采集）
CREATE TABLE IF NOT EXISTS collector_activation(
  activation_id TEXT PRIMARY KEY,
  activation_at_utc TEXT NOT NULL,      -- UTC ISO8601
  source_tz TEXT NOT NULL,              -- 原始时区，如 Asia/Shanghai
  activation_at_raw TEXT NOT NULL,      -- 原始时间字符串
  process_token TEXT, host TEXT, created REAL);
-- 幂等：同一主机首次成功启动写一条，不覆盖历史。

-- 2) multitarget_labels 增补列（向后兼容 ALTER）
ALTER TABLE multitarget_labels ADD COLUMN label_availability_source TEXT;  -- 前向标签='local_capture_observed'
ALTER TABLE multitarget_labels ADD COLUMN label_matured_at TEXT;           -- 实际采集 target bar 的时刻(UTC)
ALTER TABLE multitarget_labels ADD COLUMN prediction_event_id TEXT;        -- 标签↔事件显式绑定(建议)

-- 3) FORWARD OOS 审计（append-only，独立轨道）
CREATE TABLE IF NOT EXISTS forward_oos_audit(
  audit_id TEXT PRIMARY KEY, prediction_event_id TEXT, label_id TEXT,
  status TEXT,               -- FORWARD_OOS_ELIGIBLE / BLOCKED / REJECTED
  reasons_json TEXT,         -- [{code, detail}]
  checks_json TEXT,          -- 14 项逐条结果 + 证据哈希
  evidence_mode TEXT,        -- 'FORWARD_CAPTURE'
  created REAL);
```
> `data_snapshot_metadata.adjust_factor_version`、`local_capture_evidence.local_capture_evidence_id/.*`、`feature_snapshots.*`、`prediction_events.*`、`multitarget_labels.target_*` 等**均复用，不新建表**。

---

## §4 时间语义

### 4.1 全部时间统一存储
每条时间记录**三份**：`*_utc`（UTC ISO8601）、`source_tz`、`*_raw`（原始字符串）。现有代码用 `timeutil`（Asia/Shanghai aware ISO），迁移方案：保留原字段不动，**新增 UTC 派生视图/列**用于比较与审计，避免破坏既有严格路径。

需分别记录的时间：`vendor_published_at`、`local_capture_observed_at`、`feature_computed_at`、`prediction_cutoff_at`、`prediction_created_at`、`target_date`、`label_available_at`、`label_matured_at`。

### 4.2 强制不等式（FORWARD 路径判定，全部按 UTC 比较）
1. `local_capture_observed_at <= prediction_cutoff_at`
2. `feature_computed_at        <= prediction_cutoff_at`
3. `prediction_created_at      >= prediction_cutoff_at`
4. `label_available_at         >= prediction_created_at`
5. `label_matured_at           >= label_available_at` 且 `label_matured_at` 必须是**目标日收盘后真实采集**到该 bar 的时刻。

> **关键更正（对现状）**：现在 `label_available_at = target_date + "T15:00:00+08:00"` 是**推导值**，不满足"必须依据实际未来行情采集证据"。FORWARD 路径要求以 `label_matured_at`（真实采集）为准，`label_available_at` 仅作最早理论可用下界。

---

## §5 历史回填隔离规则

- **`collector_activation_at`**：Collector **首次成功启动并启用前向采集**时写入（新增表）。之后每次采集的 `local_capture_observed_at >= collector_activation_at`。
- **历史回填判定**：任一数据 `data_as_of < collector_activation_at 当日`（或 `local_capture_observed_at < collector_activation_at`）→ 归为 **`historical_non_pit`（历史回填）**，**不得**进入 FORWARD 证据链；可作当前预测的历史特征，但**不得据此生成历史 OOS 样本**。
- **前向采集判定**：`capture_at >= activation_at` **且** `data_as_of >= activation 当日` **且** 该数据为 Collector 启动后**持续观测**所得 → `forward_observed`。
- **修订版本**：qfq/hfq 历史修订保留旧 snapshot + 指纹（`data_snapshot_metadata` 以 `content_hash` 为标识、`UNIQUE` 不覆盖）；旧预测继续绑定旧 snapshot，**不静默重算**。
- 现状核对：当前代码 `snapshot_service.classify_pit` **已实现** `historical_non_pit` / `forward_observed` / `strict_pit_pass` / `blocked` / `unknown` 五态，且 `_day(data_as_of) < _day(first_observed)` → `historical_non_pit`。**新增的只是 `collector_activation_at` 这一"绝对基准"**，防止"用今天的下载时间把很早的历史数据当前向"。

---

## §6 标签成熟规则（检查现状 + 目标）

### 6.1 现状（`label_engine.py` / `multitarget_labels`）
- `label_availability_source`：**无此列**（`oos_evaluation.validator` 从 dict `.get()` 读取，但 DB 落库时恒为 None）→ **缺失**。
- 实际采集时间：`label_available_at` 为 `_close_ts(target)=target 15:00` **推导值**，非实际采集时间 → **缺失真实采集时间**。
- 绑定来源 capture_id：`multitarget_labels.local_capture_evidence_id` **列存在**（调用方传入；`compute_multitarget_labels` 默认 None）→ **需前向标签填真实 evidence**。
- 标签版本：`UNIQUE(symbol, anchor_date, horizon, price_data_version, calculation_version)` **提供版本化、防覆盖**；无显式 revision 计数 → **部分具备**。
- 追踪原始目标价：`target_open/high/low/close`、`target_return`、`path_*` **存在** → **具备**。

### 6.2 目标（FORWARD 标签要求）
1. 前向标签显式 `label_availability_source = 'local_capture_observed'`。
2. 必须绑定真实 `local_capture_evidence_id`（该证据指向采集目标日行情的 data_snapshot，且 verified）。
3. `label_matured_at = 实际采集到该 target bar 的 captured_at`（UTC），**不**用 `target_date+15:00` 推导成熟。
4. 成熟前置：`label_status='mature'` 且 `target_*` 实采非空 且 上述证据齐全；否则 `pending`/`unavailable`/`invalid`。
5. **无实际采集证据的成熟标签不得进入 FORWARD OOS**（F10 强制）。
6. 修订保留旧标签（UNIQUE 约束），`price_data_version` 变即新标签，旧预测绑定旧标签。

---

## §7 Validator 设计（独立实现，不改现有 strict validator）

### 7.1 新增独立模块 `app/prediction/oos_evaluation/forward_capture_validator.py`（本轮不写，仅设计）
```text
validate_forward_oos(prediction_event_id, label_id, *, expected_symbol, expected_horizon,
                     model_info, fixture_mode=False) -> Verdict
Verdict = {
  status: FORWARD_OOS_ELIGIBLE | BLOCKED | REJECTED,
  reasons: [{code, detail}],
  checks:  {F1..F14: {ok, detail, evidence_hash}},
  evidence_mode: "FORWARD_CAPTURE",
  oos_track: "FORWARD",
}
```
- **复用但只读**：`phase1_store.get_data_snapshot/get_feature_snapshot/get_local_capture_evidence/verify_local_capture_evidence`、`prediction_events.get_event_distribution/classify_evidence_mode`、`label_engine`/`multitarget_labels`、Inc21 的 `verify_raw_baostock`/`verify_corp_actions` 结果。
- **不调用** `_db_strict_pit`、**不改** `oos_evaluation.validator.py`、**不写** `evidence_mode=STRICT`。
- **只读判定，不写正式库**；结果写 `forward_oos_audit`（append-only）。
- `fixture_mode=True` → 直接 `REJECTED(FIXTURE_NOT_ALLOWED)`，防止 FIXTURE 混入真实前向。

### 7.2 与现有 `oos_evaluation.validator` 的关系
- 现有 validator = **STRICT-only**，`evidence_mode` 必须 `EVIDENCE_STRICT`；本地证据最多 `LIVE_OBSERVED`，永远 `BLOCKED`。**本条不变。**
- 新 validator 是**并列**的第二实现，其 `EVIDENCE_FORWARD_CAPTURE` **不在**现有 validator 的接受集合内 → 结构性保证 FORWARD 结果无法被现有正式 OOS/生产消费。

---

## §8 失败原因与审计记录

### 8.1 reason code（枚举，稳定可机读）
`FIXTURE_NOT_ALLOWED`, `NO_COLLECTOR_ACTIVATION`, `CAPTURE_BEFORE_ACTIVATION`, `CAPTURE_AFTER_CUTOFF`, `FEATURE_AFTER_CUTOFF`, `SNAPSHOT_MISSING`, `SNAPSHOT_BIND_MISMATCH`, `CAPTURE_EVIDENCE_MISSING`, `CONTENT_HASH_MISMATCH`, `RAW_NOT_VERIFIED`, `CORP_NOT_VERIFIED`, `LABEL_NOT_FUTURE`, `LABEL_NOT_CAPTURED`, `LABEL_SOURCE_MISSING`, `LABEL_EVENT_BIND_MISMATCH`, `MODEL_VERSION_MISSING`, `ALGO_VERSION_MISSING`, `FUTURE_LEAK`, `DUPLICATE_SAMPLE`, `ADJUST_FACTOR_VERSION_MISSING`。

### 8.2 审计记录（`forward_oos_audit`，append-only）
每条包含：`audit_id, prediction_event_id, label_id, status, reasons_json(全部失败码+明细), checks_json(14 项 + 证据哈希: content_hash / local_capture_evidence_id / 各时间戳), evidence_mode, created`。可追溯到原始 data_snapshot content_hash 与 local_capture_evidence。

---

## §9 与现有 Strict PIT 的隔离证明

**证明（基于当前代码，非假设）**
1. **STRICT 只认 vendor 证据**：`prediction_events._db_strict_pit` 读取 `phase1_store.get_vendor_vintage_evidence(...)`；`local_capture_evidence` 仅触发 `only_local_capture_evidence_no_vendor_publish_time` → STRICT 不可得（源码注释："local_capture 证据单独永不升级为 strict（至多 LIVE_OBSERVED）"）。
2. **classify_pit_status 硬约束**：`classify_pit_status` 中 `if base==PIT_STRICT and not has_trusted_publish_time: return PIT_FORWARD` —— 无 trusted 发布时刻即便其他都满足也降为 FORWARD。FORWARD 通道**不向其注入** trusted_publish_time。
3. **正式 OOS 只认 STRICT**：`oos_evaluation.validator` 要求 `evidence_mode == EVIDENCE_STRICT`；`EVIDENCE_LIVE`/`NONE` 一律 `BLOCKED`。`EVIDENCE_FORWARD_CAPTURE` 为新增枚举，**不在**其接受集合。
4. **数据/表隔离**：FORWARD 证据只用 `local_capture_evidence`；STRICT 证据只用 `vendor_vintage_evidence`。二者表不同、`source_record_id` 命名空间不同。
5. **聚合隔离**：正式 OOS 聚合 `aggregation_service` 只消费 `ELIGIBLE`（strict validator 产出）；FORWARD 结果写 `forward_oos_audit` 独立表、独立 route `oos/forward/*`，进入前端时标注 `oos_track=FORWARD`，**不进入**生产决策。
6. **不降低门禁**：本文所有改动只在**新增**列/表/validator；不删除、不弱化任何现有 strict 检查（`vendor_published_at<=cutoff`、内容 hash 一致、快照绑定、VERIFIED_RAW、CORP_VERIFIED 全部保留）。

结论：`FORWARD_CAPTURE` 与 `STRICT_PRODUCTION` **结构性完全隔离**；FORWARD 永远无法产生 STRICT 资格。

---

## §10 最小实施计划与验收标准

### 10.1 最小实施计划（分阶段；本轮只到"文档"）
- **S0（本轮）**：仅本文档。**不改业务代码、不 commit。**
- S1｜Schema 迁移（最小）：新增 `collector_activation` 表、`forward_oos_audit` 表；`multitarget_labels` ALTER 增列 `label_availability_source/label_matured_at/prediction_event_id`。均**向后兼容、不删旧列**。
- S2｜Collector 前向字段：首次启动写 `collector_activation`；采集时填 `data_snapshot_metadata.adjust_factor_version`（真实 adjust_factor 的 sha256）；前向标签写 `label_availability_source=local_capture_observed` + `label_matured_at`（实采时刻）+ `local_capture_evidence_id`。
- S3｜事件/模型身份：`create_prediction_event` 记录 `algo_metadata.algorithm_version`；保证 `feature_available_at<=prediction_started_at`。
- S4｜新 validator + route：`forward_capture_validator.py` + `GET /api/prediction/oos/forward/{overview,eligibility}`（只读），写 `forward_oos_audit`。
- S5｜测试：为 14 项 + §12 矩阵加单测（hermetic，FIXTURE 明确标记）。

### 10.2 验收标准
- 在不改 `STRICT_PRODUCTION`/Strict PIT/VERIFIED_RAW/CORP_VERIFIED/正式 OOS 任何判定的前提下，新增 `FORWARD_OOS_ELIGIBLE` 独立资格、独立 validator、独立审计表。
- 满足 §13 六问，且 §12 矩阵全部符合预期。
- 真正 `FORWARD_OOS_ELIGIBLE` 计数 = "采集启动后、真实成熟" 的事件数（今日本机=0，属正常等待）。

---

## §11 对 Increment 22 暴露问题的处置映射（§七）

| Inc22 问题 | 处置（设计层） | 涉及字段/位置 |
|---|---|---|
| 1 `adjust_factor_version` 缺失 | 采集时用真实 `adjust_factor`（`query_adjust_factor`）内容 sha256 填充 | `data_snapshot_metadata.adjust_factor_version`（列已存在）+ `local_capture_evidence.adjust_factor_version` |
| 2 `label_availability_source` 缺失 | 新增列；前向标签置 `local_capture_observed` | `multitarget_labels.label_availability_source`（**新增**） |
| 3 `feature_available_after_start` | 采集顺序保证 `feature_computed_at` 先于 `prediction_started_at`；validator 校验 `feature_available_at<=prediction_started_at` | 事件创建顺序 + 校验 |
| 4 `baseline_algorithm_version_missing` | 事件记录 `algo_metadata.algorithm_version`（validator 已支持从事件 algo_meta/model_version 回填） | `prediction_events.algo_metadata_json` |
| 5 FIXTURE 与真实前向混用风险 | `fixture_mode`/`is_fixture` 标记；FORWARD validator 见到即 `REJECTED(FIXTURE_NOT_ALLOWED)`；FIXTURE 用独立库/独立标记 | validator + 采集标记 |

> 以上均为**设计**；不通过删除 validator 检查来"通过"。

---

## §12 验证矩阵（实施后必测，12 场景）

| # | 场景 | 期望 |
|---|---|---|
| 1 | 历史回填数据申请 FORWARD | `REJECTED / CAPTURE_BEFORE_ACTIVATION`（或 `historical_non_pit`） |
| 2 | Collector 启动后真实采集 | 满足前置，可进入后续判定 |
| 3 | 采集时间晚于 cutoff | `REJECTED / CAPTURE_AFTER_CUTOFF` |
| 4 | Feature 完成晚于 cutoff | `REJECTED / FEATURE_AFTER_CUTOFF` |
| 5 | Snapshot 被修改 | `BLOCKED / CONTENT_HASH_MISMATCH` |
| 6 | 缺 adjust_factor_version | `REJECTED / ADJUST_FACTOR_VERSION_MISSING` |
| 7 | 标签尚未采集 | `BLOCKED / LABEL_NOT_CAPTURED` |
| 8 | 缺 label_availability_source | `REJECTED / LABEL_SOURCE_MISSING` |
| 9 | 重复标签 | 不产生重复 OOS 样本 → `DUPLICATE_SAMPLE` 去重 |
| 10 | STRICT_PRODUCTION 旧规则 | **完全不变**（回归测试绿） |
| 11 | FORWARD 尝试升级 STRICT | **不可能**（`evidence_mode` 非 STRICT，`_db_strict_pit` 拒绝） |
| 12 | FIXTURE 样本混入 | `REJECTED / FIXTURE_NOT_ALLOWED` |

---

## §13 最终验收：6 问明确回答（§十）

1. **能否在不降低 Strict PIT 的情况下支持真实前向 OOS？**
   **能——但需区分语义**：作为**独立的前向观测资格 `FORWARD_OOS_ELIGIBLE`**，可以；它**不是**严格历史回测，不获得 `STRICT_PRODUCTION`，不进入生产。现有 Strict 规则一行不改。
2. **新通道是否有独立的资格和证据记录？**
   **是**：独立资格名、独立 `forward_capture_validator`、独立 `evidence_mode=FORWARD_CAPTURE`、独立 `forward_oos_audit` 审计表、独立 route 与 OOS 轨道。
3. **能否保证历史回填绝不混入前向样本？**
   **能（设计）**：以 `collector_activation_at` 为绝对基准，`capture_at/data_as_of < activation` 一律 `historical_non_pit` 拒绝；且标签须来自预测后的真实采集（`label_matured_at`）。前提是**先真实启动 Collector 并累积**——当前无累积史。
4. **标签是否由未来真实采集证据证明成熟？**
   **必须如此且当前尚未实现**：设计上要求 `label_availability_source=local_capture_observed` + `label_matured_at=实采 target bar 时刻` + 绑定 verified `local_capture_evidence_id`。现有代码 `label_available_at` 仍是 `target+15:00` 推导，**需按 S1/S2 实施**才成立。
5. **统计模型是否也能具备完整算法版本？**
   **能**：`algorithm_version` 由 `model_info` 或事件 `algo_metadata.algorithm_version` 提供（现有 validator 已支持回填）；只需确保事件记录该字段（S3）。
6. **两条路径是否完全隔离？**
   **是**：STRICT 仅认 `vendor_vintage_evidence`；`local_capture` 永不升级 STRICT；FORWARD 用新增证据模式与独立 validator/表/route；正式 OOS 聚合只消费 STRICT `ELIGIBLE`。结构性隔离，见 §9。

**无法回避的客观限制（如实说明）**：真实前向 OOS 必须**等待 Collector 启动后真实交易日累积**——本机无累积史，故今日无任何 `FORWARD_OOS_ELIGIBLE` 样本（NOT RUN，等待真实时间）。这一点不可用任何"降门禁/伪造时间"绕过。

---

## 附录 A：字段与函数对照（引用真实代码）
- 采集证据：`phase1_store.local_capture_evidence(evidence_id, evidence_type, provider, dataset, symbol, data_snapshot_id, content_hash, source_version, adjust_method, adjust_factor_version, schema_version, captured_at, fetched_at, verification_status, verified_at, UNIQUE(symbol,data_snapshot_id,content_hash))`
- 数据快照：`phase1_store.data_snapshot_metadata(snapshot_id, symbol, source, adjust, data_asof, content_hash, schema_version, fetched_at, content_json, source_version, adjust_method, adjust_factor_version)`
- 特征快照：`phase1_store.feature_snapshots(... computed_at/available_at ...)`
- 预测事件：`prediction_events.create_prediction_event(...)`；`_EVENT_COLS`（含 `prediction_cutoff, vendor_published_at, first_observed_at, data_as_of, data_fetched_at, algo_metadata_json, usage_purpose`）
- 证据分类：`prediction_events.classify_evidence_mode` → `STRICT_PIT / LIVE_OBSERVED / NONE`；`_db_strict_pit`（只认 vendor_vintage_evidence）、`_live_observed_evidence`（local_capture）
- PIT 分类：`snapshot_service.classify_pit` / `prediction_events.classify_pit_status`（`has_trusted_publish_time` 才 STRICT）
- 标签：`label_engine.compute_multitarget_labels` / `_mt_mk`（含 `label_available_at=None, label_status, local_capture_evidence_id=None`）；`phase1_store.multitarget_labels`（无 `label_availability_source`）
- 正式 OOS：`oos_evaluation.validator.validate`（`EVIDENCE_STRICT` 才可 `ELIGIBLE`）；`schemas.ELIGIBLE/BLOCKED/REJECTED`
- 公司行为/原始价门禁（Increment 21 POC 复用）：`research.baostock_verify.verify_raw_baostock / verify_corp_actions`

_本文件为设计评审，不含业务代码改动，未产生代码提交。_
