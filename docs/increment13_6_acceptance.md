# Increment 13.6 · P0-05 服务器端可信决策输入 + P0-02 生产证据完整性 · 验收报告

- 基线 main：`478a66ef6659003dee4e48744da48b9c7e03f34b`
- 开发分支：`increment13.6-p0-05-p0-02`
- 环境：Python 3.11.16 venv（arm64）
- 全量测试：**606 passed，0 failed，1 warning**（`pytest tests/ -q`）
- `python -m compileall app/`：**OK**　`python scripts/prediction_selftest.py`：**PASS=79 FAIL=0 SKIP=0**

> 诚实总纲：本轮聚焦 **P0-05（正式决策服务器端可信输入）** 与 **P0-02（正常预测链证据完整性 + 结构化 production_status）**，并完成 **LIVE_OBSERVED / STRICT_PIT 证据模式划分**。**未**顺手大改 P0-03/P0-04/P1-01（按要求保留，仅标注依赖）。真实行情端到端在本机无供应商发布时间源，Strict/OOS 一律 **BLOCKED/INSUFFICIENT**，不伪造。

---

## 一、问题与根因（P0-05 / P0-02）

### P0-05 正式决策客户端可信边界
根因：`decision_api._compute_server_bound` 虽用服务器端 `prediction_event_id` 取预测分布，但 `current_price / prev_close / board / is_st / trade_date / cost_config / cost_evidence / market_rule_evidence / risk_params` **全部来自客户端请求体**；`_formal_reject` 还强制要求客户端 `current_price`。价格/规则/成本可直接被请求体操控，直接影响买入价、涨跌停带、成本与最终决策。

### P0-02 生产预测链证据不完整
根因：`service.predict_one` 已生成 Data/Feature Snapshot + local_capture_evidence，但 `event_ctx` **未传 data_as_of**；生产状态只以字符串散落上报，未结构化。且 normal 流程用 local_capture（本地采集），与 P0-01 的「strict 仅接受 vendor_vintage」冲突——需要独立 LIVE_OBSERVED 模式，而非把 local_capture 冒充 strict。

### P0-01 剩余信任边界（加固）
`_db_strict_pit` 未校验 data/feature snapshot 的 symbol 一致；content_hash 一方为空时会跳过比较；时间字段仍部分取事件 JSON 自报。需读 DB、严格比对。

---

## 二、修改文件清单

| 文件 | 变更 |
|---|---|
| `app/prediction/decision/decision_input_resolver.py` | **新增**：DecisionInputResolver（服务器端可信输入解析 + risk_params 校验 + 版本化成本配置） |
| `app/prediction/decision/decision_api.py` | 正式 `/full /buy /sell` 改用 resolver；不再要求/信任客户端 current_price 等；新增 readiness 分级 |
| `app/prediction/prediction_events.py` | 新增 `classify_evidence_mode` / `_live_observed_evidence`；加固 `_db_strict_pit`；新增 `build_production_status` |
| `app/prediction/service.py` | `predict_one`：event_ctx 补 `data_as_of`；输出结构化 `production_status` |
| `tests/test_increment13_6_evidence_modes.py` | 新增（6 用例） |
| `tests/test_increment13_6_trusted_inputs.py` | 新增（7 用例） |
| `tests/test_increment13_6_production_status.py` | 新增（4 用例） |
| `tests/test_increment13_5_pit_trust.py` | fixture 对齐 DB 权威时间语义（2 处） |

---

## 三、解决方案与实现情况

### P0-05（已实现，核心）
`resolve_trusted_inputs(symbol, event, user_risk_params)`：
1. 依据事件 `input_data_snapshot_id` 从 **Data Snapshot 重建行情** → `current_price`=最新收盘、`prev_close`=前一收盘、`data_as_of`=快照日期；不再用客户端 current_price。
2. 校验 event/snapshot **symbol 一致**、df≥2 行、价格>0、**行情新鲜度**（prediction_cutoff 与 data_as_of 差 ≤ PREDICTION_MAX_STALE_DAYS）。
3. **board/is_st/security_type** 由服务器端 `security_status.get_status` 推导；**涨跌停规则**由 `trading_rules.get_rule`（按板块+历史制度版本）给出，忽略客户端 board/is_st。
4. **成本配置**用服务器端版本化默认 `TradingCostConfig`（version=cn_a_share_server_default_v1）；成本证据如实反映 cost_status（默认 estimated_default，不臆造 broker 已验证）；构造服务器端 MarketRuleEvidence。
5. **risk_params** 类型/范围/未知键严格校验（越界或未知键 → BLOCKED）。
6. 所有参与计算的价格/规则/成本/版本写入 **calculation_trace**。
- 结果：正式 `/full /buy /sell` 只在客户端提交 `symbol / prediction_event_id(s) / capital / shares / risk_params` 下工作；价格、规则、成本一律服务器端解析。
- **诚实局限**：当前从 EOD Data Snapshot 取「收盘价」作为权威价；**盘中实时报价源未接入**，故盘中决策缺少带时间戳实时快照（未用昨日收盘冒充实时价，而是要求 Data Snapshot 与 prediction_cutoff 新鲜度匹配）；独立「用户券商成本配置存储表」未落地（当前用服务器版本化默认，客户端不可覆盖已达成）。

### P0-02（已实现，结构化）
- `build_production_status(obs, prediction_events, has_distribution, evidence_mode, market_input_status)` 输出逐项 `PASS/FAIL/UNKNOWN/NOT_APPLICABLE`：data/feature snapshot、local_capture、vendor_vintage、data_as_of/first_observed_at/fetched_at/feature_available_at/prediction_cutoff、pit_qualification、prediction_event_status、distribution_status、market_input_status、cost_config_status、trading_rule_status、decision_readiness、blocked_reasons。**UNKNOWN 绝不视为 PASS**。
- `predict_one` 传递 `data_as_of` 并输出 `base["production_status"]`。

### 证据模式 STRICT_PIT / LIVE_OBSERVED / NONE（已实现）
`classify_evidence_mode(event)`：
- **STRICT_PIT**：仅由 DB 中 verified `vendor_vintage_evidence` 证据链重算（`_db_strict_pit`）。
- **LIVE_OBSERVED**：Data/Feature Snapshot 存在且 symbol 一致、feature 绑定 data snapshot、**local_capture 证据经 DB 重算 hash 通过**、采集/特征时间不晚于预测开始、数据日期不晚于 cutoff、新鲜度达标。**LIVE_OBSERVED 永不等于 strict，绝不冒充历史严格回测。**
- **NONE**：两者皆不满足。

### P0-01 加固（已实现）
`_db_strict_pit` 增：data/feature snapshot **symbol 一致**；feature 绑定同一 data snapshot；data 与 vendor `content_hash` **均非空且完全一致**（不再一方为空就跳过）；时间字段优先读 DB（data_as_of/fetched_at/feature_available_at/vendor_published_at）。`require_db_strict_pit` 默认关闭、仅正式 server_bound 路径启用，旧 lenient 行为不变；strict 未放宽。

---

## 四、SQLite 迁移说明
本轮**无 schema 变更**（未新增表/列）：resolver 复用 `data_snapshot_metadata` / `feature_snapshots` / `vendor_vintage_evidence` / `local_capture_evidence`；evidence-mode、production_status 均为纯计算。**完全向后兼容**旧库与历史 prediction_events / 决策快照；不删除、不覆盖历史证据；不将历史 local_capture 自动升级为 vendor_vintage。

---

## 五、API 修改前后对比（`/api/prediction/decision/full|buy|sell`）
| 项 | 之前 | 之后 |
|---|---|---|
| 必填 | symbol + **current_price（客户端）** | symbol + prediction_event_id(s)（**不再要客户端价格**） |
| 价格来源 | 客户端 current_price/prev_close | **服务器 Data Snapshot 重建** |
| board/is_st/规则 | 客户端 | **服务器 security_status + trading_rules** |
| 成本 | 客户端 cost_config/cost_evidence | **服务器版本化默认配置** |
| risk_params | 原样透传 | **类型/范围/未知键校验** |
| 响应新增 | — | `trusted_input_resolution`（calculation_trace）、`readiness`（LIVE_READY/LIVE_ESTIMATE/HISTORICAL_STRICT/INSUFFICIENT_EVIDENCE/BLOCKED） |
- 兼容：`/history`、`/schema`、`/horizons`、`/{id}` 不变；旧测试全绿。

---

## 六、新增测试与全量结果
新增（本轮）：
- `test_increment13_6_evidence_modes.py`（6）：真实 local_capture→LIVE_OBSERVED；local_capture 永不 strict；伪造 trusted 不 strict；缺 vendor 拒绝 strict；完整 vendor 正例；hash 不一致拒绝。
- `test_increment13_6_trusted_inputs.py`（7）：客户端改价无效、改成本无效、board/规则服务器推导（创业板 20%）、异常/未知 risk_params 拒绝、缺快照阻断、symbol 不符阻断。
- `test_increment13_6_production_status.py`（4）：结构 PASS/UNKNOWN/FAIL、BLOCKED、UNKNOWN≠PASS、STRICT→HISTORICAL_STRICT。
- 全量：**606 passed**（基线 589 + 本增量 17）。compileall OK，ML selftest FAIL=0。

## 七、LIVE_OBSERVED 与 STRICT_PIT 实际运行验证
- **LIVE_OBSERVED**：`test_live_observed_real_chain` 用真实 `observe_and_snapshot` 语义等价的确定性 local_capture 证据链（content_json + 重算 hash 通过 + 时间/新鲜度达标）→ mode=LIVE_OBSERVED，且 `validate(require_db_strict_pit=True)`=False（不冒充 strict）。
- **STRICT_PIT**：`test_strict_pit_full_vendor` 用 DB verified vendor_vintage 证据 → mode=STRICT_PIT，`validate(require_db_strict_pit=True, require_vendor_evidence=True)`=True。
- 二者严格分离，均通过断言。

## 八、真实数据计数 vs 测试 fixture（分开统计）
| 指标 | 真实数量 | 测试 fixture |
|---|---|---|
| Vendor Vintage 证据 | **0**（本机无供应商发布时间源） | 合成若干（仅测试） |
| Local Capture 证据 | **0 生产**（仅运行时产生） | 合成若干 |
| Strict PIT 事件（真实） | **0** | 合成 fixtures |
| OOS 成熟标签 | **0** | 无 |
| 真实端到端买卖决策 | **BLOCKED（缺证据）** | — |
结论：合成测试通过只证明**门禁逻辑与服务器端绑定正确、缺证据时正确阻断**，不代表真实市场验证通过。

## 九、已完成 / 未完成
**已完成并验证**：P0-05 服务器端可信价格/规则/成本解析 + risk_params 校验（+readiness）；P0-02 结构化 production_status + data_as_of 传递；LIVE_OBSERVED/STRICT_PIT/NONE 证据模式；P0-01 symbol/hash/DB-time 加固；全量 606 passed。**未完成（诚实）**：盘中实时报价接入；用户券商成本配置存储表；LIVE 事件产出完整估算买卖价（当前 server_bound 仍要求 strict → LIVE 事件落 INSUFFICIENT_EVIDENCE+readiness=LIVE_ESTIMATE，未产出完整估算价）；真实严格回测/OOS（无真实 vendor/OOS 数据）。

## 十、下一阶段依赖与方案
- **P0-04（OOS MAE/MFE）**：依赖真实 Walk-Forward 评估记录表 + vendor vintage 数据；当前 fail-closed（INSUFFICIENT）方向正确，不动。
- **P0-03（T+1/T+3/T+5 真实多周期）**：依赖逐周期真实推理分布写入 prediction_events；决策层已支持读多事件分布。禁止复制 T+1 分布。
- **P1-01（合理买入区间/首选买入价）**：依赖 P0-05 的可信价 + P0-04 的 OOS 风险；入场求解器可先作为独立可测模块落地 `reasonable_buy_low`/`preferred_entry_price`（成交概率未知须标 unknown）。
- 三者均须保持本轮新增的**服务器端可信输入**与**证据模式**不变，逐项配套真实数据链 + 测试 fixture 协同改造。

> 最终：本轮把「正式决策不再信任客户端行情/规则/成本」和「LIVE 与 STRICT 证据模式分离」落地并有测试证明；真实严格/OOS/买卖价求解仍 BLOCKED，如实标注、不编造。
