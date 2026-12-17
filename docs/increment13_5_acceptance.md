# Increment 13.5 · 验收报告（acceptance）

- 基线 Commit：`73211e9e762908f4417f15d0dd1fb8c505ab6cbf`（branch `main`）
- 环境：Python 3.11.16 `venv`（arm64）
- 真实测试结果：**589 passed**（基线 579 + 新增 P0-01 用例 10），0 failed，1 warning
- `python -m compileall app/`：**OK**
- `python scripts/prediction_selftest.py`：**PASS=79 FAIL=0 SKIP=0**（本次运行；FAIL=0 表示 ML 依赖与模型链健康）

> 诚实声明：本报告只记录**本轮真实完成并验证**的内容。增量13.5 是覆盖 P0-01..P0-05 + P1-01..P1-03 的多日整改工程，本轮在受限环境内优先交付了**最关键、可独立验证的安全项 P0-01**；其余项已完成审查/设计（见 `docs/increment13_5_pre_audit.md`）但**未全部落地**，下方"未完成"逐项说明原因。真实行情端到端在本机无供应商数据源，如实 **BLOCKED**，不伪造。

---

## 一、本轮已实现并验证：P0-01 Strict PIT 信任边界（正式决策路径）

### 问题根因（已核实）
`prediction_events.compute_pit_status()` 用 `ev.get("trusted_publish_time")`（由 `create_prediction_event(...trusted_publish_time=...)` 直接写入事件证据）判决 strict；`validate_event_for_formal()` 又走 `compute_pit_status(_evidence_of(event))`，信任事件 JSON 自报字段。→ 调用方伪造 `trusted_publish_time=True` 即可获得 Strict PIT，本地 SHA256 也被误用于"证明供应商发布时间"。

### 修复（收紧，非放宽）
1. `app/prediction/prediction_events.py` 新增 `_db_strict_pit(event)`：Strict PIT **只能由 DB 中持久化、已验证的 `vendor_vintage_evidence` 重算**，必要条件缺一即拒绝：
   - input_data_snapshot / feature_snapshot 在 DB 存在且绑定（`feature.source_data_snapshot_id == input`）；
   - `source_record_id` 指向 `vendor_vintage_evidence`（**local_capture 单独永不升级 strict**，仅 forward_observed）；
   - 证据 `verification_status=verified`、`verified_at` 非空、provider/dataset/symbol 与事件一致、`content_hash` 与 data snapshot 一致；
   - 证据 `vendor_published_at <= prediction_cutoff`；
   - 用 **DB 的 `vendor_published_at`** 重新做时间分类必须为 `strict_pit_pass`（不信任事件里的 vendor 时间）。
2. `validate_event_for_formal(..., require_db_strict_pit=False)`：新增权威开关；`True` 时以上述 DB 证据重算 strict，**忽略事件 JSON 自报的 trusted_publish_time / local_hash_verified**。
3. `app/prediction/decision/decision_service.py`：`server_bound` 正式决策路径的逐周期事件门禁改为 `require_db_strict_pit=bool(server_bound)`。
4. 仅新增可选参数/函数，默认行为不变 → 579 旧测试全绿；**未新增 SQLite 表/列**，旧数据完全兼容。

### 验证（`tests/test_increment13_5_pit_trust.py`，10 用例全过）
覆盖任务书「五、必须增加的测试」1–9：
- 伪造 `trusted_publish_time=True`（无 DB 证据）→ 权威校验拒绝（`pit_not_strict_from_db`）；用例同时断言该事件"存储标签"仍可能是 strict，证明漏洞在正式闸门被关闭；
- 本地哈希验证（local_capture verified）不能单独证明供应商发布时间 → 拒绝（`only_local_capture_evidence_no_vendor_publish_time`）；
- 缺 vendor evidence / 缺 data_as_of / 供应商证据 symbol 不匹配 / content_hash 不匹配 / `vendor_published_at > cutoff` / feature-data 快照不匹配 / 供应商证据未 verified → 全部拒绝；
- 正例：完整真实证据（data+feature+vendor verified、published≤cutoff）→ Strict PIT 通过。

---

## 二、未完成项（诚实声明 + 原因）

| 项 | 现状 | 阻塞/原因 |
|---|---|---|
| P0-02 正常预测入口快照完整性 | 审查完成，部分改造设计 | 需与真实采集链、`predict_one` 生产状态汇总联动；本轮未改 `service.py` |
| P0-03 T+1/T+3/T+5 真实多周期事件 | 审查完成 | 需真实多周期推理分布（`multi_horizon.py` 尚未在正常事件链逐周期产事件）；禁止复制 T+1 分布，故须接入真实逐周期推理后再建事件 |
| P0-04 MAE/MFE OOS 资格体系 | 审查完成；当前 fail-closed（matured_label_path→unverified→INSUFFICIENT）方向正确 | 需真实 Walk-Forward OOS 评估记录表与逐周期计算；无真实 OOS 数据不能凭空造 valid |
| P0-05 正式决策服务器可信输入 | 审查完成 | 需服务器端可信行情读取（Data Snapshot 重建当日价/prev_close）与证券状态/规则版本化记录；改动面大，需与 API/测试协同 |
| P1-01 合理买入区间/首选买入价 | 审查完成（当前 `reasonable_buy_low`/`preferred_entry_price` 为 null） | 需入场价值/成交概率求解模块；成交概率无验证模型时须标 unknown，不能给假百分比 |
| P1-02 卖出/退出策略 | 大体已存在（breakeven/tp1/tp2/sl/time_exit 由 `formulas.build_exit_plan` 计算） | `time_exit_price` 语义较弱、触及概率未验证；本轮未强化 |
| P1-03 净收益与数学期望 | 情景 P10/P50/P90 净收益/成本已可复算；期望值已门禁（无完整分布→null） | 期望需经 OOS 验证的完整概率分布权重来源；本轮未新增 |

> 之所以未在一次性大改中全部落地：正确实现这些项需要 **(a)** 真实多周期推理分布与 walk-forward OOS 评估链、**(b)** 服务器端可信行情/规则数据源、**(c)** 与既有测试 fixture 的协同改造（现有若干测试把"伪造 trusted / None 字段"当作期望值，直接改会与正确实现冲突，需同步重写并保持门禁只收不放）。一次性大改风险高、易破坏已验证基线，故按增量推进，本轮先交付最关键且可独立验证的 P0-01。

---

## 三、真实数据计数（诚实，不伪造）

| 指标 | 数量 | 说明 |
|---|---|---|
| Vendor Vintage 证据（真实） | **0** | 本机无实时供应商发布时间源；测试中的 vendor 证据为**合成 fixture**，非生产证据 |
| Local Capture 证据（真实） | **0** | 同上，仅合成 |
| Strict PIT（真实事件） | **0** | 无真实 vendor 证据，不产出真实 strict 事件 |
| OOS 成熟标签（真实） | **0** | 无真实 OOS 评估 |

结论：**真实端到端买卖决策 = BLOCKED（证据不足）**。系统不会、也不应在本机产出真实买卖建议；所有合成测试通过仅证明**门禁逻辑正确、证据不足时正确阻断**，不代表真实市场验证通过。

---

## 四、变更文件
- `app/prediction/prediction_events.py` — 新增 `_db_strict_pit`；`validate_event_for_formal` 增 `require_db_strict_pit`
- `app/prediction/decision/decision_service.py` — 正式 `server_bound` 路径接入 `require_db_strict_pit`
- `tests/test_increment13_5_pit_trust.py` — 新增，10 用例
- `docs/increment13_5_pre_audit.md` — 新增（审查）
- `docs/increment13_5_acceptance.md` — 新增（本文件）

## 五、兼容性
- 默认行为不变（新参数默认 False）；579 旧测试全绿；SQLite 无破坏性变更；旧数据/历史 API 不受影响。
- 门禁方向为**收紧**（更少 strict、更多 INSUFFICIENT/BLOCKED），符合安全目标。

## 六、遗留与下一步
按 `docs/increment13_5_pre_audit.md` 的修改计划，逐项落地 P0-02 → P1-03，每项配套（a）真实数据链/评估记录 与（b）测试 fixture 协同改造，并保持全套 CI 绿。
