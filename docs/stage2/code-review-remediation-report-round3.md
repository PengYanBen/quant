# 第三轮代码审查整改报告（P1-01 / P1-02 / P1-03）

> 依据：`docs/stage2/quant_code_review_2026-12-14_round3.md`
> 审查基准：`04c8ddf01f6679feac4820e5500139e54a1512a2`（main）
> 整改日期：2026-12-14
> 执行：AI Agent（主容器内直接改码 + 自测；经 GitHub 连接器 Proxy Git Smart HTTP 推送）

## 1. 结论摘要

按第三轮报告「第一批：先确保数据和交易约束可信」，完成三项 P1。自检 **PASS=73 / FAIL=0 / SKIP=3**（SKIP 仅 xgboost 未装分支）。

| 编号 | 标题 | 状态 |
|---|---|---|
| P1-01 | 腾讯兜底解析器可能把未复权 day 冒充 qfq | ✅ 已修复 |
| P1-02 | 历史 ST/IPO/退市状态未知时回测仍按普通规则继续 | ✅ 已修复（规则不确定性显式上报；权威逐日源仍需外部接入，见边界） |
| P1-03 | 统一涨跌停后处理失败时 fail-open 保留可用状态 | ✅ 已修复（改为 fail-closed） |

## 2. P1-01 腾讯兜底解析器可能把未复权行情冒充为前复权

**问题**：`_tencent_kline_qfq()` 用 `node.get("qfqday") or node.get("day")`，当 `qfqday` 缺失时回退普通 `day`，但仍标注 `adjust="qfq"`、`trusted_qfq=True`；且 `adjust in ("qfq","")` 会让"不复权"请求也拿到 qfq 数据。

**修复**（`app/em_client.py`）：
1. **只接受 `qfqday`**：`rows = node.get("qfqday") or []`，缺 `qfqday` 直接返回空 DataFrame（交给上层，不用 `day` 冒充 qfq）。
2. 仅 `adjust == "qfq"` 时才调用腾讯 qfq 兜底，其他复权口径保持原语义。
3. 元数据补充 `qfq_field="qfqday"`、`amount_is_estimated=True`、`volume_unit="lot"`，`trusted_qfq` 仅作审计字段（门禁不凭它单独放行）。

**验证**：新增 fixture 回归用例——仅 `qfqday` → 解析为 `source=tencent/adjust=qfq`；仅 `day`（无 `qfqday`）→ 返回空（不冒充 qfq，直接落到新浪未复权→被严格门禁拒绝）。均 PASS。

## 3. P1-02 历史 ST/IPO/退市状态未知时回测仍按普通规则继续

**问题**：`security_status.get_status()` 返回 `is_st_known/is_ipo_known/is_delisting_known=False`，但 `get_rule()` 仍按普通板块规则计算，只在 note 标注 ST 未知；回测只取一次状态用于所有历史日期，未把"状态未知"透明化，仍产出看似"确定"的分数。

**修复**（`trading_rules.py` / `security_status.py` / `walk_forward.py` / `compare.py`）：
1. `TradeRule` 新增 `status_uncertain`、`status_unknown_fields`；`get_rule()` 检查 **ST / IPO / 退市三类 known 标志**（此前只查 is_st_known），任一未知即 `status_uncertain=True` 并在 note 注明。
2. 回测按**每个预测日 `trade_date`** 读取状态（`security_status.get_status(code, trade_date=_dstr)`），不再"取一次当所有日期"。
3. `walk_forward` / `compare` 统计 `status_uncertain_days`，在 `_meta` / `_window` 输出 `rule_status_uncertain_days`、`rule_status_incomplete=True` 与明确文案「结果仅供参考，非完整交易规则校验」，**不再把未知状态当作确定结论**。

**验证**：`get_rule(status=未知)` → `status_uncertain=True`（fields=is_st,is_ipo,is_delisting）；显式状态（无 status）→ False；回测 `_meta` 含 `rule_status_incomplete=True`。均 PASS。

**边界（诚实）**：本环境无「证券状态权威逐日源」，历史逐日 ST/IPO/退市状态仍不可考；本轮实现的是"未知显式上报、不冒充确定"，要完全消除需接入外部带 `effective_from/to` 的 security_status 数据源（接口已预留 `get_status(code, trade_date)`）。

## 4. P1-03 统一涨跌停后处理失败时仍保留模型可用状态（fail-open）

**问题**：`_finalize_model()` 在 `finalize_targets()` 抛异常时只记 `targets_finalize_error`，仍返回 `available=True` 和未约束 targets，可能进入融合/API 输出；`finalize_targets` 用 `cur_close` 而非 `rule.reference_price` 算边界，一致性修正后未再校验边界。

**修复**（`runner.py` / `_common.py`）：
1. `_finalize_model()` 改为 **fail-closed**：后处理或校验失败即 `available=False`、移除 `targets`、记录错误，禁止其进入融合/输出。
2. 新增 `_validate_finalized()` 硬校验：全部分位有限、单调（P10≤…≤P90）、LOW≤CLOSE≤HIGH，否则视为不可信。
3. `finalize_targets()` 边界优先用 `rule.reference_price`（存在时），否则回退 `cur_close`；一致性修正后再裁一次边界，避免越界。

**验证**：注入含 NaN 的非法 targets → `available=False` 且 `targets` 被移除；合法 targets → 保持可用。均 PASS。

## 5. 测试与改动文件

- 自检：`PREDICTION_ENABLED=0 .venv/bin/python scripts/prediction_selftest.py` → **PASS=73 FAIL=0 SKIP=3**（含本轮 P1-01/02/03 新增回归用例全 PASS）。
- 全量改动文件通过 `ast` 语法校验。

| 文件 | 关联项 |
|---|---|
| `app/em_client.py` | P1-01（腾讯只接受 qfqday；仅 qfq 请求兜底；单位元数据） |
| `app/prediction/models/_common.py` | P1-03（reference_price 边界 + 修正后再裁 + 再校验） |
| `app/prediction/models/runner.py` | P1-03（_finalize_model fail-closed + _validate_finalized） |
| `app/prediction/trading_rules.py` | P1-02（status_uncertain + 检查 ipo/退市 known） |
| `app/prediction/security_status.py` | P1-02（status_is_uncertain 辅助） |
| `app/prediction/backtest/walk_forward.py` | P1-02（逐日状态 + rule_status 上报） |
| `app/prediction/backtest/compare.py` | P1-02（逐日状态 + rule_status 上报） |
| `scripts/prediction_selftest.py` | P1-01/02/03 回归用例 |

## 6. 本轮范围外（未处理）

- **P1-04（API 无认证 / 默认监听 0.0.0.0）**：条件性 P1，取决于是否公网部署；本轮未改（涉及部署与认证方案，需单独评估）。
- P2 系列（920 代码映射、共形区间边界、HMM 状态语义、artifact 指纹、任务去重竞态、Compare 性能、CI）属下一批，未在本轮范围。
