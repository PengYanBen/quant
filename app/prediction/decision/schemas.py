"""增量13 决策引擎：状态常量与版本（schemas）。

决策状态统一为：OK / NA / BLOCKED / INSUFFICIENT_EVIDENCE。
- OK：证据充分（PIT 合格 + 已校准 + 成本/规则证据确认 + MAE 齐备 + 求解器可执行）。
- INSUFFICIENT_EVIDENCE：关键证据缺失（如 MAE/PIT/校准），不下结论。
- BLOCKED：约束不可满足或硬阻塞（如交易规则/成本未确认、涨跌停无解、无可行买入价）。
- NA：可行但不推荐（如 P50 达标但 P10 悲观风险超过最大可接受亏损）。
"""
FORMULA_VERSION = "decision_engine_v1"

DECISION_OK = "OK"
DECISION_NA = "NA"
DECISION_BLOCKED = "BLOCKED"
DECISION_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"

HORIZON_ORDER = ["T+1", "T+3", "T+5"]
ALL_STATUSES = (DECISION_OK, DECISION_NA, DECISION_BLOCKED, DECISION_INSUFFICIENT)


def formal_ok(status) -> bool:
    """只有 OK 才允许作为正式交易推荐展示。"""
    return status == DECISION_OK
