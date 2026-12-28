"""Structured, user-facing reasons for unavailable decision fields.

The decision formulas remain the only source of prices, shares, costs and P&L.
This module only describes why a field is absent, blocked or merely estimated.
It returns Chinese explanations and the evidence required to unblock a field;
the UI must not infer prices from these diagnostics.
"""
from __future__ import annotations

from typing import Any


ENTRY_LOW = "buy.reasonable_buy_low"
MAX_BUY = "buy.max_acceptable_buy_price"
PREFERRED_ENTRY = "buy.preferred_entry_price"
ORDER_SHARES = "buy.order_shares"
TAKE_PROFIT_1 = "sell.take_profit_1"
TAKE_PROFIT_2 = "sell.take_profit_2"
STOP_LOSS = "sell.stop_loss_price"
EXIT_DATE = "sell.time_exit_date"
EXIT_RATIO = "sell.exit_tranches.recommended_ratio"
SCENARIO_PNL = "sell.scenario_pnl"
NET_BREAKDOWN = "sell.net_profit_breakdown"
EXPECTED_RETURN = "buy.expected_net_return"
MAE_RISK = "risk.mae"
OOS_COUNT = "oos.sample_count"
CALIBRATION = "calibration.status"

CORE_FIELDS = (
    ENTRY_LOW, MAX_BUY, PREFERRED_ENTRY, ORDER_SHARES, TAKE_PROFIT_1,
    TAKE_PROFIT_2, STOP_LOSS, EXIT_DATE, EXIT_RATIO, SCENARIO_PNL,
    NET_BREAKDOWN, EXPECTED_RETURN, MAE_RISK, OOS_COUNT, CALIBRATION,
)

_CATALOG = {
    "RISK_EVIDENCE_INSUFFICIENT": (
        "风险证据不足，买入与卖出计划暂不生成。",
        ["同模型、同周期、同制品且标签已成熟的 MAE/MFE 样本"],
    ),
    "MAE_SAMPLE_INSUFFICIENT": (
        "同身份、同周期的 MAE 历史样本不足，系统没有用小样本或均值冒充所选风险分位。",
        ["至少 20 个成熟且计算版本一致的样本；具体缺口见 sample_count 与 min_sample_count"],
    ),
    "MAE_EVIDENCE_MISSING": (
        "当前基准日之前没有可用的同身份 MAE 风险样本。",
        ["先积累标签已成熟、时间上严格早于预测日的历史路径样本"],
    ),
    "MAE_VERSION_INCONSISTENT": (
        "MAE 样本的计算版本与当前决策版本不一致，不能混用。",
        ["使用同一 MAE 计算版本重新生成或绑定历史路径样本"],
    ),
    "BUY_CONSTRAINTS_NOT_SATISFIED": (
        "在当前价格、资金、费用、止损距离、净收益和风险收益比约束下没有可行买价。",
        ["查看 solve_trace 中各约束拒绝计数；不得为产生买价而放宽门禁"],
    ),
    "P10_RISK_LIMIT_FAILED": (
        "P10 悲观情景净收益低于最大可接受亏损，买入被拒绝。",
        ["只有在预测与风险证据改善、且仍满足既定风险上限时才可能解除"],
    ),
    "ENTRY_LOW_NOT_VALIDATED": (
        "最高可接受买价可以计算，但买入价下限尚未通过独立历史验证。",
        ["Walk-forward 候选价格的触达、次日开盘成交、MAE/MFE 与净收益验证",
         "独立时间 Holdout 达到预先设定的样本量和稳定性要求"],
    ),
    "ENTRY_PRICE_NOT_AVAILABLE": (
        "没有可用的已验证入场价格，因此无法生成该字段。",
        ["有效预测、可行买入求解和入场价格证据"],
    ),
    "ORDER_SIZE_NOT_AVAILABLE": (
        "缺少可行买价、合法整手股数或足够资金，无法给出建议股数。",
        ["可行买价、计划资金、A 股整手规则和订单成本校验"],
    ),
    "BLOCKED_BY_ENTRY": (
        "上游买入条件未通过，卖出计划没有可对应的持仓数量和买入成本。",
        ["先解除上游买入阻断；这不是“没有卖出历史数据”"],
    ),
    "BLOCKED_HORIZON_T1": (
        "T+1 预测的目标日就是次日买入日；A 股当日买入不能当日卖出，且没有 T+2 退出预测分布。",
        ["改用 T+2 或 T+3，或生成与最早可卖日匹配的预测；不能把 T+1 收盘预测当成 T+2 卖出预测"],
    ),
    "EXIT_DISTRIBUTION_MISMATCH": (
        "计划退出日与预测目标日不一致，系统拒绝借用其他日期的预测分布计算卖出收益。",
        ["同一目标日期的退出分布，或明确标记为不匹配并保持阻断"],
    ),
    "EXIT_PRICE_NOT_AVAILABLE": (
        "卖出所需的预测分位、买入价或持股数量不完整。",
        ["匹配退出日的 P50/P75/P90 分布、可行买价和股数"],
    ),
    "TP2_TOUCH_EVIDENCE_INSUFFICIENT": (
        "第二止盈价只是 P90 终点情景，尚无可用于正式建议的独立历史触达率与净收益验证。",
        ["独立 Holdout 的 TP2 触达、成交、路径顺序和净收益对比证据"],
    ),
    "TP1_SCENARIO_UNVERIFIED": (
        "第一止盈价来自 P75 终点情景，不代表盘中一定触及或能够成交。",
        ["历史触达率、成交率和同日止损/止盈路径顺序验证"],
    ),
    "EXIT_RATIO_NOT_VALIDATED": (
        "尚未证明分批卖出相对整仓退出具有稳定的净收益或回撤优势，因此不推荐 50/50 等比例。",
        ["独立时间 Holdout 上整仓与 50/50、50/30/20 等策略的净收益、回撤和成交率对比"],
    ),
    "EXPECTED_RETURN_DISTRIBUTION_INSUFFICIENT": (
        "只有 P10/P50/P90 情景，没有完整概率分布或有依据的样本外权重，不能计算概率加权期望收益。",
        ["完整预测分布或经过验证的情景概率；P50 净收益不得冒充期望净收益"],
    ),
    "SCENARIO_PNL_NOT_AVAILABLE": (
        "缺少买入价、股数或对应预测分位，无法计算该情景的双边费用和净盈亏。",
        ["可行买入计划、股数、预测终点价和费用配置"],
    ),
    "OOS_SAMPLE_INSUFFICIENT": (
        "当前模型、周期和制品缺少足够的前向样本外证据；历史回放不等同于生产前向 OOS。",
        ["同身份、标签成熟、严格 PIT 的前向 OOS 样本"],
    ),
    "CALIBRATION_NOT_VALIDATED": (
        "当前使用名义未校准区间，P10–P90 不保证具有 80% 的实际覆盖率。",
        ["同身份、同周期且未过期的独立校准证据"],
    ),
    "NOT_AVAILABLE": (
        "后端当前没有该字段的数据。",
        ["对应数据源或成功完成的计算"],
    ),
}

_RISK_CODE_MAP = (
    ("mae_quantile_insufficient_samples", "MAE_SAMPLE_INSUFFICIENT"),
    ("mae_evidence_missing", "MAE_EVIDENCE_MISSING"),
    ("mae_quantile_unavailable", "MAE_EVIDENCE_MISSING"),
    ("mae_risk_quantile_unavailable", "MAE_SAMPLE_INSUFFICIENT"),
    ("mae_calculation_version_inconsistent", "MAE_VERSION_INCONSISTENT"),
    ("mae_quantile_version_mismatch", "MAE_VERSION_INCONSISTENT"),
)


def make(status: str, reason_code: str, message_zh: str | None = None,
         required_evidence: list[str] | None = None, **extra: Any) -> dict:
    default_message, default_evidence = _CATALOG.get(
        reason_code, _CATALOG["NOT_AVAILABLE"])
    item = {
        "status": status,
        "reason_code": reason_code,
        "message_zh": message_zh or default_message,
        "required_evidence": list(required_evidence or default_evidence),
    }
    item.update(extra)
    return item


def risk_reason_code(reason: str | None) -> str:
    text = str(reason or "")
    for prefix, code in _RISK_CODE_MAP:
        if text.startswith(prefix):
            return code
    return "RISK_EVIDENCE_INSUFFICIENT"


def buy_failure_code(buy: dict | None) -> str:
    buy = buy or {}
    p10 = buy.get("p10_risk") or {}
    if p10.get("result") in ("FAIL", "INSUFFICIENT_EVIDENCE"):
        return ("P10_RISK_LIMIT_FAILED" if p10.get("result") == "FAIL"
                else "RISK_EVIDENCE_INSUFFICIENT")
    reason = str(buy.get("reason") or buy.get("buy_reason") or "")
    if reason.startswith("p10_") or "最大可接受亏损" in reason:
        return "P10_RISK_LIMIT_FAILED"
    if "risk" in reason and ("insufficient" in reason or "证据" in reason):
        return "RISK_EVIDENCE_INSUFFICIENT"
    return "BUY_CONSTRAINTS_NOT_SATISFIED"


def _put(fields: dict, path: str, status: str, code: str, **extra) -> None:
    fields[path] = make(status, code, **extra)


def diagnose_fields(*, risk: dict | None = None, buy: dict | None = None,
                    sell: dict | None = None, horizon: int | None = None,
                    date_contract: dict | None = None, oos: dict | None = None,
                    calibration: dict | None = None,
                    entry_validation: dict | None = None,
                    expected_distribution: bool = False,
                    entry_block_code: str | None = None) -> dict:
    """Return per-field status and a blocked subset for one horizon.

    Numeric values are not copied or recomputed. ``value_visible_simple=False``
    lets professional mode retain a diagnostic number while normal mode hides
    an unverified recommendation (notably TP2).
    """
    risk = risk or {}
    buy = buy or {}
    sell = sell or {}
    date_contract = date_contract or {}
    oos = oos or {}
    calibration = calibration or {}
    entry_validation = entry_validation or {}
    fields: dict[str, dict] = {}

    risk_reasons = list(risk.get("reasons") or [])
    risk_ok = risk.get("status") in (None, "OK")
    risk_code = risk_reason_code(risk_reasons[0] if risk_reasons else None)
    sample_count = risk.get("mae_sample_count")
    risk_extra = {"sample_count": sample_count, "min_sample_count": 20}
    if not risk_ok or risk.get("mae") is None:
        _put(fields, MAE_RISK, "INSUFFICIENT_EVIDENCE", risk_code, **risk_extra)
    else:
        _put(fields, MAE_RISK, "ESTIMATED", "MAE_HISTORICAL_RISK_ESTIMATE",
             message_zh="MAE 来自现有历史/样本外路径统计；它用于止损风险估计，不代表未来最大亏损。",
             sample_count=sample_count)

    feasible = bool(buy.get("feasible"))
    buy_code = (risk_code if not risk_ok else buy_failure_code(buy)) if not feasible else None
    effective_entry_block = entry_block_code or buy_code
    upstream = ({"upstream_reason_code": effective_entry_block}
                if effective_entry_block else {})

    low = buy.get("reasonable_buy_low", buy.get("buy_low"))
    if low is not None and low != "":
        ev_status = str(entry_validation.get("status") or "VERIFIED")
        _put(fields, ENTRY_LOW, ev_status,
             "ENTRY_LOW_VALIDATED" if ev_status == "VERIFIED" else "ENTRY_LOW_ESTIMATED",
             message_zh="买入下限只来自后端入场验证结果；不是涨跌停价或 UI 推算值。")
    elif feasible:
        _put(fields, ENTRY_LOW, "INSUFFICIENT_EVIDENCE", "ENTRY_LOW_NOT_VALIDATED",
             holdout_sample_count=entry_validation.get("holdout_sample_count"),
             min_holdout_samples=entry_validation.get("min_holdout_samples"))
    else:
        _put(fields, ENTRY_LOW, "BLOCKED", buy_code or "ENTRY_PRICE_NOT_AVAILABLE", **upstream)

    if buy.get("max_acceptable_buy_price", buy.get("buy_high")) is not None and effective_entry_block:
        _put(fields, MAX_BUY, "BLOCKED", effective_entry_block,
             value_visible_simple=False, **upstream)
    elif buy.get("max_acceptable_buy_price", buy.get("buy_high")) is not None:
        _put(fields, MAX_BUY, "ESTIMATED", "MAX_BUY_SOLVER_ESTIMATE",
             message_zh="这是后端在当前费用、资金和风险约束下求出的最高可接受买价；不是上涨保证。")
    else:
        _put(fields, MAX_BUY, "BLOCKED" if not risk_ok else "INSUFFICIENT_EVIDENCE",
             buy_code or "ENTRY_PRICE_NOT_AVAILABLE", **upstream)

    if buy.get("preferred_entry_price") is not None:
        _put(fields, PREFERRED_ENTRY, "ESTIMATED", "PREFERRED_ENTRY_FROM_VALIDATED_LOW",
             message_zh="首选挂单价来自后端已验证入场区间，不由最高价或区间中点推算。")
    elif feasible:
        _put(fields, PREFERRED_ENTRY, "INSUFFICIENT_EVIDENCE", "ENTRY_LOW_NOT_VALIDATED")
    else:
        _put(fields, PREFERRED_ENTRY, "BLOCKED", buy_code or "ENTRY_PRICE_NOT_AVAILABLE", **upstream)

    if buy.get("order_shares") is not None and effective_entry_block:
        _put(fields, ORDER_SHARES, "BLOCKED", effective_entry_block,
             value_visible_simple=False, **upstream)
    elif buy.get("order_shares") is not None:
        _put(fields, ORDER_SHARES, "ESTIMATED", "ORDER_SIZE_SOLVED_FROM_CAPITAL",
             message_zh="股数由后端按计划资金、整手规则、买价和订单成本计算，未在浏览器取整。")
    else:
        _put(fields, ORDER_SHARES, "BLOCKED", buy_code or "ORDER_SIZE_NOT_AVAILABLE", **upstream)

    horizon_int = horizon
    try:
        horizon_int = int(str(horizon).replace("T+", "")) if horizon is not None else None
    except ValueError:
        horizon_int = None
    horizon_blocked = horizon_int == 1 or date_contract.get("tradable") is False
    mismatch = bool(date_contract.get("date_match") is False)
    exit_code = ("BLOCKED_HORIZON_T1" if horizon_int == 1
                 else "EXIT_DISTRIBUTION_MISMATCH" if mismatch else None)

    for path, value, unavailable_code in (
        (TAKE_PROFIT_1, sell.get("take_profit_1"), "EXIT_PRICE_NOT_AVAILABLE"),
        (TAKE_PROFIT_2, sell.get("take_profit_2"), "EXIT_PRICE_NOT_AVAILABLE"),
        (STOP_LOSS, sell.get("stop_loss_price", buy.get("stop_ref")), "EXIT_PRICE_NOT_AVAILABLE"),
        (EXIT_DATE, sell.get("time_exit_date"), "EXIT_PRICE_NOT_AVAILABLE"),
    ):
        if horizon_blocked:
            _put(fields, path, "BLOCKED", exit_code,
                 value_visible_simple=False, **upstream)
        elif effective_entry_block or not sell:
            _put(fields, path, "BLOCKED", "BLOCKED_BY_ENTRY",
                 upstream_reason_code=effective_entry_block or "ENTRY_PRICE_NOT_AVAILABLE")
        elif value is None or value == "":
            _put(fields, path, "INSUFFICIENT_EVIDENCE", unavailable_code)
        elif path == TAKE_PROFIT_2 and sell.get("take_profit_2_verified") is not True:
            _put(fields, path, "BLOCKED", "TP2_TOUCH_EVIDENCE_INSUFFICIENT",
                 value_visible_simple=False)
        elif path == TAKE_PROFIT_1:
            _put(fields, path, "ESTIMATED", "TP1_SCENARIO_UNVERIFIED")
        elif path == EXIT_DATE:
            _put(fields, path, "ESTIMATED", "EXIT_DATE_FROM_MATCHING_DISTRIBUTION",
                 message_zh="计划退出日与预测目标日对齐；实际成交仍受停牌、涨跌停和流动性影响。",
                 prediction_target_date=date_contract.get("prediction_target_date"),
                 earliest_exit_date=date_contract.get("earliest_exit_date"),
                 entry_date=date_contract.get("entry_date"),
                 holding_horizon=date_contract.get("holding_horizon"))
        else:
            _put(fields, path, "ESTIMATED", "STOP_LOSS_RISK_ESTIMATE",
                 message_zh="止损价由后端风险模型计算；跳空、跌停或流动性不足时可能无法按该价成交。")

    tranches = sell.get("exit_tranches") or {}
    ratio_verified = (tranches.get("status") == "VERIFIED"
                      and tranches.get("recommended_ratio") is not None)
    if ratio_verified:
        _put(fields, EXIT_RATIO, "VERIFIED", "EXIT_RATIO_HOLDOUT_VALIDATED")
    else:
        _put(fields, EXIT_RATIO, "BLOCKED", "EXIT_RATIO_NOT_VALIDATED",
             validation_status=tranches.get("status"),
             sample_count=tranches.get("oos_sample_count"))

    for path, value, label in (
        (SCENARIO_PNL, sell.get("scenario_pnl"), "情景净盈亏"),
        (NET_BREAKDOWN, sell.get("net_profit_breakdown"), "费用明细"),
    ):
        if horizon_blocked:
            _put(fields, path, "BLOCKED", exit_code, value_visible_simple=False)
        elif effective_entry_block or not sell:
            _put(fields, path, "BLOCKED", "BLOCKED_BY_ENTRY",
                 upstream_reason_code=effective_entry_block or "ENTRY_PRICE_NOT_AVAILABLE")
        elif not value:
            _put(fields, path, "INSUFFICIENT_EVIDENCE", "SCENARIO_PNL_NOT_AVAILABLE")
        else:
            _put(fields, path, "ESTIMATED", "SCENARIO_PNL_WITH_MODEL_COSTS",
                 message_zh=("%s由后端按预测终点价、股数、佣金、印花税、过户费和滑点计算；"
                             "不是概率加权收益，也不保证成交。" % label))

    if expected_distribution and buy.get("expected_net_return") is not None:
        _put(fields, EXPECTED_RETURN, "ESTIMATED", "EXPECTED_RETURN_FULL_DISTRIBUTION")
    else:
        _put(fields, EXPECTED_RETURN, "BLOCKED", "EXPECTED_RETURN_DISTRIBUTION_INSUFFICIENT")

    oos_count = oos.get("sample_count")
    try:
        oos_count_int = int(oos_count or 0)
    except (TypeError, ValueError):
        oos_count_int = 0
    if oos.get("status") == "OK" and oos_count_int > 0:
        _put(fields, OOS_COUNT, "VERIFIED", "OOS_EVIDENCE_AVAILABLE",
             sample_count=oos_count_int)
    else:
        _put(fields, OOS_COUNT, "INSUFFICIENT_EVIDENCE", "OOS_SAMPLE_INSUFFICIENT",
             sample_count=oos_count,
             historical_replay_sample_count=oos.get("historical_replay_sample_count"))

    cal_status = str(calibration.get("status") or "nominal_uncalibrated")
    if "validated" in cal_status and "un" not in cal_status:
        _put(fields, CALIBRATION, "VERIFIED", "CALIBRATION_VALIDATED")
    else:
        _put(fields, CALIBRATION, "INSUFFICIENT_EVIDENCE", "CALIBRATION_NOT_VALIDATED",
             calibration_status=cal_status)

    blocked = {path: item for path, item in fields.items()
               if item.get("status") in ("BLOCKED", "INSUFFICIENT_EVIDENCE", "NOT_AVAILABLE")}
    return {"field_status": fields, "blocked_fields": blocked}
