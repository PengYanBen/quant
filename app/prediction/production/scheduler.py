"""Increment 14·15 · 预测生产调度入口（P0/P1）。

增量15 §七 修复：
- run_daily 结果不再恒为 ok：区分 complete / partial / blocked / failed，并**分别记录**生产、成熟标签、OOS 三阶段状态。
- 交易日历不可用 → 默认 **BLOCKED**（禁止静默放行）。
- 幂等 / 断点续跑：produce 事件级去重（store 原子 claim）；标签幂等；OOS 幂等。
- 每次运行产出运行报告（store.prediction_runs）；生产阶段持久化失败通过 production.persist_errors 透传。
"""
from __future__ import annotations

from .producer import produce_events
from .pipeline import mature_events, run_oos


def _mat_status(mat):
    """§二（本轮）：与 collector 统一为 completed/pending/partial/failed。
    只要 failed>0 绝不 completed；failed>0 且有成功/等待 → partial（允许重试）；
    仅 pending → pending（正常前向等待，不阻断）；否则 completed。
    """
    if mat is None:
        return "skipped"
    if isinstance(mat, dict) and mat.get("error"):
        return "failed"
    try:
        matured = int(mat.get("matured") or 0)
        pending = int(mat.get("pending") or 0)
        failed = int(mat.get("failed") or 0)
    except Exception:
        return "failed"
    if failed > 0:
        if matured > 0 or pending > 0:
            return "partial"
        return "failed"
    if pending > 0:
        return "pending"
    return "completed"


def _oos_status(oos):
    if oos is None:
        return "skipped"
    if isinstance(oos, dict) and oos.get("error"):
        return "failed"
    return "ok"


def run_daily(symbols, trade_date=None, horizons=None, models=None, *, force=False,
              today=None, do_maturity=True, do_oos=True, maturities_kw=None, **produce_kw) -> dict:
    """一次完整日流程：生产事件 → 标签成熟 → OOS 评价。交易日门禁 + 幂等 + 分阶段状态。"""
    from .. import trading_calendar as tcal
    from ..collector import collector_service

    trade_date = str(trade_date) if trade_date else collector_service.resolve_trade_date()
    gate = {"trade_date": trade_date, "is_trading_day": None, "reason": None}
    if not force:
        try:
            is_td = bool(tcal.is_trading_day(trade_date))
        except Exception as e:  # noqa  §七：日历不可用 → BLOCKED，禁止静默放行
            gate["reason"] = "calendar_unavailable:%s" % type(e).__name__
            return {"status": "blocked", "gate": gate, "trade_date": trade_date,
                    "reason": "交易日历不可用，默认 BLOCKED（不静默放行）",
                    "phases": {"production": "blocked", "maturity": "skipped", "oos": "skipped"},
                    "production": None, "maturity": None, "oos": None}
        gate["is_trading_day"] = is_td
        if not is_td:
            gate["reason"] = "not_trading_day"
            return {"status": "skipped", "gate": gate, "trade_date": trade_date,
                    "phases": {"production": "skipped", "maturity": "skipped", "oos": "skipped"},
                    "production": None, "maturity": None, "oos": None}
    else:
        gate["reason"] = "forced"

    prod = produce_events(symbols, trade_date=trade_date, horizons=horizons,
                          models=models, **produce_kw)
    mat = None
    if do_maturity:
        try:
            mat = mature_events(symbols=symbols, today=today or trade_date,
                                **(maturities_kw or {}))
        except Exception as e:  # noqa
            mat = {"error": "%s: %s" % (type(e).__name__, e)}
    oos = None
    if do_oos:
        try:
            oos = run_oos()
        except Exception as e:  # noqa
            oos = {"error": "%s: %s" % (type(e).__name__, e)}

    prod_status = (prod or {}).get("status") or "failed"
    mat_status = _mat_status(mat)
    oos_status = _oos_status(oos)
    persist_errors = (prod or {}).get("persist_errors") or []
    # 汇总整体状态
    if prod_status == "failed":
        overall = "failed"
    elif prod_status == "blocked":
        overall = "blocked"
    elif (prod_status == "partial" or mat_status in ("failed", "partial")
          or oos_status == "failed" or persist_errors):
        overall = "partial"
    else:
        overall = "complete"
    return {"status": overall, "gate": gate, "trade_date": trade_date,
            "phases": {"production": prod_status, "maturity": mat_status, "oos": oos_status},
            "persist_errors": persist_errors,
            "production": prod, "maturity": mat, "oos": oos}
