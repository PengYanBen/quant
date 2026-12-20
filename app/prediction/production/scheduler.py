"""Increment 14 · 预测生产调度入口（P0）。

- 交易日门禁：非交易日不生成正常交易预测（force 可跳过门禁，用于测试/补跑）。
- 幂等 / 断点续跑：produce_events 事件级去重；标签幂等；OOS 幂等（INSERT OR IGNORE）。
- 每次运行产出运行报告（store.prediction_runs）。
- 可独立命令行运行（scripts/production_run.py schedule/run），不依赖外部复杂调度基础设施。
"""
from __future__ import annotations

from .producer import produce_events
from .pipeline import mature_events, run_oos


def run_daily(symbols, trade_date=None, horizons=None, models=None, *, force=False,
              today=None, do_maturity=True, do_oos=True, maturities_kw=None, **produce_kw) -> dict:
    """一次完整日流程：生产事件 → 标签成熟 → OOS 评价。交易日门禁 + 幂等 + 运行报告。"""
    from .. import trading_calendar as tcal
    from ..collector import collector_service

    trade_date = str(trade_date) if trade_date else collector_service.resolve_trade_date()
    gate = {"trade_date": trade_date, "is_trading_day": None, "reason": None}
    if not force:
        try:
            is_td = bool(tcal.is_trading_day(trade_date))
            gate["is_trading_day"] = is_td
            if not is_td:
                gate["reason"] = "not_trading_day"
                return {"status": "skipped", "gate": gate, "trade_date": trade_date}
        except Exception as e:  # noqa  日历不可用不阻止（保守放行并标注）
            gate["is_trading_day"] = None
            gate["reason"] = "calendar_unavailable:%s" % type(e).__name__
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
    return {"status": "ok", "gate": gate, "trade_date": trade_date,
            "production": prod, "maturity": mat, "oos": oos}
