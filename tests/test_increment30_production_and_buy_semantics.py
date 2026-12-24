"""本轮（P0-01 自动预测生产闭环 + P0-02 买入资格语义）回归测试。

诚实声明：
- 仅验证代码/数学层在合成输入下的正确性（合成/单元级），不冒充真实 OOS/前向/可执行。
- P0-02：涨跌停合法下沿(lower band)绝不充当合理入场(entry)；无"经验证入场模型(validated_entry_low)"时
  buy_low=None → executable=False（不得 LIVE_READY）；reasonable_buy_low/preferred_entry_price 必须为空；
  但成本/规则/规模/复算等正式证据齐备时仍可作 MAX_ACCEPTABLE_ONLY 的正式推荐(decision_ready)。
- P0-01：collector.scheduler.run_cycle 必须把正式生产(produce_events→成熟→OOS)接入自动调度流程。
"""
import os

os.environ.setdefault("PREDICTION_ENABLED", "1")

from app.prediction.decision.formulas import (
    solve_buy_range, build_exit_plan,
    TradingCostConfig, TradingCostEvidence, MarketRuleEvidence,
)
from app.prediction.decision import decision_builder as db_, schemas


def _feas(**over):
    d = dict(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
             dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)
    d.update(over)
    return d


def _cfg():
    return TradingCostConfig(cost_status="broker_verified")


def _ce(cfg):
    return TradingCostEvidence(
        broker_or_account_source="test-broker",
        commission_rate=cfg.commission_rate, commission_min=cfg.commission_min,
        stamp_tax_rate=cfg.stamp_tax_rate, transfer_fee_rate=cfg.transfer_fee_rate,
        buy_slippage_rate=cfg.buy_slippage_rate, sell_slippage_rate=cfg.sell_slippage_rate,
        config_version=cfg.version, effective_date=cfg.effective_date, confirmed_status="broker_verified")


def _mr():
    return MarketRuleEvidence(exchange="SSE", board="main", security_type="stock", st_status="",
                              price_limit_rule_version="v1", effective_date="2026-01-01", data_source="test")


# ---------------- P0-02 ----------------
def test_p0_02_legal_band_present_but_not_executable_without_entry():
    """涨跌停合法下沿存在，但没有经验证入场模型 → buy_low=None、executable=False（不 LIVE_READY）。"""
    cfg = _cfg()
    r = solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                        market_rule_evidence=_mr(), cost_evidence=_ce(cfg), **_feas())
    assert r.get("feasible") is True
    # 合法涨跌停下沿存在（legal bound），但它不是买入价值判断
    assert (r.get("price_limit_info") or {}).get("lower") is not None
    # 无 validated entry → 不得设 buy_low、不得 executable
    assert r.get("buy_low") is None
    assert r.get("entry_range_status") == "insufficient_evidence"
    assert r.get("executable") is False
    assert r.get("execution_ready") is False


def test_p0_02_validated_entry_enables_execution_correct_path():
    """真正的入场证据(validated entry)完整时，原有正确可执行路径不能回归失败。"""
    cfg = _cfg()
    r = solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                        market_rule_evidence=_mr(), cost_evidence=_ce(cfg),
                        entry_rule={"entry_lower_bound": 95, "evidence": "validated_entry_model"},
                        **_feas())
    assert r.get("buy_low") == 95.0
    assert r.get("executable") is True
    assert r.get("decision_status") == "READY"


def test_p0_02_build_buy_no_entry_reasonable_is_null_max_acceptable_only():
    """build_buy 缺 validated_entry_low → reasonable_buy_low/preferred 为 null，状态 max_acceptable_only，executable=False。"""
    hpred = dict(p10=90, p25=95, p50=110, p75=120, p90=130, horizon="T+1", horizon_days=1,
                 target_date="2026-12-17", model_name="statistical_mc", model_version="v1",
                 calibration_status="nominal_uncalibrated", pit_status="historical_non_pit",
                 base_time="2026-12-16T15:06:00+08:00")
    risk = {"status": schemas.DECISION_OK, "mae": 0.03, "mfe": 0.06, "volatility": 0.03, "reasons": []}
    rp = dict(r_min=0.02, dd_max_ratio=0.08, rr_min=1.5, max_acceptable_loss_ratio=0.10, min_stop_dist=0.02)
    cfg = _cfg()
    r = db_.build_buy(10.0, hpred, risk, rp, cfg, _ce(cfg), _mr(), capital=100000, board="main",
                      is_st=False, prev_close=10.0, base_time="2026-12-16T15:06:00+08:00")
    plan = r.get("buy_price_plan") or {}
    assert plan.get("reasonable_buy_low") is None
    assert plan.get("preferred_entry_price") is None
    assert plan.get("max_acceptable_buy_price") is not None
    assert plan.get("status") == "max_acceptable_only"
    assert plan.get("legal_price_limit_low") is not None
    # 合法边界与合理买入区间完全分离；不可执行
    assert r.get("executable") is False


# ---------------- P0-01 ----------------
def test_p0_01_run_cycle_wires_full_production(monkeypatch):
    """run_cycle 必须依次执行 采集→成熟→正式生产(produce→oos)，并把 production 结果纳入返回。"""
    from app.prediction.collector import scheduler as cs
    import app.prediction.collector.collector_service as csmod
    import app.prediction.collector.maturity_service as msmod
    from app.prediction.production import scheduler as prodsched

    calls = {}

    def _collect(*a, **k):
        calls["collect"] = True
        return {"status": "complete"}

    def _mature(*a, **k):
        calls["maturity"] = True
        return {"matured": 0, "pending": 1}

    def _run_daily(*a, **k):
        calls["prod"] = True
        calls["prod_kwargs"] = k
        return {"status": "complete",
                "phases": {"production": "complete", "maturity": "skipped", "oos": "ok"}}

    monkeypatch.setattr(csmod, "run_daily_collection", _collect)
    monkeypatch.setattr(msmod, "process_maturity", _mature)
    monkeypatch.setattr(prodsched, "run_daily", _run_daily)

    res = cs.run_cycle(["600000"], trade_date="2026-12-22")
    assert calls.get("collect") and calls.get("maturity") and calls.get("prod")
    assert res.get("collection") and res.get("maturity") is not None
    assert (res.get("production") or {}).get("status") == "complete"
    # 复用既有 production.run_daily，且带上 oos 阶段、force（采集已在交易日门禁内）
    assert calls["prod_kwargs"].get("do_oos") is True
    assert calls["prod_kwargs"].get("force") is True
    assert calls["prod_kwargs"].get("models")  # 至少含统计基线
    assert calls["prod_kwargs"].get("horizons")


def test_p0_01_production_defaults_include_statistical_baseline(monkeypatch):
    """默认自动生产模型必须包含统计基线 statistical_mc（作为独立对照），周期含 T+1/T+3/T+5。"""
    from app.prediction.collector import scheduler as cs
    monkeypatch.delenv("PREDICTION_PRODUCTION_MODELS", raising=False)
    monkeypatch.delenv("PREDICTION_PRODUCTION_HORIZONS", raising=False)
    assert "statistical_mc" in cs._production_models()
    hz = cs._production_horizons()
    assert "T+1" in hz and "T+3" in hz and "T+5" in hz
