"""Increment 15.2 回归测试：统计预测统一入口一致性 + 统计基线可信身份校验（严格化）。

覆盖：
- §四 生产 statistical_mc 与决策中心 statistical baseline 逐周期一致（终端 OHLC / path_max_high /
  path_min_low / algorithm_version / method / seed / mc_sims 均相同；T+1 独立算法 mc_single_v1/method=single_day_mc）。
- §三 身份校验：缺 code_hash / 缺 algorithm_version / 缺数据快照 / 缺 seed 或 mc_sims / horizon 不一致 /
  horizon_days 不匹配 / model_version 与核心版本不一致 → BLOCKED；完整身份仅通过身份闸门、不代表自动 ELIGIBLE
  （非 Strict PIT 仍 BLOCKED，HISTORICAL_REPLAY 不升级 ELIGIBLE）。
fixture 走隔离临时库，不入生产统计。
"""
import json

import numpy as np
import pandas as pd
import pytest

from app.prediction import config as pconfig
from app.prediction import timeutil
from app.prediction import trading_calendar as tcal

TODAY = timeutil.today_str()
ANCHOR = (pd.Timestamp(TODAY) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")


def _reset():
    import app.prediction.phase1_store as ps
    ps._inited[0] = False
    import app.prediction.collector.collection_repository as cr
    cr._inited[0] = False
    import app.prediction.repository as rp
    rp._inited[0] = False
    import app.prediction.prediction_events as pe
    pe._inited.clear()
    import app.prediction.production.store as st
    st.reset_for_tests()
    import app.prediction.oos_evaluation.repository as oosr
    oosr.reset_for_tests()
    import app.prediction.models.artifact_registry as ar
    ar.reset_for_tests()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "m"))
    monkeypatch.setattr(pconfig, "PREDICTION_MC_SIMS", 1200)
    tcal.set_calendar_for_test([d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", "2027-12-31")],
                               source="test")
    _reset()
    yield {"db": str(tmp_path / "p.db")}
    tcal._reset_for_test()
    _reset()


def _mkdf():
    rng = np.random.default_rng(7); n = 160
    dates = pd.date_range(end=ANCHOR, periods=n)
    close = 10 * np.cumprod(1 + rng.normal(0.0005, 0.012, n)); op = close * (1 + rng.normal(0, 0.004, n))
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in dates], "open": op, "high": hi, "low": lo,
                         "close": close, "volume": rng.integers(1e5, 1e6, n).astype(float), "amount": 1e6})


def _norm(d):
    return json.loads(json.dumps(d, sort_keys=True))


# ================================================= §四 生产 vs 决策中心 一致性
def test_production_decision_consistency(env):
    import app.prediction.prediction_events as pe
    from app.prediction.production.producer import produce_events
    from app.prediction.decision import estimate_service as es
    df = _mkdf()
    res = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1", "T+3", "T+5"],
                         models=["statistical_mc"], data_provider=lambda s: (df, {"ok": True}))
    assert res["produced_count"] == 3, res.get("items")
    evs = {e["horizon"]: e for e in pe.list_prediction_events(symbol="600000", limit=10)}
    cur = float(df["close"].iloc[-1]); prev = float(df["close"].iloc[-2])
    block = es._statistical_block(df, "600000", cur, prev, "main", False, es._cost_cfg(), {},
                                  30000, ANCHOR, None, None, False)
    for h in ("T+1", "T+3", "T+5"):
        e = evs[h]; hd = block["horizons"][h]
        et = _norm(json.loads(e["pred_distribution_json"])); dt = _norm(hd["quantiles"])
        ep = _norm(pe.get_event_path(e) or {}); dp = _norm(hd.get("path") or {})
        em = pe.get_event_algo_meta(e) or {}
        assert et == dt, "%s 终端分布不一致" % h
        assert ep == dp, "%s 路径极值分布不一致" % h
        assert em.get("algorithm_version") == hd.get("algorithm_version"), h
        assert em.get("method") == hd.get("method"), h
        assert em.get("seed") == hd.get("seed"), h
        assert em.get("mc_sims") == hd.get("mc_sims"), h
    # T+1 独立方法/算法版本；T+3/T+5 多步
    assert evs["T+1"]["model_version"] == "mc_single_v1_h1"
    assert evs["T+3"]["model_version"] == "mc_path_v2_h3"
    assert evs["T+5"]["model_version"] == "mc_path_v2_h5"


# ================================================= §三 身份校验（严格化，unit on helper）
def _ev(algo="mc_path_v2", code="0123456789abcdef", snap="ds-1", fv="fv1", horizon="T+1",
        mh="T+1", mdays=1, seed=20261214, mc=10000, mv="mc_path_v2_h1"):
    m = {"horizon": mh, "horizon_days": mdays}
    if algo is not None:
        m["algorithm_version"] = algo
    if code is not None:
        m["code_hash"] = code
    if seed is not None:
        m["seed"] = seed
    if mc is not None:
        m["mc_sims"] = mc
    e = {"model_identity_type": "STATISTICAL_ALGORITHM", "horizon": horizon,
         "algo_metadata_json": json.dumps(m)}
    if mv is not None:
        e["model_version"] = mv
    if snap is not None:
        e["input_data_snapshot_id"] = snap
    if fv is not None:
        e["feature_version"] = fv
    return e


def test_identity_complete_passes_gate(env):
    from app.prediction.oos_evaluation import validator as vd
    assert vd._statistical_identity_reasons(_ev(), {}) == []


def test_identity_code_hash_missing_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    assert "baseline_code_identity_missing" in vd._statistical_identity_reasons(_ev(code=None), {})


def test_identity_code_hash_format_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    assert "baseline_code_identity_invalid_format" in vd._statistical_identity_reasons(_ev(code="xyz"), {})


def test_identity_algorithm_version_missing_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(algo=None), {})
    assert "baseline_algorithm_version_missing" in r


def test_identity_snapshot_missing_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    assert "baseline_input_data_snapshot_missing" in vd._statistical_identity_reasons(_ev(snap=None), {})


def test_identity_seed_missing_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(seed=None), {})
    assert any(x.startswith("baseline_seed_missing_or_invalid") for x in r), r


def test_identity_mc_sims_missing_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    assert "baseline_mc_sims_missing" in vd._statistical_identity_reasons(_ev(mc=None), {})


def test_identity_horizon_mismatch_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(horizon="T+1", mh="T+3"), {})
    assert any(x.startswith("baseline_horizon_mismatch") for x in r), r


def test_identity_horizon_days_mismatch_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    # 事件 T+1（期望 1 天）但 algo_metadata.horizon_days=3
    r = vd._statistical_identity_reasons(_ev(horizon="T+1", mh="T+1", mdays=3), {})
    assert any(x.startswith("baseline_horizon_days_mismatch") for x in r), r


def test_identity_model_version_inconsistent_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    # model_version 与核心算法版本约定不一致
    r = vd._statistical_identity_reasons(_ev(algo="mc_path_v2", mv="mc_single_v1_h1"), {})
    assert any(x.startswith("baseline_model_version_inconsistent") for x in r), r


# ================================================= 完整身份 ≠ 自动 ELIGIBLE（非 Strict PIT 仍 BLOCKED）
def test_identity_ok_but_non_strict_pit_not_eligible(env):
    import app.prediction.prediction_events as pe
    import app.prediction.phase1_store as ps
    from app.prediction.production.producer import produce_events
    from app.prediction.oos_evaluation import validator as vd
    df = _mkdf()
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["statistical_mc"],
                   data_provider=lambda s: (df, {"ok": True}))
    ev = pe.list_prediction_events(symbol="600000", horizon="T+1", limit=1)[0]
    anchor = str(ev["data_as_of"])[:10]
    label = {"label_id": "lbl-152-1", "symbol": "600000", "anchor_date": anchor, "horizon": "T+1",
             "target_date": "2026-12-18", "label_status": "mature",
             "calculation_version": "multitarget_label_v1", "price_data_version": "pdv-test",
             "label_schema_version": "multitarget_label_v2", "data_vintage_id": "dv-test",
             "label_available_at": "2099-01-01T15:00:00+08:00", "label_availability_source": "local_capture_observed",
             "anchor_price": 10.0, "target_close": 10.1, "target_open": 10.0, "target_high": 10.2, "target_low": 9.9}
    counts = ps.save_multitarget_labels([label])
    assert counts.get("inserted_count", 0) >= 1, counts
    v = vd.validate(ev["prediction_event_id"], "lbl-152-1")
    # 身份闸门通过（算法身份完整），但数据为 historical_non_pit（非 Strict PIT）→ 仍 BLOCKED，不自动 ELIGIBLE
    assert v["eligibility_status"] == "BLOCKED", v.get("eligibility_reasons")
    assert v["identity"]["identity_ok"] is True
    rr = v["eligibility_reasons"]
    assert any("pit" in str(x) for x in rr), rr
    assert not any(str(x).startswith("baseline_") for x in rr), rr


# ============ P1-04 (增量15.2.1) 统计身份校验边界收尾 ============
def test_identity_algo_horizon_missing_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    assert "baseline_algorithm_horizon_missing" in vd._statistical_identity_reasons(_ev(mh=None), {})


def test_identity_horizon_unregistered_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(horizon="T+99", mh="T+99"), {})
    assert any("unregistered" in x for x in r), r


def test_identity_horizon_days_missing_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    assert "baseline_horizon_days_missing" in vd._statistical_identity_reasons(_ev(mdays=None), {})


def test_identity_horizon_days_float_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(mdays=1.5), {})
    assert any(x.startswith("baseline_horizon_days_invalid") for x in r), r


def test_identity_horizon_days_bool_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(mdays=True), {})
    assert any(x.startswith("baseline_horizon_days_invalid") for x in r), r


def test_identity_mc_sims_bool_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(mc=True), {})
    assert any(x.startswith("baseline_mc_sims_invalid") for x in r), r


def test_identity_mc_sims_float_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(mc=1.5), {})
    assert any(x.startswith("baseline_mc_sims_invalid") for x in r), r


def test_identity_mc_sims_zero_blocks(env):
    from app.prediction.oos_evaluation import validator as vd
    r = vd._statistical_identity_reasons(_ev(mc=0), {})
    assert any(x.startswith("baseline_mc_sims_invalid") for x in r), r
