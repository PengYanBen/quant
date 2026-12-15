"""第四轮定向整改回归测试（P0-01/P0-02/P0-03/P1-01/P1-02）。"""
import os
import sys
import json
import hashlib

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import phase1_training as pt
from app.prediction import phase1_store
from app.prediction import pit_validation as pv
from app.prediction import data_versioning as dv
from app.prediction.decision import formulas as F

CAL_INFO = {"source": "test", "authoritative": True}


def _cal_rec(cid="cal-x", fetched_at="2020-01-01T00:00:00", coverage=("2010-01-01", "2030-12-31")):
    return {"calendar_version_id": cid, "coverage_start": coverage[0], "coverage_end": coverage[1],
            "authoritative": 1, "fetched_at": fetched_at}


def _consistent(symbol="600519", fetched_at="2020-06-01T00:00:00", adjust_factor_version="af_v1",
                content_mutator=None, cid="cal-x"):
    """构造一致的 (label, feature_snapshot, data_snapshot)，content_hash 可由 content_json 重算。"""
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=pd.Timestamp("2020-12-31"), periods=120)]
    close = np.linspace(10, 20, len(days))
    df = pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1e6, "amount": close * 1e6, "pct_chg": 0.0})
    df.attrs = {"source": "test", "adjust": "qfq", "data_asof": days[-1],
                "adjust_factor_version": adjust_factor_version, "fetched_at": fetched_at}
    fields = dv.data_snapshot_fields(df)
    pdv = dv.price_data_version(df)
    anchor = days[-1]
    cj = fields["content_json"]
    if content_mutator:
        cj = content_mutator(cj)
    ds = {"snapshot_id": "D1", "symbol": symbol, "content_hash": fields["content_hash"],
          "source": "test", "adjust": "qfq", "adjust_factor_version": fields["adjust_factor_version"],
          "schema_version": fields["schema_version"], "data_asof": fields["data_asof"],
          "fetched_at": fields["fetched_at"], "content_json": cj}
    label = {"symbol": symbol, "anchor_date": anchor, "horizon": "T+1", "label_status": "mature",
             "target_date": anchor, "label_available_at": anchor + "T15:00:00+08:00",
             "price_data_version": pdv, "trading_calendar_version": "cv", "calendar_version_id": cid,
             "calculation_version": "label_v1", "label_id": "L1"}
    snap = {"snapshot_id": "S1", "symbol": symbol, "anchor_date": anchor, "feature_version": "v2",
            "source_data_version": pdv, "available_at": anchor + "T15:00:00+08:00",
            "feature_values": {"close": 10.0},
            "feature_quality": {"per_feature_available_at": {"close": anchor + "T15:00:00+08:00"}}}
    return label, snap, ds


def _run(label, snap, ds, cutoff="2028-12-31"):
    return pt.build_training_samples_matched(
        [label], [snap], [ds], prediction_cutoff=cutoff, calendar_info=CAL_INFO,
        calendar_versions_by_id={"cal-x": _cal_rec()}, source_data_check=True)


# ================= P0-01：原始行情快照 Strict PIT =================
def test_P0_01_fetched_before_cutoff_ok():
    label, snap, ds = _consistent(fetched_at="2020-06-01T00:00:00")
    r = _run(label, snap, ds)
    assert r["summary"]["eligible"] == 1, r["excluded_samples"]
    s = r["samples"][0]
    assert s["source_data_pit_status"] == "passed"
    for k in ["source_data_snapshot_id", "source_data_fetched_at", "source_data_asof",
              "source_data_available_at", "source_data_pit_status", "source_data_pit_evidence"]:
        assert k in s


def test_P0_01_fetched_after_cutoff_rejected():
    label, snap, ds = _consistent(fetched_at="2029-01-01T00:00:00")
    r = _run(label, snap, ds, cutoff="2028-12-31")
    assert r["summary"]["eligible"] == 0
    assert any("source_data_fetched_after_cutoff" in e for e in r["excluded_samples"][0]["validation_errors"])


def test_P0_01_fetched_missing_rejected():
    label, snap, ds = _consistent(fetched_at=None)
    r = _run(label, snap, ds)
    assert r["summary"]["eligible"] == 0
    assert any("source_data_fetched_at_missing" in e for e in r["excluded_samples"][0]["validation_errors"])


def test_P0_01_data_asof_historical_but_fetched_late_rejected():
    # data_asof 是历史日（2020），但真实 fetched_at=2029 > cutoff → 拒绝（不得以 asof 认定可获得）
    label, snap, ds = _consistent(fetched_at="2029-03-01T00:00:00")
    assert ds["data_asof"] <= "2020-12-31"
    r = _run(label, snap, ds, cutoff="2020-12-31")
    assert r["summary"]["eligible"] == 0
    assert any("source_data_fetched_after_cutoff" in e for e in r["excluded_samples"][0]["validation_errors"])


def test_P0_01_content_hash_mismatch_rejected():
    def mutate(cj):
        o = json.loads(cj); o["rows"][0]["close"] = 999.0
        return json.dumps(o)
    label, snap, ds = _consistent(content_mutator=mutate)
    r = _run(label, snap, ds)
    assert r["summary"]["eligible"] == 0
    assert any("source_data_content_hash_mismatch" in e for e in r["excluded_samples"][0]["validation_errors"])


def test_P0_01_adjust_factor_version_missing_rejected():
    label, snap, ds = _consistent()
    ds["adjust_factor_version"] = None
    r = _run(label, snap, ds)
    assert r["summary"]["eligible"] == 0
    assert any("source_data_adjust_factor_version_missing" in e for e in r["excluded_samples"][0]["validation_errors"])


def test_P0_01_snapshot_not_found_rejected():
    label, snap, ds = _consistent()
    # 标签显式绑定不存在的 source_data_snapshot_id
    label["source_data_snapshot_id"] = "NO_SUCH"
    r = _run(label, snap, ds)
    assert r["summary"]["eligible"] == 0
    assert any("source_data_snapshot_not_found" in e for e in r["excluded_samples"][0]["validation_errors"])


def test_P0_01_vendor_vintage_allows_when_no_fetched_at():
    # P0-02（增量2）：vendor vintage 不再凭字符串放行，必须提供真实可核验证据（此处注入合规证据）。
    label, snap, ds = _consistent(fetched_at=None)
    ds["data_vintage_id"] = "vendor_v1"; ds["vendor_published_at"] = "2019-01-01T00:00:00"
    ds["provider"] = "test"; ds["dataset"] = "ohlcv"
    ev = {"verification_status": "verified", "content_hash": ds["content_hash"],
          "source": ds.get("source"), "adjust_method": ds.get("adjust"),
          "adjust_factor_version": ds.get("adjust_factor_version"),
          "schema_version": ds.get("schema_version"),
          "provider": "test", "dataset": "ohlcv", "symbol": ds["symbol"],
          "vendor_published_at": "2019-01-01T00:00:00"}
    r = pt.build_training_samples_matched(
        [label], [snap], [ds], prediction_cutoff="2028-12-31", calendar_info=CAL_INFO,
        calendar_versions_by_id={"cal-x": _cal_rec()}, source_data_check=True,
        vendor_evidence_lookup=lambda _ds: ev)
    assert r["summary"]["eligible"] == 1, r["excluded_samples"]
    assert r["samples"][0]["source_data_pit_status"] == "passed"


# ================= P0-02：全量标签读取（不静默截断） =================
def _mk_labels(n):
    return [{"label_id": "LB%06d" % i, "symbol": "600519",
             "anchor_date": "2020-01-%02d" % (i % 28 + 1), "horizon": "T+1", "label_status": "mature"}
            for i in range(n)]


def _page_fn(labels, page_size, fail_page=None, dup=False):
    def pf(page, size):
        if fail_page and page == fail_page:
            raise RuntimeError("simulated page failure")
        start = (page - 1) * size
        chunk = labels[start:start + size]
        if dup and page == 1 and len(chunk) >= 1:
            chunk = [chunk[0]] + chunk  # 人为制造重复
        return chunk
    return pf


@pytest.mark.parametrize("n", [1999, 2000, 2001, 5000, 10000])
def test_P0_02_full_load_various_sizes(n):
    labels = _mk_labels(n)
    res = phase1_store.load_all_labels(page_size=500, _count_fn=lambda: n, _page_fn=_page_fn(labels, 500))
    assert res["dataset_complete"] is True
    assert res["loaded_label_count"] == n
    assert res["database_label_count"] == n
    assert res["truncation_detected"] is False
    assert len({l["label_id"] for l in res["labels"]}) == n


def test_P0_02_count_mismatch_incomplete():
    labels = _mk_labels(2000)
    res = phase1_store.load_all_labels(page_size=500, _count_fn=lambda: 2100, _page_fn=_page_fn(labels, 500))
    assert res["dataset_complete"] is False and res["dataset_status"] == "incomplete"


def test_P0_02_duplicate_detected_incomplete():
    labels = _mk_labels(1000)
    res = phase1_store.load_all_labels(page_size=500, _count_fn=lambda: 1000,
                                       _page_fn=_page_fn(labels, 500, dup=True))
    assert res["dataset_complete"] is False and res["duplicate_detected"] is True


def test_P0_02_page_read_failure():
    labels = _mk_labels(2000)
    res = phase1_store.load_all_labels(page_size=500, _count_fn=lambda: 2000,
                                       _page_fn=_page_fn(labels, 500, fail_page=2))
    assert res["dataset_complete"] is False and res["dataset_status"] == "page_read_failed"


def test_P0_02_count_failure():
    res = phase1_store.load_all_labels(page_size=500, _count_fn=lambda: (_ for _ in ()).throw(RuntimeError("x")),
                                       _page_fn=lambda p, s: [])
    assert res["dataset_complete"] is False and res["dataset_status"] == "count_failed"


def test_P0_02_build_dataset_from_store_reports_complete(tmp_path, monkeypatch):
    from app.prediction import config as pcfg
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p02.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    labels = _mk_labels(2050)
    phase1_store.save_labels(labels)
    res = pt.build_training_dataset_from_store("600519", prediction_cutoff="2028-12-31")
    assert res["database_label_count"] == 2050
    assert res["loaded_label_count"] == 2050
    assert res["dataset_complete"] is True
    assert res["dataset_status"] == "complete"
    assert res["truncation_detected"] is False
    phase1_store._inited[0] = False


# ================= P0-03：订单规模与成本真实性 =================
FEAS = dict(p0=100, p50=110, p10=90, p25=95, p75=120, p90=130, r_min=0.03,
            dd_max_ratio=0.08, vol_h=0.03, alpha=1.5, rr_min=1.2, min_stop_dist=0.03)


def test_P0_03_estimate_not_executable():
    r = F.solve_buy_range(**FEAS)
    assert r["order_size_status"] == "estimated_size"
    assert r["cost_status"] == "estimated_default"
    assert r["executable"] is False


def test_P0_03_capital_default_cost_not_executable():
    r = F.solve_buy_range(capital=100000, **FEAS)
    assert r["order_size_status"] == "provided_capital"
    assert r["executable"] is False           # 默认成本未验证 → 不可执行


def test_P0_03_verified_cost_executable():
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    _mre = F.MarketRuleEvidence(exchange="SSE", board="main", security_type="stock",
                                price_limit_rule_version="v1", effective_date="2026-01-01", data_source="manual")
    _ce = F.TradingCostEvidence(broker_or_account_source="test", commission_rate=0.00025, commission_min=5.0,
                                stamp_tax_rate=0.0005, transfer_fee_rate=0.00001, config_version="v1",
                                effective_date="2026-01-01", confirmed_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, board="main", cfg=cfg,
                          market_rule_evidence=_mre, cost_evidence=_ce,
                          entry_rule={"entry_lower_bound": 85}, **FEAS)
    assert r["executable"] is True and r["cost_status"] == "broker_verified"


def test_P0_03_fractional_and_invalid_shares():
    for sh in [100.5, -100, 0, float("nan"), float("inf")]:
        r = F.solve_buy_range(shares=sh, **FEAS)
        assert r["feasible"] is False and r["order_size_status"] == "invalid_size"


def test_P0_03_cost_breakdown_fields():
    cfg = F.TradingCostConfig(cost_status="broker_verified")
    r = F.solve_buy_range(capital=100000, prev_close=100.0, cfg=cfg, **FEAS)
    assert r["cost_config_version"] == cfg.version
    cb = r["cost_breakdown"]
    for k in ["commission_buy", "commission_sell", "stamp_tax", "transfer_fee_buy",
              "transfer_fee_sell", "buy_slippage", "sell_slippage", "fixed_fee"]:
        assert k in cb


# ================= P1-01：日历 calendar_version_id 绑定 =================
def _lab(cid=None, ver="cv", target="2020-06-01"):
    d = {"symbol": "600519", "anchor_date": "2020-06-01", "horizon": "T+1",
         "label_status": "mature", "target_date": target, "trading_calendar_version": ver,
         "price_data_version": "2020-12-31|test|qfq|content=abc"}
    if cid is not None:
        d["calendar_version_id"] = cid
    return d


def test_P1_01_binding_by_id_ok():
    r = pv.validate_calendar_authority([_lab(cid="cal-x")],
                                       calendar_versions_by_id={"cal-x": _cal_rec()},
                                       prediction_cutoff="2028-12-31")
    assert r["ok"] is True, r["reasons"]


def test_P1_01_legacy_label_without_id_rejected_when_required():
    r = pv.validate_calendar_authority([_lab(cid=None)],
                                       calendar_versions={"cv": _cal_rec()},
                                       calendar_versions_by_id={"cal-x": _cal_rec()},
                                       require_calendar_version_id=True, prediction_cutoff="2028-12-31")
    assert r["ok"] is False and any("calendar_version_id_missing" in x for x in r["reasons"])


def test_P1_01_id_not_found_rejected():
    r = pv.validate_calendar_authority([_lab(cid="cal-missing")],
                                       calendar_versions_by_id={"cal-x": _cal_rec()},
                                       prediction_cutoff="2028-12-31")
    assert r["ok"] is False and any("calendar_version_id_missing" in x for x in r["reasons"])


def test_P1_01_calendar_versions_by_id_store(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, trading_calendar as tcal
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "cal.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-01-01", "2027-12-31")]
    tcal.set_calendar_for_test(days, fetched_at="2020-01-01T00:00:00")
    info = tcal.calendar_info(); cid = phase1_store.save_calendar_version(info)
    by_id = phase1_store.calendar_versions_by_id()
    assert cid in by_id and by_id[cid]["fetched_at"] == "2020-01-01T00:00:00"
    tcal._reset_for_test(); phase1_store._inited[0] = False


# ================= P1-02：求解器 fail-closed =================
def test_P1_02_resolution_limit_exceeded():
    # 极宽价格带 * 细 tick → tick 数超上限，拒绝宣称最优（不静默降采样）
    r = F.solve_buy_range(p0=10000, p50=11000, p10=9000, r_min=0.01, dd_max_ratio=0.1,
                          vol_h=0.03, alpha=1.5, rr_min=1.0, min_stop_dist=0.02)
    assert r["feasible"] is False and r["solver_status"] == "resolution_limit_exceeded"


def test_P1_02_verified_true_when_feasible():
    r = F.solve_buy_range(**FEAS)
    assert r["feasible"] is True and r["solve_trace"]["verified"] is True
