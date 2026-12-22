"""Increment 26.2 — OOS 来源真实性(P0-01) + 采纳候选资格(P1-01) 回归测试（hermetic，无网络）。

证明 actual_performance 必须来自真实前向 OOS 聚合来源证明(oos_provenance)，而非仅 mae_source 字符串；
采纳模型必须具备真实前向 OOS 验证资格，无 OOS 不得进入采纳、不得宣传为已验证最优。
"""
from __future__ import annotations

from app.prediction.decision import decision_card as DC
from app.prediction.decision import estimate_service as ES

_PROV_OK = {"source": "oos_aggregation", "status": "OK", "sample_count": 25,
            "sample_period": "2024-01~2024-12", "eligibility": "ELIGIBLE", "include_fixtures": False,
            "agg_model_versions": ["v1"], "agg_feature_versions": ["fv"],
            "identity": {"symbol": "600000", "horizon": "T+1", "model_name": "lightgbm",
                         "model_version": "v1", "artifact_id": "art-1", "feature_version": "fv"}}


def _hd(prov=None, mae=0.02, mfe=0.05):
    d = {"risk": {"mae": mae, "mfe": mfe, "mae_source": "oos"}}
    if prov is not None:
        d["oos_provenance"] = prov
    return d


# ---------------- P0-01 来源真实性 ----------------
def test_bare_mae_source_without_provenance_none():
    # 仅 mae_source=='oos'，无 oos_provenance → 不得认定通过
    assert DC._horizon_perf(_hd(prov=None)) is None


def test_valid_provenance_populates_and_carries_source():
    r = DC._horizon_perf(_hd(prov=_PROV_OK))
    assert r is not None
    assert r["mae"] == 0.02 and r["sample_count"] == 25
    assert r["source"] == "oos_aggregation" and r["eligibility"] == "ELIGIBLE"
    assert r["identity"]["model_name"] == "lightgbm"


def test_insufficient_samples_none():
    p = dict(_PROV_OK); p["sample_count"] = 5
    assert DC._horizon_perf(_hd(prov=p)) is None


def test_status_not_ok_none():
    p = dict(_PROV_OK); p["status"] = "INSUFFICIENT"
    assert DC._horizon_perf(_hd(prov=p)) is None


def test_fixture_or_non_eligible_none():
    p = dict(_PROV_OK); p["include_fixtures"] = True
    assert DC._horizon_perf(_hd(prov=p)) is None
    p2 = dict(_PROV_OK); p2["eligibility"] = "BLOCKED"
    assert DC._horizon_perf(_hd(prov=p2)) is None


def test_missing_identity_none():
    p = dict(_PROV_OK); p["identity"] = {"symbol": "600000", "horizon": "T+1"}  # 缺 model_name/model_version
    assert DC._horizon_perf(_hd(prov=p)) is None


def test_missing_sample_period_none():
    p = dict(_PROV_OK); p["sample_period"] = None
    assert DC._horizon_perf(_hd(prov=p)) is None


def test_model_oos_carries_sample_period(monkeypatch):
    from app.prediction.oos_evaluation import aggregation_service as agg
    monkeypatch.setattr(agg, "aggregate", lambda **k: {
        "status": "OK", "sample_count": 30, "sample_period": "2023-01~2024-12",
        "metrics": {"path_mae": 0.01, "path_mfe": 0.03}})
    r = ES._model_oos("600000", "T+1", "lightgbm", "v1")
    assert r["status"] == "OK" and r["sample_count"] == 30 and r["sample_period"] == "2023-01~2024-12"


# ---------------- P1-01 采纳候选资格 ----------------
def _model(name, mae, prov_sample=25, status="OK", source="prediction_event"):
    hz = {}
    for l, _ in (("T+1", 1), ("T+3", 3), ("T+5", 5)):
        hz[l] = {"buy": {"net_return": 0.05, "net_rr": 1.5}, "risk": {"mae": mae},
                 "oos_provenance": {"source": "oos_aggregation", "status": "OK", "sample_count": prov_sample,
                                    "sample_period": "2024", "eligibility": "ELIGIBLE", "include_fixtures": False,
                                    "agg_model_versions": ["v1"], "agg_feature_versions": ["fv"],
                                    "identity": {"symbol": "600000", "horizon": l, "model_name": name,
                                                 "model_version": "v1", "artifact_id": "art-" + name, "feature_version": "fv"}}}
    return {"model_name": name, "model_version": "v1", "artifact_id": "art-" + name, "feature_version": "fv",
            "source": source, "status": status, "horizons": hz}


def test_select_excludes_model_without_oos_provenance():
    m = _model("lightgbm", 0.01)
    for l in m["horizons"].values():
        l.pop("oos_provenance", None)   # 无真实 OOS 来源证明
    assert ES.select_adopted_model([m]) is None


def test_select_excludes_model_with_insufficient_oos_samples():
    m = _model("lightgbm", 0.01, prov_sample=3)
    assert ES.select_adopted_model([m]) is None


def test_select_adopts_valid_lower_mae():
    a = _model("a", 0.10); b = _model("b", 0.02)
    sel = ES.select_adopted_model([a, b])
    assert sel is not None and sel["model_name"] == "b"


def test_select_ignores_non_prediction_event_source():
    stat = _model("statistical_mc", 0.001, source="computed_estimate_on_real_kline")
    assert ES.select_adopted_model([stat]) is None
