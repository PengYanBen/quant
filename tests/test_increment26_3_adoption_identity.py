"""Increment 26.3 — 模型采纳周期一致性(P1-01) + OOS 完整身份校验(P1-02) 回归测试（hermetic，无网络）。

证明：
- 模型采纳按 horizon 独立评价，绝不把不同周期的 [OOS MAE / net_rr / net_return] 拼接成同一模型评分；
- OOS 来源证明必须**完整身份**（含 artifact_id、feature_version）且真实聚合证据链一致，否则 fail-closed。
"""
from __future__ import annotations

from app.prediction.decision import estimate_service as ES
from app.prediction.decision import decision_card as DC
from app.prediction.decision import evidence_grade as EG


def _prov(horizon="T+1", model="m", ver="v1", art="art-1", fv="fv", sample=25, status="OK",
          elig="ELIGIBLE", fixtures=False, period="2024-01~2024-12", agg_mv=None, agg_fv=None):
    p = {"source": "oos_aggregation", "status": status, "sample_count": sample,
         "sample_period": period, "eligibility": elig, "include_fixtures": fixtures,
         "identity": {"symbol": "600000", "horizon": horizon, "model_name": model,
                      "model_version": ver, "artifact_id": art, "feature_version": fv}}
    if agg_mv is not None:
        p["agg_model_versions"] = agg_mv
    if agg_fv is not None:
        p["agg_feature_versions"] = agg_fv
    return p


def _hd(horizon, mae, nr, rr=None, model="m", ver="v1", src="oos", valid=True, fv="fv"):
    hd = {"risk": {"mae": mae, "mfe": 0.02, "mae_source": src},
          "buy": {"net_return": nr, "net_rr": (rr if rr is not None else nr)}}
    if valid and src == "oos":
        hd["oos_provenance"] = _prov(horizon=horizon, model=model, ver=ver, fv=fv)
    return hd


def _model(name, ver, horizons, status="OK", source="prediction_event"):
    return {"model_name": name, "model_version": ver, "source": source, "status": status,
            "artifact_id": "art-" + name, "feature_version": "fv", "horizons": horizons}


# ==================== P1-01 周期一致性（不跨周期混用） ====================
def test_t1_low_mae_not_substitute_t5():
    # X: T+1 MAE 低(0.01) 但 T+5 MAE 高(0.50)；Y: T+1 高(0.30) 但 T+5 低(0.02)
    X = _model("X", "v1", {"T+1": _hd("T+1", 0.01, 0.05, model="X"),
                           "T+3": _hd("T+3", 0.20, 0.05, model="X"),
                           "T+5": _hd("T+5", 0.50, 0.05, model="X")})
    Y = _model("Y", "v1", {"T+1": _hd("T+1", 0.30, 0.05, model="Y"),
                           "T+3": _hd("T+3", 0.10, 0.05, model="Y"),
                           "T+5": _hd("T+5", 0.02, 0.05, model="Y")})
    by = ES.select_adopted_by_horizon([X, Y])
    assert by["T+1"]["model_name"] == "X"    # T+1 只按 T+1 MAE
    assert by["T+5"]["model_name"] == "Y"    # T+5 只按 T+5 MAE，绝不用 X 的 T+1 低 MAE 顶替


def test_t1_rr_not_concat_t5_return():
    # 同周期 MAE 相同时按该周期 RR 比较；P 的 T+1 高 RR 不得拼到 T+5
    P = _model("P", "v1", {"T+1": _hd("T+1", 0.05, 0.05, rr=9.0, model="P"),
                           "T+3": _hd("T+3", 0.05, 0.05, rr=1.0, model="P"),
                           "T+5": _hd("T+5", 0.05, 0.01, rr=0.5, model="P")})
    Q = _model("Q", "v1", {"T+1": _hd("T+1", 0.05, 0.05, rr=0.1, model="Q"),
                           "T+3": _hd("T+3", 0.05, 0.05, rr=1.0, model="Q"),
                           "T+5": _hd("T+5", 0.05, 0.06, rr=2.0, model="Q")})
    by = ES.select_adopted_by_horizon([P, Q])
    assert by["T+1"]["model_name"] == "P"    # T+1: P RR 更高
    assert by["T+5"]["model_name"] == "Q"    # T+5: Q RR 更高（不把 P 的 T+1 高 RR 拼来）


def test_horizons_isolated_independent_winners():
    A = _model("A", "v1", {"T+1": _hd("T+1", 0.01, 0.02, model="A"),
                           "T+3": _hd("T+3", 0.50, 0.02, model="A"),
                           "T+5": _hd("T+5", 0.50, 0.02, model="A")})
    B = _model("B", "v1", {"T+1": _hd("T+1", 0.50, 0.02, model="B"),
                           "T+3": _hd("T+3", 0.01, 0.02, model="B"),
                           "T+5": _hd("T+5", 0.01, 0.02, model="B")})
    by = ES.select_adopted_by_horizon([A, B])
    assert by["T+1"]["model_name"] == "A"
    assert by["T+3"]["model_name"] == "B"
    assert by["T+5"]["model_name"] == "B"


def test_no_qualified_oos_returns_none():
    bad = _model("Z", "v1", {l: _hd(l, 0.01, 0.05, model="Z", valid=False)
                             for l in ("T+1", "T+3", "T+5")})
    assert ES.select_adopted_by_horizon([bad]) == {"T+1": None, "T+3": None, "T+5": None}
    assert ES.select_adopted_model([bad]) is None


def test_statistical_source_never_adopted():
    stat = _model("statistical_mc", "unified",
                  {"T+1": _hd("T+1", 0.001, 0.05, model="statistical_mc", ver="unified"),
                   "T+3": _hd("T+3", 0.001, 0.05, model="statistical_mc", ver="unified"),
                   "T+5": _hd("T+5", 0.001, 0.05, model="statistical_mc", ver="unified")},
                  source="computed_estimate_on_real_kline")
    assert ES.select_adopted_model([stat]) is None


# ==================== P1-02 完整身份校验 ====================
def test_missing_artifact_id_not_real_oos():
    prov = _prov(); prov["identity"].pop("artifact_id", None)
    assert EG.validate_oos_provenance(prov) is False
    hd = {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"}, "oos_provenance": prov}
    assert DC._horizon_perf(hd) is None


def test_missing_feature_version_not_real_oos():
    prov = _prov(); prov["identity"].pop("feature_version", None)
    assert EG.validate_oos_provenance(prov) is False
    hd = {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"}, "oos_provenance": prov}
    assert DC._horizon_perf(hd) is None


def test_valid_full_identity_passes():
    prov = _prov()
    assert EG.validate_oos_provenance(prov) is True
    hd = {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"}, "oos_provenance": prov}
    perf = DC._horizon_perf(hd)
    assert perf is not None and perf["mae"] == 0.01


def test_wrong_symbol_horizon_model_identity_rejected():
    hd = {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"},
          "oos_provenance": _prov(horizon="T+1", model="lightgbm")}
    m = {"model_name": "lightgbm", "model_version": "v1"}
    assert DC._horizon_perf(hd, expected_symbol="600000", expected_horizon="T+5", expected_model=m) is None
    assert DC._horizon_perf(hd, expected_symbol="OTHER", expected_horizon="T+1", expected_model=m) is None
    assert DC._horizon_perf(hd, expected_symbol="600000", expected_horizon="T+1",
                            expected_model={"model_name": "xgboost", "model_version": "v1"}) is None
    assert DC._horizon_perf(hd, expected_symbol="600000", expected_horizon="T+1", expected_model=m) is not None


def test_aggregation_evidence_mismatch_rejected():
    prov = _prov(model="lightgbm", ver="v1"); prov["agg_model_versions"] = ["other_model"]
    assert EG.validate_oos_provenance(prov) is False
    prov2 = _prov(model="lightgbm", ver="v1", fv="fv"); prov2["agg_feature_versions"] = ["other_fv"]
    assert EG.validate_oos_provenance(prov2) is False
    prov3 = _prov(model="lightgbm", ver="v1")
    prov3["agg_model_versions"] = ["v1"]; prov3["agg_feature_versions"] = ["fv"]
    assert EG.validate_oos_provenance(prov3) is True


def test_horizon_qualified_requires_full_identity():
    m = _model("lightgbm", "v1",
               {"T+1": {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"},
                        "buy": {"net_return": 0.05, "net_rr": 1.5},
                        "oos_provenance": _prov(horizon="T+1", model="lightgbm", fv="")}})  # 空 feature_version
    assert ES.select_adopted_by_horizon([m])["T+1"] is None
