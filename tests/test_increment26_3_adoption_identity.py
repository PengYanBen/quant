"""Increment 26.3.1 — OOS 聚合证据强制存在(P1-01) + 制品/特征身份交叉核验(P1-02) 回归测试。

证明：
- validate_oos_provenance 要求 agg_model_versions / agg_feature_versions 必须存在、非空、且包含
  identity.model_version / identity.feature_version；缺失/空/不匹配一律拒绝；
- _horizon_perf / _horizon_qualified 交叉核验 identity.artifact_id / feature_version 与“当前模型”一致；
- 按 horizon 独立采纳不回归；无真实 OOS 时回退统计基线。
"""
from __future__ import annotations

from app.prediction.decision import estimate_service as ES
from app.prediction.decision import decision_card as DC
from app.prediction.decision import evidence_grade as EG

_DEF = "__default__"


def _prov(horizon="T+1", model="m", ver="v1", art="art-1", fv="fv", sample=25, status="OK",
          elig="ELIGIBLE", fixtures=False, period="2024-01~2024-12",
          agg_mv=_DEF, agg_fv=_DEF):
    """构造 OOS 来源证明。agg_mv/agg_fv 默认取与身份一致；显式传 None=缺字段，传[]=空数组，传list=自定义。"""
    p = {"source": "oos_aggregation", "status": status, "sample_count": sample,
         "sample_period": period, "eligibility": elig, "include_fixtures": fixtures,
         "identity": {"symbol": "600000", "horizon": horizon, "model_name": model, "model_version": ver,
                      "artifact_id": art, "feature_version": fv}}
    mv = [ver] if agg_mv == _DEF else agg_mv
    fv_ = [fv] if agg_fv == _DEF else agg_fv
    if mv is not None:
        p["agg_model_versions"] = mv
    if fv_ is not None:
        p["agg_feature_versions"] = fv_
    return p


def _hd(horizon, mae, nr, rr=None, model="m", ver="v1", src="oos", valid=True, fv="fv", art=None):
    if art is None:
        art = "art-" + model
    hd = {"risk": {"mae": mae, "mfe": 0.02, "mae_source": src},
          "buy": {"net_return": nr, "net_rr": (rr if rr is not None else nr)}}
    if valid and src == "oos":
        hd["oos_provenance"] = _prov(horizon=horizon, model=model, ver=ver, art=art, fv=fv)
    return hd


def _model(name, ver, horizons, status="OK", source="prediction_event"):
    return {"model_name": name, "model_version": ver, "source": source, "status": status,
            "artifact_id": "art-" + name, "feature_version": "fv", "horizons": horizons}


# ==================== P1-01 聚合证据必须存在 ====================
def test_missing_agg_model_versions_rejected():
    assert EG.validate_oos_provenance(_prov(agg_mv=None)) is False


def test_missing_agg_feature_versions_rejected():
    assert EG.validate_oos_provenance(_prov(agg_fv=None)) is False


def test_empty_agg_arrays_rejected():
    assert EG.validate_oos_provenance(_prov(agg_mv=[])) is False
    assert EG.validate_oos_provenance(_prov(agg_fv=[])) is False


def test_agg_model_version_mismatch_rejected():
    assert EG.validate_oos_provenance(_prov(agg_mv=["other_model"])) is False


def test_agg_feature_version_mismatch_rejected():
    assert EG.validate_oos_provenance(_prov(agg_fv=["other_fv"])) is False


# ==================== P1-02 制品/特征身份交叉核验 ====================
def test_artifact_id_mismatch_rejected():
    # _horizon_perf：identity.artifact_id != 当前模型 artifact_id → None
    hd = {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"},
          "oos_provenance": _prov(horizon="T+1", model="lightgbm", art="art-1")}
    m_diff = {"model_name": "lightgbm", "model_version": "v1", "artifact_id": "art-OTHER", "feature_version": "fv"}
    m_ok = {"model_name": "lightgbm", "model_version": "v1", "artifact_id": "art-1", "feature_version": "fv"}
    assert DC._horizon_perf(hd, expected_symbol="600000", expected_horizon="T+1", expected_model=m_diff) is None
    # _horizon_qualified：模型 artifact_id 与 provenance 不一致 → 不通过
    mod = _model("lightgbm", "v1", {"T+1": hd, "T+3": _hd("T+3", 0.9, 0.01, model="lightgbm", art="art-1"),
                                    "T+5": _hd("T+5", 0.9, 0.01, model="lightgbm", art="art-1")})
    mod["artifact_id"] = "art-DIFFERENT"
    assert ES.select_adopted_by_horizon([mod])["T+1"] is None


def test_feature_version_mismatch_rejected():
    hd = {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"},
          "oos_provenance": _prov(horizon="T+1", model="lightgbm", fv="fv")}
    m_diff = {"model_name": "lightgbm", "model_version": "v1", "artifact_id": "art-1", "feature_version": "fv-OTHER"}
    assert DC._horizon_perf(hd, expected_symbol="600000", expected_horizon="T+1", expected_model=m_diff) is None
    mod = _model("lightgbm", "v1", {"T+1": hd, "T+3": _hd("T+3", 0.9, 0.01, model="lightgbm"),
                                    "T+5": _hd("T+5", 0.9, 0.01, model="lightgbm")})
    mod["feature_version"] = "fv-OTHER"
    assert ES.select_adopted_by_horizon([mod])["T+1"] is None


def test_full_identity_all_consistent_passes():
    prov = _prov(horizon="T+1", model="lightgbm", art="art-lightgbm", fv="fv")
    assert EG.validate_oos_provenance(prov) is True
    hd = {"risk": {"mae": 0.01, "mfe": 0.02, "mae_source": "oos"}, "oos_provenance": prov}
    m = {"model_name": "lightgbm", "model_version": "v1", "artifact_id": "art-lightgbm", "feature_version": "fv"}
    perf = DC._horizon_perf(hd, expected_symbol="600000", expected_horizon="T+1", expected_model=m)
    assert perf is not None and perf["mae"] == 0.01
    mod = _model("lightgbm", "v1", {"T+1": hd, "T+3": _hd("T+3", 0.9, 0.01, model="lightgbm"),
                                    "T+5": _hd("T+5", 0.9, 0.01, model="lightgbm")})
    assert ES.select_adopted_by_horizon([mod])["T+1"]["model_name"] == "lightgbm"


# ==================== 跨周期隔离（26.3 不回归） ====================
def test_horizon_isolation_t1_low_mae_not_substitute_t5():
    X = _model("X", "v1", {"T+1": _hd("T+1", 0.01, 0.05, model="X"),
                           "T+3": _hd("T+3", 0.20, 0.05, model="X"),
                           "T+5": _hd("T+5", 0.50, 0.05, model="X")})
    Y = _model("Y", "v1", {"T+1": _hd("T+1", 0.30, 0.05, model="Y"),
                           "T+3": _hd("T+3", 0.10, 0.05, model="Y"),
                           "T+5": _hd("T+5", 0.02, 0.05, model="Y")})
    by = ES.select_adopted_by_horizon([X, Y])
    assert by["T+1"]["model_name"] == "X"
    assert by["T+5"]["model_name"] == "Y"


def test_horizon_isolation_t1_rr_not_concat_t5_return():
    P = _model("P", "v1", {"T+1": _hd("T+1", 0.05, 0.05, rr=9.0, model="P"),
                           "T+3": _hd("T+3", 0.05, 0.05, rr=1.0, model="P"),
                           "T+5": _hd("T+5", 0.05, 0.01, rr=0.5, model="P")})
    Q = _model("Q", "v1", {"T+1": _hd("T+1", 0.05, 0.05, rr=0.1, model="Q"),
                           "T+3": _hd("T+3", 0.05, 0.05, rr=1.0, model="Q"),
                           "T+5": _hd("T+5", 0.05, 0.06, rr=2.0, model="Q")})
    by = ES.select_adopted_by_horizon([P, Q])
    assert by["T+1"]["model_name"] == "P"
    assert by["T+5"]["model_name"] == "Q"


def test_horizon_isolation_independent_winners():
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


# ==================== 无真实 OOS → 回退统计基线 ====================
def test_no_real_oos_falls_back():
    # 无 oos_provenance / 无 MAE 的模型一律不合格 → 采纳返回 None（build_center_payload 将回退 statistical_baseline_only）
    bad = _model("Z", "v1", {l: _hd(l, 0.01, 0.05, model="Z", valid=False) for l in ("T+1", "T+3", "T+5")})
    assert ES.select_adopted_by_horizon([bad]) == {"T+1": None, "T+3": None, "T+5": None}
    assert ES.select_adopted_model([bad]) is None
    stat = _model("statistical_mc", "unified",
                  {l: _hd(l, 0.001, 0.05, model="statistical_mc", ver="unified") for l in ("T+1", "T+3", "T+5")},
                  source="computed_estimate_on_real_kline")
    assert ES.select_adopted_model([stat]) is None  # 统计基线不作为 ML 采纳
