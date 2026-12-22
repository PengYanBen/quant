"""Increment 26.1 — 交易决策可信度修正 回归测试（hermetic，无网络）。

覆盖 §二：
- P0-01 校准证据严格完整身份匹配：完整身份一致才可用于 VERIFIED_OOS；artifact_id / feature_version /
  calibration_version / horizon 任一不一致 → 拒绝（不用其校准证据）；身份缺失 → fail-closed。
- P1-01 has_nominal_dist 默认 False，仅真实有效分位分布（is_valid_distribution）才 UNCALIBRATED_NOMINAL；
  无/空/无效分布 → CANNOT_VERIFY。
- P1-02 历史表现严格按预测周期（不允许 T+1 MAE 顶替 T+3/T+5；path_simulation 非真实前向 OOS → None）。
- P1-03 采纳模型多准则字典序（非仅最高净收益，优先低 OOS MAE）。
"""
from __future__ import annotations

import time

import pytest

from app.prediction import config as pconfig
from app.prediction.calibration import store as cal_store
from app.prediction.decision import evidence_grade as EG
from app.prediction.decision import decision_card as DC
from app.prediction.decision import estimate_service as ES

_FULL_ID = dict(symbol="600000", horizon="T+1", model_name="statistical_mc", model_version="v1",
                artifact_id="art-1", feature_version="fv-2", calibration_version="cal-1",
                method="split_conformal_time_split", method_version="v2")


def _setup_validated_cal(monkeypatch, tmp_path, ident):
    """在临时 prediction DB 里登记一条 validated 校准证据（完整身份），返回 evidence。"""
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    cal_store.reset_for_tests()
    cal_store.init_table()
    rec = dict(ident)
    rec.update({"status": "validated", "calibrated_coverage": 0.8, "sample_count": 30,
                "validation_sample_count": 30, "certified_at": time.time(),
                "qhat_json": {"close": {"80": 0.12}}})
    return cal_store.register_evidence(rec)


def _patch_oos(monkeypatch, n, mn=20):
    from app.prediction.oos_evaluation import aggregation_service as agg
    monkeypatch.setattr(agg, "aggregate",
                        lambda **k: {"sample_count": n, "min_samples": mn,
                                     "status": "OK" if n >= mn else "BLOCKED"})


# ============================ P0-01 严格完整身份 ============================
def test_p0_identity_full_match_allows_verified(monkeypatch, tmp_path):
    _setup_validated_cal(monkeypatch, tmp_path, _FULL_ID)
    _patch_oos(monkeypatch, 30)
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1",
                           artifact_id="art-1", feature_version="fv-2", calibration_version="cal-1",
                           method="split_conformal_time_split", method_version="v2",
                           has_nominal_dist=True)
    assert r["grade"] == EG.VERIFIED_OOS


def test_p0_artifact_mismatch_rejected(monkeypatch, tmp_path):
    _setup_validated_cal(monkeypatch, tmp_path, _FULL_ID)
    _patch_oos(monkeypatch, 30)
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1",
                           artifact_id="art-OTHER", feature_version="fv-2", calibration_version="cal-1",
                           method="split_conformal_time_split", method_version="v2", has_nominal_dist=True)
    assert r["grade"] != EG.VERIFIED_OOS


def test_p0_feature_version_mismatch_rejected(monkeypatch, tmp_path):
    _setup_validated_cal(monkeypatch, tmp_path, _FULL_ID)
    _patch_oos(monkeypatch, 30)
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1",
                           artifact_id="art-1", feature_version="fv-OTHER", calibration_version="cal-1",
                           method="split_conformal_time_split", method_version="v2", has_nominal_dist=True)
    assert r["grade"] != EG.VERIFIED_OOS


def test_p0_calibration_version_mismatch_rejected(monkeypatch, tmp_path):
    _setup_validated_cal(monkeypatch, tmp_path, _FULL_ID)
    _patch_oos(monkeypatch, 30)
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1",
                           artifact_id="art-1", feature_version="fv-2", calibration_version="cal-OTHER",
                           method="split_conformal_time_split", method_version="v2", has_nominal_dist=True)
    assert r["grade"] != EG.VERIFIED_OOS


def test_p0_horizon_mismatch_rejected(monkeypatch, tmp_path):
    _setup_validated_cal(monkeypatch, tmp_path, _FULL_ID)
    _patch_oos(monkeypatch, 30)
    r = EG.grade_for_model("600000", "T+3", "statistical_mc", "v1",  # 不同周期
                           artifact_id="art-1", feature_version="fv-2", calibration_version="cal-1",
                           method="split_conformal_time_split", method_version="v2", has_nominal_dist=True)
    assert r["grade"] != EG.VERIFIED_OOS


def test_p0_missing_identity_failclosed_cannot_verify(monkeypatch):
    _patch_oos(monkeypatch, 0)
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1")  # 无 artifact/feature/cal 身份
    assert r["grade"] == EG.CANNOT_VERIFY


def test_p0_store_requires_full_identity(monkeypatch, tmp_path):
    _setup_validated_cal(monkeypatch, tmp_path, _FULL_ID)
    # require_full_identity=True 且缺 artifact_id → None
    got = cal_store.get_calibration_evidence(symbol="600000", horizon="T+1", model_name="statistical_mc",
                                             model_version="v1", artifact_id=None, feature_version="fv-2",
                                             calibration_version="cal-1", method="split_conformal_time_split",
                                             method_version="v2")
    assert got is None
    # 完整命中 → validated
    ok = cal_store.get_calibration_evidence(**_FULL_ID)
    assert ok is not None and ok.get("validated") is True


# ============================ P1-01 有效分布门槛 ============================
def test_p1_valid_distribution_true():
    assert EG.is_valid_distribution({"p10": 9, "p25": 9.5, "p50": 10, "p75": 10.5, "p90": 11}) is True


@pytest.mark.parametrize("bad", [
    None,
    {},
    {"p10": 9, "p25": 9.5, "p50": 10, "p75": 10.5},                        # 缺 p90
    {"p10": 10, "p25": 9.5, "p50": 9, "p75": 10.5, "p90": 11},             # 非单调
    {"p10": 9, "p25": 9.5, "p50": float("nan"), "p75": 10.5, "p90": 11},   # 非有限
    {"p10": -1, "p25": -0.5, "p50": 0, "p75": 0.5, "p90": 1},              # p50<=0
])
def test_p1_invalid_distribution_false(bad):
    assert EG.is_valid_distribution(bad) is False


def test_p1_no_distribution_cannot_verify(monkeypatch):
    _patch_oos(monkeypatch, 0)
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 0, "min_samples": 20},
                                       has_nominal_dist=False)
    assert r["grade"] == EG.CANNOT_VERIFY


def test_p1_valid_distribution_uncalibrated(monkeypatch):
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 0, "min_samples": 20},
                                       has_nominal_dist=True)
    assert r["grade"] == EG.UNCALIBRATED_NOMINAL


def test_p1_default_has_nominal_dist_false(monkeypatch):
    _patch_oos(monkeypatch, 0)
    # grade_for_model 默认 has_nominal_dist=False → 无分布证据 → CANNOT_VERIFY
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1")
    assert r["grade"] == EG.CANNOT_VERIFY


# ============================ P1-02 按周期历史表现 ============================
def _card_payload_per_horizon():
    valid = {"p10": 9.0, "p25": 9.5, "p50": 10.0, "p75": 10.5, "p90": 11.0}

    def hz(days, mae=None, src=None, quants=None, label="T+1"):
        d = {"status": "ESTIMATE", "horizon_days": days,
             "buy": {"reasonable_buy_high": 10.5, "max_acceptable_buy_price": 10.5,
                     "net_return": 0.03, "net_rr": 1.6, "loss_amt": -2400},
             "sell": {"preferred_sell_price": 10.8, "take_profit_1": 10.9, "stop_loss_price": 9.6}}
        if mae is not None:
            d["risk"] = {"mae": mae, "mfe": 0.02, "mae_source": src}
            if src == "oos":
                d["oos_provenance"] = {"source": "oos_aggregation", "status": "OK", "sample_count": 25,
                    "sample_period": "2024-01~2024-12", "eligibility": "ELIGIBLE", "include_fixtures": False,
                    "agg_model_versions": ["v1"], "agg_feature_versions": ["fv"],
                    "identity": {"symbol": "600000", "horizon": label, "model_name": "statistical_mc",
                                 "model_version": "v1", "artifact_id": "art-1", "feature_version": "fv"}}
        if quants is not None:
            d["quantiles"] = {"close": quants}
        return d
    return {"ok": True, "symbol": "600000",
            "overview": {"capital": 30000, "decision_basis": "statistical_baseline_only",
                         "adopted_model": {"model_name": "statistical_mc", "model_version": "v1"},
                         "estimated_best_horizon": "T+1"},
            "models": [{"model_name": "statistical_mc", "model_version": "v1",
                        "artifact_id": "art-1", "feature_version": "fv",
                        "source": "computed_estimate_on_real_kline", "status": "ESTIMATE",
                        "horizons": {"T+1": hz(1, mae=0.01, src="oos", quants=valid, label="T+1"),
                                     "T+3": hz(3, mae=0.05, src="oos", quants=valid, label="T+3"),
                                     "T+5": hz(5, mae=0.02, src="path_simulation", quants=valid, label="T+5")}}],
            "model_reliability": {"status": "BLOCKED", "models": []}}


def test_p1_2_per_horizon_performance_no_leakage():
    card = DC.build_decision_card(_card_payload_per_horizon(),
                                  grade_resolver=lambda s, h, mn, mv: {"grade": EG.UNCALIBRATED_NOMINAL, "reasons": []})
    rows = {r["horizon"]: r for r in card["model_horizon_comparison"]}
    assert rows["T+1"]["actual_performance"]["mae"] == 0.01
    assert rows["T+3"]["actual_performance"]["mae"] == 0.05   # 绝不复用 T+1 的 0.01
    assert rows["T+5"]["actual_performance"] is None           # path_simulation 非真实前向 OOS → None


# ============================ decision_card 身份穿透 + has_nominal_dist ============================
def test_card_default_resolver_threads_full_identity(monkeypatch):
    captured = {}

    def fake_grade(symbol, horizon, model_name, model_version, feature_version=None,
                   calibration_version=None, artifact_id=None, method=None, method_version=None,
                   walk_forward=None, has_nominal_dist=False, is_fixture=False, min_samples=20):
        captured.update(dict(artifact_id=artifact_id, feature_version=feature_version,
                             calibration_version=calibration_version, method=method,
                             method_version=method_version, has_nominal_dist=has_nominal_dist))
        return {"grade": EG.CANNOT_VERIFY, "reasons": []}
    monkeypatch.setattr(EG, "grade_for_model", fake_grade)
    m = {"model_name": "statistical_mc", "model_version": "v1", "artifact_id": "art-1",
         "feature_version": "fv", "calibration_method": "m", "calibration_method_version": "mv"}
    hd = {"quantiles": {"close": {"p10": 9, "p25": 9.5, "p50": 10, "p75": 10.5, "p90": 11}},
          "calibration_version": "cv"}
    DC._default_resolver("600000", "T+1", "statistical_mc", "v1", DC._identity_for(m, hd))
    assert captured == {"artifact_id": "art-1", "feature_version": "fv", "calibration_version": "cv",
                        "method": "m", "method_version": "mv", "has_nominal_dist": True}


def test_card_no_valid_distribution_cannot_verify_default_resolver():
    p = _card_payload_per_horizon()
    for l in ("T+1", "T+3", "T+5"):
        p["models"][0]["horizons"][l].pop("quantiles", None)  # 无有效分布
    card = DC.build_decision_card(p)  # 默认 resolver，无注入
    assert card["verification_grade"] == EG.CANNOT_VERIFY


# ============================ P1-03 多准则采纳 ============================
def _mk_model(name, mae, rr, nr, ok=True):
    def _hz(l):
        return {"buy": {"net_return": nr, "net_rr": rr}, "risk": {"mae": mae},
                "oos_provenance": {"source": "oos_aggregation", "status": "OK", "sample_count": 25,
                    "sample_period": "2024-01~2024-12", "eligibility": "ELIGIBLE", "include_fixtures": False,
                    "agg_model_versions": ["v1"], "agg_feature_versions": ["fv"],
                    "identity": {"symbol": "600000", "horizon": l, "model_name": name,
                                 "model_version": "v1", "artifact_id": "art-" + name, "feature_version": "fv"}}}
    return {"model_name": name, "model_version": "v1",
            "artifact_id": "art-" + name, "feature_version": "fv",
            "source": "prediction_event", "status": "OK" if ok else "INSUFFICIENT",
            "horizons": {l: _hz(l) for l, _ in (("T+1", 1), ("T+3", 3), ("T+5", 5))}}


def test_p1_3_select_prefers_lower_oos_mae_over_higher_return():
    a = _mk_model("A", mae=0.10, rr=3.0, nr=0.20)   # 高预测收益但误差大
    b = _mk_model("B", mae=0.02, rr=1.5, nr=0.08)   # 收益低但误差小
    assert ES.select_adopted_model([a, b])["model_name"] == "B"


def test_p1_3_select_none_when_no_ok_model():
    assert ES.select_adopted_model([_mk_model("A", 0.1, 2, 0.1, ok=False)]) is None
