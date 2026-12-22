"""Increment 26 — 交易决策 MVP 测试（hermetic，无网络）。

覆盖：
- evidence_grade.classify_verification_grade 各分支（ELIGIBLE=0 非 VERIFIED_OOS；无分布→CANNOT_VERIFY；
  fixture→CANNOT_VERIFY；eligible>=min+校准→VERIFIED_OOS；仅 walk-forward→WALK_FORWARD）。
- evidence_grade.grade_for_model 真实信号接线（monkeypatch aggregate + calibration）。
- decision_card.build_decision_card 在 stub payload 上的富化：字段齐全、actual_performance 诚实为 None、
  整体/每模型验证等级正确、decision_basis=none→CANNOT_VERIFY、不伪造。
"""
from __future__ import annotations

from app.prediction.decision import evidence_grade as EG
from app.prediction.decision import decision_card as DC


# ---------- evidence_grade 分类器 ----------
def test_eligible_zero_no_dist_cannot_verify():
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 0, "min_samples": 20},
                                       has_nominal_dist=False)
    assert r["grade"] == EG.CANNOT_VERIFY


def test_eligible_zero_with_nominal_dist_uncalibrated_never_verified():
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 0, "min_samples": 20},
                                       has_nominal_dist=True)
    assert r["grade"] == EG.UNCALIBRATED_NOMINAL
    assert r["grade"] != EG.VERIFIED_OOS


def test_fixture_always_cannot_verify():
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 100, "min_samples": 20},
                                       calibration={"validated": True}, has_nominal_dist=True,
                                       is_fixture=True)
    assert r["grade"] == EG.CANNOT_VERIFY


def test_eligible_and_calibrated_is_verified():
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 25, "min_samples": 20},
                                       calibration={"validated": True}, has_nominal_dist=True)
    assert r["grade"] == EG.VERIFIED_OOS


def test_eligible_but_not_calibrated_not_verified():
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 25, "min_samples": 20},
                                       calibration={"validated": False}, has_nominal_dist=True)
    assert r["grade"] in (EG.UNCALIBRATED_NOMINAL, EG.CANNOT_VERIFY)
    assert r["grade"] != EG.VERIFIED_OOS


def test_walk_forward_only_is_walk_forward():
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 0, "min_samples": 20},
                                       walk_forward={"available": True, "sample_count": 120},
                                       has_nominal_dist=True)
    assert r["grade"] == EG.WALK_FORWARD


def test_insufficient_samples_with_dist_uncalibrated():
    r = EG.classify_verification_grade(forward_oos={"eligible_count": 5, "min_samples": 20},
                                       has_nominal_dist=True)
    assert r["grade"] == EG.UNCALIBRATED_NOMINAL


def test_strongest_grade_ranking():
    assert EG.strongest_grade([EG.CANNOT_VERIFY, EG.UNCALIBRATED_NOMINAL]) == EG.UNCALIBRATED_NOMINAL
    assert EG.strongest_grade([EG.WALK_FORWARD, EG.VERIFIED_OOS]) == EG.VERIFIED_OOS
    assert EG.strongest_grade([]) == EG.CANNOT_VERIFY


# ---------- grade_for_model 真实信号接线 ----------
def test_grade_for_model_wiring_empty_oos(monkeypatch):
    from app.prediction.oos_evaluation import aggregation_service as agg
    from app.prediction.calibration import store as cal_store
    monkeypatch.setattr(agg, "aggregate", lambda **k: {"sample_count": 0, "min_samples": 20, "status": "BLOCKED"})
    monkeypatch.setattr(cal_store, "get_calibration_evidence", lambda **k: None)
    # Increment 26.1 P1-01：has_nominal_dist 默认 False，此处显式声明存在有效分布
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1", has_nominal_dist=True)
    assert r["grade"] == EG.UNCALIBRATED_NOMINAL


def test_grade_for_model_wiring_verified(monkeypatch):
    from app.prediction.oos_evaluation import aggregation_service as agg
    from app.prediction.calibration import store as cal_store
    monkeypatch.setattr(agg, "aggregate", lambda **k: {"sample_count": 30, "min_samples": 20, "status": "OK"})
    monkeypatch.setattr(cal_store, "get_calibration_evidence", lambda **k: {"validated": True})
    # Increment 26.1 P0-01：VERIFIED_OOS 需完整身份齐备
    r = EG.grade_for_model("600000", "T+1", "statistical_mc", "v1",
                           artifact_id="art-1", feature_version="fv-2", calibration_version="cal-1",
                           method="split_conformal_time_split", method_version="v2", has_nominal_dist=True)
    assert r["grade"] == EG.VERIFIED_OOS


# ---------- decision_card 富化 ----------
def _stub_payload(decision_basis="statistical_baseline_only", adopted=True):
    def hz(label, days):
        return {"status": "ESTIMATE", "horizon_days": days,
                "buy": {"reasonable_buy_low": None, "reasonable_buy_high": 10.5,
                        "max_acceptable_buy_price": 10.5, "preferred_entry_price": None,
                        "legal_price_limit_low": 9.0, "legal_price_limit_high": 11.0,
                        "net_return": 0.03, "net_rr": 1.6, "loss_amt": -2400},
                "sell": {"preferred_sell_price": 10.8, "take_profit_1": 10.9,
                         "take_profit_2": 11.1, "stop_loss_price": 9.6,
                         "breakeven_sell_price": 10.1}}
    return {
        "ok": True, "symbol": "600000",
        "overview": {"capital": 30000, "decision_basis": decision_basis,
                     "adopted_model": ({"model_name": "statistical_mc", "model_version": "v1"} if adopted else None),
                     "estimated_best_horizon": "T+1"},
        "models": [{
            "model_name": "statistical_mc", "model_version": "v1",
            "artifact_id": "art-1", "feature_version": "fv",
            "source": "computed_estimate_on_real_kline", "status": "ESTIMATE",
            "horizons": {"T+1": hz("T+1", 1), "T+3": hz("T+3", 3), "T+5": hz("T+5", 5)},
        }],
        "model_reliability": {"status": "BLOCKED", "models": []},
    }


def test_card_enriches_and_honest_nulls():
    card = DC.build_decision_card(_stub_payload(),
                                  grade_resolver=lambda s, h, mn, mv: {"grade": EG.UNCALIBRATED_NOMINAL,
                                                                        "reasons": ["no_oos"]})
    assert card["verification_grade"] == EG.UNCALIBRATED_NOMINAL
    rows = card["model_horizon_comparison"]
    assert len(rows) == 3
    r1 = [r for r in rows if r["horizon"] == "T+1"][0]
    assert r1["max_acceptable_buy_price"] == 10.5
    assert r1["stop_loss_price"] == 9.6
    assert r1["net_rr"] == 1.6
    assert r1["potential_loss_rate"] == round(-2400 / 30000, 6)
    # 无真实 OOS（model_reliability BLOCKED）→ actual_performance 必须 None，绝不伪造
    assert r1["actual_performance"] is None
    assert r1["verification_grade"] == EG.UNCALIBRATED_NOMINAL


def test_card_verified_passthrough():
    card = DC.build_decision_card(_stub_payload(),
                                  grade_resolver=lambda s, h, mn, mv: {"grade": EG.VERIFIED_OOS, "reasons": []})
    assert card["verification_grade"] == EG.VERIFIED_OOS


def test_card_decision_none_is_cannot_verify():
    card = DC.build_decision_card(_stub_payload(decision_basis="none", adopted=False),
                                  grade_resolver=lambda s, h, mn, mv: {"grade": EG.VERIFIED_OOS, "reasons": []})
    assert card["verification_grade"] == EG.CANNOT_VERIFY


def test_card_actual_performance_populated_when_oos_present():
    p = _stub_payload()
    # Increment 26.1 P1-02：实际表现来自该周期自身真实前向 OOS（risk.mae_source=="oos"），不再跨周期复用 model_reliability
    p["models"][0]["horizons"]["T+1"]["risk"] = {"mae": 0.012, "mfe": 0.02, "mae_source": "oos"}
    # Increment 26.2 P0-01：actual_performance 需真实前向 OOS 聚合来源证明，而非仅 mae_source 字符串
    p["models"][0]["horizons"]["T+1"]["oos_provenance"] = {
        "source": "oos_aggregation", "status": "OK", "sample_count": 25, "sample_period": "2024-01~2024-12",
        "eligibility": "ELIGIBLE", "include_fixtures": False,
        "agg_model_versions": ["v1"], "agg_feature_versions": ["fv"],
        "identity": {"symbol": "600000", "horizon": "T+1", "model_name": "statistical_mc", "model_version": "v1", "artifact_id": "art-1", "feature_version": "fv"}}
    card = DC.build_decision_card(p, grade_resolver=lambda s, h, mn, mv: {"grade": EG.UNCALIBRATED_NOMINAL, "reasons": []})
    r1 = [r for r in card["model_horizon_comparison"] if r["horizon"] == "T+1"][0]
    assert r1["actual_performance"] is not None
    assert r1["actual_performance"]["mae"] == 0.012
