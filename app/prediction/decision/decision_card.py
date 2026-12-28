"""Increment 26 / 26.1 决策 MVP — 决策卡富化（在既有 /center payload 之上补验证等级 + 模型×周期对比）。

纯函数 ``build_decision_card(center_payload, grade_resolver=None)``：
- 复用 ``estimate_service.build_center_payload`` 已算好的 models / horizons / overview；
- 为每个 model×horizon 附：决策字段（买入区间/最高买价/卖出/止盈止损/净收益/风险收益比/潜在亏损）+
  **该周期自身**实际历史表现（仅真实前向 OOS；无→None 不伪造）+ **验证等级**；
- 生成 ``model_horizon_comparison`` 与整体 ``verification_grade``（取"采纳模型 @ 推荐周期"的真实等级）。

Increment 26.1 修正：
- P0-01：默认 resolver 向 ``evidence_grade.grade_for_model`` 传入**完整身份**
  (artifact_id/feature_version/calibration_version/method/method_version)；身份不齐→fail-closed，绝不 VERIFIED_OOS。
- P1-01：每个周期的 ``has_nominal_dist`` 只由 ``is_valid_distribution``（真实有效分位分布）决定，默认 False。
- P1-02：``actual_performance`` **严格按 symbol+horizon+model 各自的真实前向 OOS** 取值；绝不复用其他周期。
"""
from __future__ import annotations

from . import evidence_grade as EG

HORIZONS = [("T+1", 1), ("T+3", 3), ("T+5", 5)]


def _plrate(loss_amt, capital):
    try:
        if loss_amt is None or not capital:
            return None
        return round(-abs(float(loss_amt)) / float(capital), 6)
    except Exception:
        return None


def _horizon_perf(hd, expected_symbol=None, expected_horizon=None, expected_model=None):
    """P0-01/P1-02(26.2/26.3)：actual_performance 仅在有**完整身份的真实前向 OOS 聚合来源证明**时返回，否则 None。

    身份必须含 symbol/horizon/model_name/model_version/**artifact_id/feature_version**，由
    ``EG.validate_oos_provenance`` 统一 fail-closed 校验（含真实聚合证据链 + 样本量 + 非 fixture）。
    并交叉校验 provenance.identity 的 symbol/horizon/model 与当前记录一致；错配 → None。
    """
    if not isinstance(hd, dict):
        return None
    prov = hd.get("oos_provenance") or {}
    if not EG.validate_oos_provenance(prov):
        return None
    ident = prov.get("identity") or {}
    if expected_horizon is not None and str(ident.get("horizon")) != str(expected_horizon):
        return None
    if expected_symbol is not None and str(ident.get("symbol")) != str(expected_symbol):
        return None
    if expected_model is not None:
        if str(ident.get("model_name")) != str(expected_model.get("model_name")):
            return None
        if str(ident.get("model_version")) != str(expected_model.get("model_version")):
            return None
        # P1-02(26.3.1)：交叉核验制品/特征版本与当前模型一致（缺失或不匹配即拒绝）
        if str(ident.get("artifact_id")) != str(expected_model.get("artifact_id")):
            return None
        if str(ident.get("feature_version")) != str(expected_model.get("feature_version")):
            return None
    risk = hd.get("risk") or {}
    mae = risk.get("mae"); mfe = risk.get("mfe")
    if mae is None and mfe is None:
        return None
    return {"mae": mae, "mfe": mfe, "mae_source": "oos",
            "sample_count": int(prov.get("sample_count")),
            "sample_period": prov.get("sample_period"), "eligibility": "ELIGIBLE",
            "source": "oos_aggregation", "identity": ident, "status": prov.get("status"),
            "target_date": hd.get("target_date"), "horizon_days": hd.get("horizon_days")}


def _identity_for(m, hd):
    """从模型块 + 该周期块构造完整身份（缺失即 None → fail-closed）。"""
    hd = hd or {}
    return {
        "artifact_id": m.get("artifact_id"),
        "feature_version": m.get("feature_version"),
        "calibration_version": hd.get("calibration_version") or m.get("calibration_version"),
        "method": m.get("calibration_method"),
        "method_version": m.get("calibration_method_version"),
        # P1-01：只有当该周期 close 分位分布真实有效时才允许 nominal
        "has_nominal_dist": EG.is_valid_distribution((hd.get("quantiles") or {}).get("close")),
    }


def _default_resolver(symbol, horizon, model_name, model_version, identity):
    ident = identity or {}
    return EG.grade_for_model(
        symbol, horizon, model_name, model_version,
        artifact_id=ident.get("artifact_id"),
        feature_version=ident.get("feature_version"),
        calibration_version=ident.get("calibration_version"),
        method=ident.get("method"), method_version=ident.get("method_version"),
        has_nominal_dist=bool(ident.get("has_nominal_dist", False)))


def _resolve(resolver, symbol, horizon, model_name, model_version, identity):
    """默认走完整身份；注入的测试 resolver 保持 4 参向后兼容。"""
    if resolver is None:
        return _default_resolver(symbol, horizon, model_name, model_version, identity)
    return resolver(symbol, horizon, model_name, model_version)


def build_decision_card(center_payload, grade_resolver=None):
    """在 center_payload 上追加 verification_grade / model_horizon_comparison，返回超集 dict。"""
    payload = dict(center_payload or {})
    symbol = payload.get("symbol")
    overview = payload.get("overview") or {}
    capital = overview.get("capital")
    models = payload.get("models") or []
    requested = payload.get("requested_horizons")
    if requested:
        hzs = [(str(x), int(str(x)[2:])) for x in requested]
    else:
        hzs = HORIZONS

    models_out, comp = [], []
    for m in models:
        m = dict(m or {})
        mn, mv = m.get("model_name"), m.get("model_version")
        grades = []
        identity_map = {}
        for label, _h in hzs:
            hd = (m.get("horizons") or {}).get(label) or {}
            buy = hd.get("buy") or {}
            sell = hd.get("sell") or {}
            cq = (hd.get("quantiles") or {}).get("close") or {}
            identity = _identity_for(m, hd)
            identity_map[label] = identity
            if payload.get("historical_as_of"):
                g = {"grade": "INSUFFICIENT_EVIDENCE",
                     "reasons": ["historical_as_of_oos_not_joined", "historical_qfq_not_archived_strict_pit"]}
            elif mn:
                try:
                    g = _resolve(grade_resolver, symbol, label, mn, mv, identity)
                except Exception:
                    g = {"grade": EG.CANNOT_VERIFY, "reasons": ["grade_resolver_error"]}
            else:
                g = {"grade": EG.CANNOT_VERIFY, "reasons": ["no_model_identity"]}
            grades.append(g.get("grade"))
            comp.append({
                "model_name": mn, "model_version": mv, "source": m.get("source"),
                "horizon": label, "horizon_days": hd.get("horizon_days"), "status": hd.get("status"),
                "p10": cq.get("p10"), "p25": cq.get("p25"), "p50": cq.get("p50"),
                "p75": cq.get("p75"), "p90": cq.get("p90"),
                "buy_range_low": buy.get("reasonable_buy_low"),
                "buy_range_high": buy.get("reasonable_buy_high"),
                "max_acceptable_buy_price": buy.get("max_acceptable_buy_price"),
                "preferred_entry_price": buy.get("preferred_entry_price"),
                "legal_price_limit_low": buy.get("legal_price_limit_low"),
                "legal_price_limit_high": buy.get("legal_price_limit_high"),
                "expected_sell_price": sell.get("preferred_sell_price"),
                "take_profit_1": sell.get("take_profit_1"), "take_profit_2": sell.get("take_profit_2"),
                "stop_loss_price": sell.get("stop_loss_price"),
                "breakeven_sell_price": sell.get("breakeven_sell_price"),
                "net_return": buy.get("net_return"), "net_rr": buy.get("net_rr"),
                "loss_amt": buy.get("loss_amt"),
                "potential_loss_rate": _plrate(buy.get("loss_amt"), capital),
                "actual_performance": _horizon_perf(hd, expected_symbol=symbol, expected_horizon=label, expected_model=m),   # P1-02：严格按本周期真实 OOS
                "verification_grade": g.get("grade"), "grade_reasons": g.get("reasons"),
            })
        m["verification_grade"] = EG.strongest_grade(grades)
        m["_identity_map"] = identity_map
        models_out.append(m)

    adopted = overview.get("adopted_model") or None
    best_h = overview.get("estimated_best_horizon")
    if overview.get("decision_basis") == "none" or not adopted or not best_h:
        og = {"grade": EG.CANNOT_VERIFY,
              "reasons": ["no_adopted_model" if overview.get("decision_basis") == "none"
                          else "no_selected_horizon"]}
    elif payload.get("historical_as_of"):
        og = {"grade": "INSUFFICIENT_EVIDENCE",
              "reasons": ["historical_as_of_oos_not_joined", "historical_qfq_not_archived_strict_pit"]}
    else:
        adopted_identity = {}
        for mo in models_out:
            if (mo.get("model_name") == adopted.get("model_name")
                    and str(mo.get("model_version")) == str(adopted.get("model_version"))):
                adopted_identity = (mo.get("_identity_map") or {}).get(best_h) or {}
                break
        try:
            og = _resolve(grade_resolver, symbol, best_h,
                          adopted.get("model_name"), adopted.get("model_version"), adopted_identity)
        except Exception:
            og = {"grade": EG.CANNOT_VERIFY, "reasons": ["grade_resolver_error"]}

    for mo in models_out:
        mo.pop("_identity_map", None)

    payload["models"] = models_out
    payload["model_horizon_comparison"] = comp
    payload["verification_grade"] = og.get("grade")
    payload["verification_grade_detail"] = {
        "grade": og.get("grade"), "reasons": og.get("reasons"),
        "adopted_model": adopted, "horizon": best_h,
        "oos_status": None,
        "note": "VERIFIED_OOS 仅在真实前向 OOS 合格样本≥阈值且校准验证通过(且完整身份匹配)时出现；"
                "当前真实 OOS 样本为 0 时只可能是 UNCALIBRATED_NOMINAL / CANNOT_VERIFY。",
    }
    return payload
