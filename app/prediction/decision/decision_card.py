"""Increment 26 决策 MVP — 决策卡富化（在既有 /center payload 之上补验证等级 + 模型×周期对比）。

纯函数 ``build_decision_card(center_payload, grade_resolver=None)``：
- 复用 ``estimate_service.build_center_payload`` 已算好的 models / horizons / overview / model_reliability；
- 为每个 model×horizon 附：决策字段（买入区间/最高买价/卖出/止盈止损/净收益/风险收益比/潜在亏损）+
  **实际历史表现**（真实 OOS MAE/MFE/覆盖率；无合格样本→None，绝不伪造）+
  **验证等级**（VERIFIED_OOS / WALK_FORWARD / UNCALIBRATED_NOMINAL / CANNOT_VERIFY）；
- 生成 ``model_horizon_comparison`` 与整体 ``verification_grade``（取"采纳模型 @ 推荐周期"的真实等级）。

不重算价格/收益公式，只做结构化富化；ELIGIBLE=0 时等级绝不为 VERIFIED_OOS。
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


def _perf(rm):
    """从 model_reliability.models 的单项提取真实 OOS 指标；无合格样本→None（不伪造）。"""
    if not isinstance(rm, dict):
        return None
    m = rm.get("metrics") or {}
    if m.get("path_mae") is None and m.get("path_mfe") is None \
            and m.get("coverage_80") is None and m.get("close_mae") is None:
        return None
    return {"sample_count": rm.get("sample_count"), "status": rm.get("status"),
            "path_mae": m.get("path_mae"), "path_mfe": m.get("path_mfe"),
            "close_mae": m.get("close_mae"), "coverage_80": m.get("coverage_80"),
            "sample_period": rm.get("sample_period")}


def _default_resolver(symbol, horizon, model_name, model_version):
    return EG.grade_for_model(symbol, horizon, model_name, model_version)


def build_decision_card(center_payload, grade_resolver=None):
    """在 center_payload 上追加 verification_grade / model_horizon_comparison，返回超集 dict。"""
    payload = dict(center_payload or {})
    symbol = payload.get("symbol")
    overview = payload.get("overview") or {}
    capital = overview.get("capital")
    rel = payload.get("model_reliability") or {}
    rel_models = {}
    if isinstance(rel, dict):
        for rm in (rel.get("models") or []):
            rel_models[(rm.get("model_name"), rm.get("model_version"))] = rm
    resolver = grade_resolver or _default_resolver

    models = payload.get("models") or []
    models_out, comp = [], []
    for m in models:
        m = dict(m or {})
        mn, mv = m.get("model_name"), m.get("model_version")
        perf = _perf(rel_models.get((mn, mv)))
        grades = []
        for label, _h in HORIZONS:
            hd = (m.get("horizons") or {}).get(label) or {}
            buy = hd.get("buy") or {}
            sell = hd.get("sell") or {}
            if mn:
                try:
                    g = resolver(symbol, label, mn, mv)
                except Exception:
                    g = {"grade": EG.CANNOT_VERIFY, "reasons": ["grade_resolver_error"]}
            else:
                g = {"grade": EG.CANNOT_VERIFY, "reasons": ["no_model_identity"]}
            grades.append(g.get("grade"))
            comp.append({
                "model_name": mn, "model_version": mv, "source": m.get("source"),
                "horizon": label, "horizon_days": hd.get("horizon_days"), "status": hd.get("status"),
                "buy_range_low": buy.get("reasonable_buy_low"),
                "buy_range_high": buy.get("reasonable_buy_high"),
                "max_acceptable_buy_price": buy.get("max_acceptable_buy_price"),
                "preferred_entry_price": buy.get("preferred_entry_price"),
                "legal_price_limit_low": buy.get("legal_price_limit_low"),
                "legal_price_limit_high": buy.get("legal_price_limit_high"),
                "expected_sell_price": sell.get("preferred_sell_price"),
                "take_profit_1": sell.get("take_profit_1"),
                "take_profit_2": sell.get("take_profit_2"),
                "stop_loss_price": sell.get("stop_loss_price"),
                "breakeven_sell_price": sell.get("breakeven_sell_price"),
                "net_return": buy.get("net_return"),
                "net_rr": buy.get("net_rr"),
                "loss_amt": buy.get("loss_amt"),
                "potential_loss_rate": _plrate(buy.get("loss_amt"), capital),
                "actual_performance": perf,
                "verification_grade": g.get("grade"),
                "grade_reasons": g.get("reasons"),
            })
        m["verification_grade"] = EG.strongest_grade(grades)
        models_out.append(m)

    adopted = overview.get("adopted_model") or None
    best_h = overview.get("estimated_best_horizon")
    if overview.get("decision_basis") == "none" or not adopted or not best_h:
        og = {"grade": EG.CANNOT_VERIFY,
              "reasons": ["no_adopted_model" if overview.get("decision_basis") == "none"
                          else "no_selected_horizon"]}
    else:
        try:
            og = resolver(symbol, best_h, adopted.get("model_name"), adopted.get("model_version"))
        except Exception:
            og = {"grade": EG.CANNOT_VERIFY, "reasons": ["grade_resolver_error"]}

    payload["models"] = models_out
    payload["model_horizon_comparison"] = comp
    payload["verification_grade"] = og.get("grade")
    payload["verification_grade_detail"] = {
        "grade": og.get("grade"), "reasons": og.get("reasons"),
        "adopted_model": adopted, "horizon": best_h,
        "oos_status": (rel.get("status") if isinstance(rel, dict) else None),
        "note": "VERIFIED_OOS 仅在真实前向 OOS 合格样本≥阈值且校准验证通过时出现；"
                "当前真实 OOS 样本为 0 时只可能是 UNCALIBRATED_NOMINAL / CANNOT_VERIFY。",
    }
    return payload
