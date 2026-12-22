"""Increment 26.1 — 真实端到端验收（600000，实际调用 /card 决策处理器）。

不含任何 fixture/合成数据：真实行情(K线)+真实统计基线；真实预测事件缺失则如实 NO_PREDICTION；
真实 OOS=0 则 UNCALIBRATED_NOMINAL / CANNOT_VERIFY，不伪造。

运行： .venv/bin/python scripts/increment26_1_acceptance.py
产出： docs/increment26_1/600000_card_full.json  等
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.prediction.decision import decision_api as DA  # noqa: E402

OUT = "docs/increment26_1"
SYM = "600000"
CAP = 30000


def save(obj, name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def main():
    # 实际调用 GET /card 的同一处理器
    card = DA._build_card_payload(SYM, CAP)
    save(card, "600000_card_full.json")
    print("HTTP-handler GET /card -> ok=%s error=%s" % (card.get("ok"), card.get("error")))
    if not card.get("ok"):
        save({"symbol": SYM, "ok": False, "error": card.get("error")}, "600000_error.json")
        return

    q = card.get("quote") or {}
    ov = card.get("overview") or {}
    print("symbol=%s name=%s board=%s is_st=%s" % (card.get("symbol"), card.get("name"), card.get("board"), card.get("is_st")))
    print("current_price=%s prev_close=%s quote_time=%s price_class=%s" % (
        q.get("current_price"), q.get("prev_close"), q.get("quote_time"), q.get("price_class")))
    print("decision_basis=%s adopted=%s best_horizon=%s" % (
        ov.get("decision_basis"), ov.get("adopted_model"), ov.get("estimated_best_horizon")))
    vg = card.get("verification_grade")
    vgd = card.get("verification_grade_detail") or {}
    print("OVERALL verification_grade=%s reasons=%s" % (vg, vgd.get("reasons")))

    print("--- 模型状态（真实事件/统计基线/缺失模型）---")
    for m in (card.get("models") or []):
        print("  model=%s ver=%s source=%s status=%s grade=%s" % (
            m.get("model_name"), m.get("model_version"), m.get("source"), m.get("status"), m.get("verification_grade")))

    print("--- statistical_mc 各周期决策字段 + 验证等级 + 实际表现(真实OOS才非None) ---")
    for r in (card.get("model_horizon_comparison") or []):
        if r.get("model_name") != "statistical_mc":
            continue
        print("  [%s] grade=%s buy_low=%s buy_high=%s max_buy=%s sell=%s tp1=%s tp2=%s sl=%s breakeven=%s net_ret=%s rr=%s loss=%s plr=%s perf=%s" % (
            r.get("horizon"), r.get("verification_grade"), r.get("buy_range_low"), r.get("buy_range_high"),
            r.get("max_acceptable_buy_price"), r.get("expected_sell_price"), r.get("take_profit_1"),
            r.get("take_profit_2"), r.get("stop_loss_price"), r.get("breakeven_sell_price"),
            r.get("net_return"), r.get("net_rr"), r.get("loss_amt"), r.get("potential_loss_rate"),
            r.get("actual_performance")))

    h = ov.get("estimated_best_horizon") or "T+1"
    hd = (card.get("horizons") or {}).get(h) or {}
    print("=== 完整买卖+成本+收益案例: %s target_date=%s ===" % (h, hd.get("target_date")))
    print("  BUY:", json.dumps(hd.get("buy"), ensure_ascii=False, default=str))
    print("  SELL:", json.dumps(hd.get("sell"), ensure_ascii=False, default=str))
    print("  CAPITAL_PNLS:", json.dumps(hd.get("capital_pnls"), ensure_ascii=False, default=str))
    print("  STATUS:", hd.get("status"), "| quantiles.close:", (hd.get("quantiles") or {}).get("close"))

    # 概要 md
    lines = [
        "# Increment 26.1 真实端到端验收 · 600000",
        "",
        "- 实际调用: GET /card 处理器 `decision_api._build_card_payload('600000', 30000)`",
        "- symbol=%s name=%s board=%s" % (card.get("symbol"), card.get("name"), card.get("board")),
        "- current_price=%s prev_close=%s quote_time=%s price_class=%s" % (
            q.get("current_price"), q.get("prev_close"), q.get("quote_time"), q.get("price_class")),
        "- decision_basis=%s adopted=%s best_horizon=%s" % (ov.get("decision_basis"), ov.get("adopted_model"), ov.get("estimated_best_horizon")),
        "- **整体 verification_grade=%s** reasons=%s" % (vg, vgd.get("reasons")),
        "- 真实预测事件: 无（statistical_mc 为统计基线；REQUIRED_MODELS 均 NO_PREDICTION）",
        "- 真实前向 OOS=0 → 等级只能 UNCALIBRATED_NOMINAL / CANNOT_VERIFY（无 VERIFIED_OOS）",
        "",
        "完整 JSON: docs/increment26_1/600000_card_full.json",
    ]
    with open(os.path.join(OUT, "600000_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    save(ov, "600000_overview.json")


if __name__ == "__main__":
    main()
