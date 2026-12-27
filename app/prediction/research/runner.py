"""Increment 16 — 研究编排 + 汇总报告（RESEARCH / HISTORICAL_REPLAY）。

对一个股票池 × 若干 horizon × (statistical_mc / naive / buy_and_hold) × 资金情景，
严格 walk-forward 生成预测、评估准确性、模拟真实成交、聚合净收益，输出可复现报告并隔离入库。
"""
from __future__ import annotations

import hashlib
import time
from collections import defaultdict

from .. import trading_rules
from . import core, execution, store


def _snapshot_id(snap_parts: list[str]) -> str:
    return "snap_" + hashlib.sha256("|".join(sorted(snap_parts)).encode()).hexdigest()[:16]


def run_research(codes, horizons=core.HORIZONS, mc_sims: int = 800, pred_n_dates: int = 120,
                 cash_scenarios=(10000, 30000, 50000), min_train: int | None = None,
                 write_db: bool = True, db_path: str | None = None, progress=None) -> dict:
    run_id = core.new_run_id()
    cfg = execution.default_cfg()
    all_samples: list[dict] = []
    trades_by_key = defaultdict(list)
    rej_by_key = defaultdict(lambda: defaultdict(int))
    dq = {}; skipped = []; algo_versions = set(); snap_parts = []

    for code in codes:
        df, q = core.load_history(code)
        ok = df is not None and getattr(q, "ok", False)
        dq[code] = {"ok": ok, "n": getattr(q, "n_days", None), "source": getattr(q, "source", None),
                    "adjust": getattr(q, "adjust", None),
                    "range": [getattr(q, "date_min", None), getattr(q, "date_max", None)],
                    "reason": getattr(q, "reason", None)}
        if not ok:
            skipped.append({"code": code, "reason": getattr(q, "reason", "?")})
            continue
        d = df.reset_index(drop=True)
        n = len(d)
        pred_start = max(0, n - 1 - int(pred_n_dates))
        samples = core.generate_samples(d, code, run_id, horizons=horizons,
                                        models=("statistical_mc", "naive"), mc_sims=mc_sims,
                                        min_train=min_train, pred_start=pred_start)
        all_samples.extend(samples)
        dmap = {str(d["date"].iloc[i])[:10]: i for i in range(n)}
        snap_parts.append(f"{code}:{str(d['date'].iloc[0])[:10]}~{str(d['date'].iloc[-1])[:10]}:{n}")
        for s in samples:
            if s.get("algorithm_version"):
                algo_versions.add(s["algorithm_version"])
            if not s.get("pred_targets"):
                continue
            t = dmap.get(s["prediction_date"])
            if t is None:
                continue
            rule = trading_rules.get_rule(code, trade_date=s["prediction_date"], reference_price=s["current_close"])
            if s["model"] == "statistical_mc":
                kinds = [("statistical_mc", True, True), ("buy_and_hold", False, False)]
            else:
                kinds = [("naive", True, True)]
            for kind, ef, uts in kinds:
                for cash in cash_scenarios:
                    tr = execution.simulate_trade(d, t, s["horizon"], s["pred_targets"], s["current_close"],
                                                  rule, cfg, cash, entry_filter=ef, use_tpsl=uts)
                    tr.update({"sample_id": s["sample_id"], "code": code, "model": s["model"],
                               "strategy": kind, "horizon": s["horizon"],
                               "prediction_date": s["prediction_date"],
                               "algorithm_version": s.get("algorithm_version"),
                               "cash_scenario": cash, "tags": s["tags"]})
                    key = (kind, s["horizon"], cash)
                    trades_by_key[key].append(tr)
                    if tr["status"] != "FILLED":
                        rej_by_key[key][tr.get("reason", "?")] += 1
        if progress:
            try:
                progress(code, n, len(samples))
            except Exception:
                pass

    accuracy = core.evaluate_accuracy(all_samples)
    strategies = {}
    for key, lst in trades_by_key.items():
        kind, h, cash = key
        strategies[f"{kind}|T+{h}|cash={int(cash)}"] = execution.aggregate_trades(lst, dict(rej_by_key[key]), cash)

    report = {
        "run_id": run_id, "created_at": time.time(),
        "schema_version": core.RESEARCH_SCHEMA_VERSION, "strategy_version": execution.STRATEGY_VERSION,
        "cost_version": cfg.version, "algorithm_versions": sorted(a for a in algo_versions if a),
        "data_snapshot_id": _snapshot_id(snap_parts),
        "universe": list(codes), "horizons": list(horizons),
        "models": ["statistical_mc", "naive", "buy_and_hold"],
        "mc_sims": mc_sims, "pred_n_dates": pred_n_dates, "cash_scenarios": list(cash_scenarios),
        "data_quality": dq, "skipped": skipped, "n_samples": len(all_samples),
        "accuracy": accuracy, "strategies": strategies,
        "isolation": {"tags": [core.RESEARCH_TAG, core.HISTORICAL_REPLAY_TAG],
                      "writes_production": False, "strict_production": False,
                      "oos_eligible": False, "note": "研究样本，禁止计入正式 OOS/ELIGIBLE/STRICT_PRODUCTION"},
    }
    report["summary"] = build_summary(report)

    if write_db:
        con = store.connect(db_path)
        filled = []
        for lst in trades_by_key.values():
            filled.extend([t for t in lst if t["status"] == "FILLED"])
        meta = {k: report[k] for k in ("run_id", "schema_version", "strategy_version", "algorithm_versions",
                                       "data_snapshot_id", "cost_version", "universe", "horizons", "models",
                                       "mc_sims", "summary")}
        meta["status"] = "done"
        store.save_run(con, meta, filled)
        con.close()
    return report


def build_summary(report: dict) -> dict:
    """Report each horizon separately; never manufacture a verified best-horizon rank.

    This is historical research, not forward OOS.  A composite of direction accuracy,
    coverage and net return is not evidence that one holding period is best for trading.
    """
    acc = report["accuracy"]
    strat = report["strategies"]
    horizons = report["horizons"]
    out = {"mc_vs_naive": {}, "strategy_net": {}, "horizon_metrics": {},
           "best_horizon": {}, "data_sufficiency": {}}

    for h in horizons:
        mc = acc.get(f"statistical_mc|T+{h}", {})
        nv = acc.get(f"naive|T+{h}", {})
        mc_mae = (mc.get("close") or {}).get("mae")
        nv_mae = (nv.get("close") or {}).get("mae")
        mc_dir = mc.get("direction_accuracy")
        nv_dir = nv.get("direction_accuracy")
        mc_cov = mc.get("coverage80")
        nv_cov = nv.get("coverage80")
        out["mc_vs_naive"][f"T+{h}"] = {
            "mc_close_mae": mc_mae, "naive_close_mae": nv_mae,
            "mc_lower_mae": (mc_mae is not None and nv_mae is not None and mc_mae < nv_mae),
            "mc_direction": mc_dir, "naive_direction": nv_dir,
            "mc_better_direction": (mc_dir is not None and nv_dir is not None and mc_dir > nv_dir),
            "mc_coverage80": mc_cov, "naive_coverage80": nv_cov,
        }

        for kind in ("statistical_mc", "naive", "buy_and_hold"):
            a = strat.get(f"{kind}|T+{h}|cash=30000", {})
            out["strategy_net"][f"{kind}|T+{h}"] = {
                "n_trades": a.get("n_trades"), "win_rate": a.get("win_rate"),
                "avg_net_return": a.get("avg_net_return"),
                "profit_factor": a.get("profit_factor"),
                "sum_net_return": a.get("sum_net_return"),
                "positive": (a.get("sum_net_return") is not None and a.get("sum_net_return") > 0),
            }

        a = strat.get(f"statistical_mc|T+{h}|cash=30000", {})
        n_samples = int(mc.get("n") or 0)
        n_trades = int(a.get("n_trades") or 0)
        sufficient = n_samples >= 3000 and n_trades > 0
        close = mc.get("close") or {}
        high = mc.get("high") or {}
        low = mc.get("low") or {}
        metric = {
            "status": "DESCRIPTIVE_ONLY" if sufficient else "INSUFFICIENT",
            "reason": (None if sufficient else "samples_or_filled_trades_insufficient"),
            "sample_count": n_samples,
            "min_samples_for_research_sufficiency": 3000,
            "filled_trade_count": n_trades,
            "mae": close.get("mae"), "rmse": close.get("rmse"),
            "close_mae": close.get("mae"), "close_rmse": close.get("rmse"),
            "high_mae": high.get("mae"), "high_rmse": high.get("rmse"),
            "low_mae": low.get("mae"), "low_rmse": low.get("rmse"),
            "direction_accuracy": mc.get("direction_accuracy"),
            "coverage80": mc.get("coverage80"),
            "pinball_loss": mc.get("pinball_mean"),
            "fill_rate": a.get("fill_rate"), "unfilled_rate": a.get("unfilled_rate"),
            "unfilled_count": a.get("unfilled_count"),
            "avg_net_return": a.get("avg_net_return"),
            "sum_net_return": a.get("sum_net_return"),
            "net_return_p10": a.get("net_return_p10"),
            "net_return_p50": a.get("net_return_p50"),
            "net_return_p90": a.get("net_return_p90"),
            "net_pnl_p10": a.get("net_pnl_p10"),
            "net_pnl_p50": a.get("net_pnl_p50"),
            "net_pnl_p90": a.get("net_pnl_p90"),
            "win_rate": a.get("win_rate"), "profit_factor": a.get("profit_factor"),
            "max_drawdown": a.get("max_drawdown"),
            "evidence_track": "RESEARCH_HISTORICAL_REPLAY",
            "formal_forward_oos": False,
        }
        out["horizon_metrics"][f"T+{h}"] = metric
        # Backward-compatible descriptive entry; deliberately no composite score/rank.
        out["best_horizon"][f"T+{h}"] = {
            "status": metric["status"], "sample_count": n_samples,
            "filled_trade_count": n_trades, "net_return_p50": metric["net_return_p50"],
            "rank_eligible": False,
        }

    metrics = list(out["horizon_metrics"].values())
    all_sufficient = bool(metrics) and all(m["status"] != "INSUFFICIENT" for m in metrics)
    out["best_horizon"].update({
        "_selected": None,
        "selected": None,
        "ranking": [],
        "status": "NOT_RANKED_HISTORICAL_REPLAY" if all_sufficient else "INSUFFICIENT",
        "reason": ("综合分未经验证，历史回放不得产生最佳周期结论；请查看 horizon_metrics 的分项指标。"
                   if all_sufficient else "样本或成交不足，不产生最佳周期排名。"),
    })

    n_samples = report["n_samples"]
    n_stocks = sum(1 for v in report["data_quality"].values() if v.get("ok"))
    out["data_sufficiency"] = {
        "n_stocks_ok": n_stocks, "n_stocks_total": len(report["universe"]),
        "n_samples": n_samples, "horizons": list(horizons), "mc_sims": report["mc_sims"],
        "verdict": ("INSUFFICIENT_FOR_REAL_TRADING" if n_samples < 3000 else "LIMITED_PRELIMINARY"),
        "formal_forward_oos": False,
        "note": "本研究为历史回放(RESEARCH/HISTORICAL_REPLAY)，不是前向 OOS；只作初步统计验证，"
                "不足以直接支持真实交易决策或最佳周期排名。",
    }
    return out
