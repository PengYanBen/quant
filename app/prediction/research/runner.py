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
    """从 accuracy / strategies 生成对四个关键问题的诚实回答所需数据。"""
    acc = report["accuracy"]; strat = report["strategies"]
    horizons = report["horizons"]
    out = {"mc_vs_naive": {}, "strategy_net": {}, "best_horizon": {}, "data_sufficiency": {}}

    # Q1: statistical_mc 是否比 naive 更有预测价值（准确性）
    for h in horizons:
        mc = acc.get(f"statistical_mc|T+{h}", {}); nv = acc.get(f"naive|T+{h}", {})
        mc_mae = (mc.get("close") or {}).get("mae"); nv_mae = (nv.get("close") or {}).get("mae")
        mc_dir = mc.get("direction_accuracy"); nv_dir = nv.get("direction_accuracy")
        mc_cov = mc.get("coverage80"); nv_cov = nv.get("coverage80")
        better_mae = (mc_mae is not None and nv_mae is not None and mc_mae < nv_mae)
        better_dir = (mc_dir is not None and nv_dir is not None and mc_dir > nv_dir)
        out["mc_vs_naive"][f"T+{h}"] = {
            "mc_close_mae": mc_mae, "naive_close_mae": nv_mae, "mc_lower_mae": better_mae,
            "mc_direction": mc_dir, "naive_direction": nv_dir, "mc_better_direction": better_dir,
            "mc_coverage80": mc_cov, "naive_coverage80": nv_cov,
        }

    # Q2: 策略扣成本后是否有正收益
    for h in horizons:
        # 各策略取 cash=30000（整手代表性）；收益率与资金无关，绝对收益随资金
        for kind in ("statistical_mc", "naive", "buy_and_hold"):
            key = f"{kind}|T+{h}|cash=30000"
            a = strat.get(key, {})
            out["strategy_net"][f"{kind}|T+{h}"] = {
                "n_trades": a.get("n_trades"), "win_rate": a.get("win_rate"),
                "avg_net_return": a.get("avg_net_return"), "profit_factor": a.get("profit_factor"),
                "sum_net_return": a.get("sum_net_return"),
                "positive": (a.get("sum_net_return") is not None and a.get("sum_net_return") > 0),
            }

    # Q3: 哪个周期表现更好（按 mc 方向准确率 + 覆盖率接近 0.8 + 净收益）
    best = None; best_score = -1e9
    for h in horizons:
        a = strat.get(f"statistical_mc|T+{h}|cash=30000", {})
        mc = acc.get(f"statistical_mc|T+{h}", {})
        dir_acc = mc.get("direction_accuracy") or 0.0
        cov = mc.get("coverage80"); cov_pen = abs((cov if cov is not None else 0) - 0.8)
        nr = a.get("avg_net_return") or 0.0
        score = dir_acc + nr - cov_pen
        out["best_horizon"][f"T+{h}"] = {"direction_accuracy": dir_acc, "coverage80": cov,
                                         "avg_net_return": a.get("avg_net_return"), "score": round(score, 4)}
        if score > best_score:
            best_score = score; best = f"T+{h}"
    out["best_horizon"]["_selected"] = best

    # Q4: 数据是否足以支持真实交易结论
    n_samples = report["n_samples"]
    n_stocks = sum(1 for v in report["data_quality"].values() if v.get("ok"))
    out["data_sufficiency"] = {
        "n_stocks_ok": n_stocks, "n_stocks_total": len(report["universe"]),
        "n_samples": n_samples, "horizons": list(horizons), "mc_sims": report["mc_sims"],
        "verdict": ("INSUFFICIENT_FOR_REAL_TRADING" if n_samples < 3000 else "LIMITED_PRELIMINARY"),
        "note": "本研究为历史回放(RESEARCH/HISTORICAL_REPLAY)，样本有限、区间有限，仅作初步统计验证；"
                "不足以支持将结论直接用于真实交易决策。",
    }
    return out
