#!/usr/bin/env python3
"""Increment 17 — 真实历史数据上 LightGBM vs statistical_mc vs Naive 的受控 Walk-forward 研究。

运行（项目根目录）：
    .venv/bin/python scripts/run_increment17_lightgbm_study.py

产出：
    docs/increment17/lightgbm_walkforward_report.json
    docs/increment17/lightgbm_walkforward_report.md

隔离：全部样本打 RESEARCH/HISTORICAL_REPLAY；不写正式 predictions/actuals/oos/events；
LightGBM 为研究 artifact（artifact_id 指纹），不冒充 production artifact。
诚实：结果如实呈现，不择优、不删样本；小样本/幸存者偏差/降规模均在报告中标注。
"""
from __future__ import annotations

import json
import os
import time
import traceback

import numpy as np

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.prediction.research import core, metrics_v2, lgbm_research as L


def _jdefault(o):
    try:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except Exception:
        pass
    return str(o)

# 股票池（跨主板/创业板/科创板；均为当前仍上市 → Survivorship Bias）
UNIVERSE = ["600000", "600519", "000001", "601318", "600036", "000002", "300750", "002415"]
HORIZONS = (1, 3, 5)
MC_SIMS = 120
PRED_N_DATES = 40
REFIT_INTERVAL = 12
N_ESTIMATORS = 60
OUT_DIR = os.path.join("docs", "increment17")


def _range_for(n):
    pred_start = max(250, n - 1 - PRED_N_DATES)
    pred_end = n - 1 - max(HORIZONS)  # 保证所有周期标签成熟且评价样本集合一致
    return pred_start, pred_end


def run():
    run_id = core.new_run_id()
    t0 = time.time()
    all_samples = []
    per_code = {}
    skipped = []

    for code in UNIVERSE:
        try:
            df, q = core.load_history(code)
            if df is None or not getattr(q, "ok", False):
                skipped.append({"code": code, "reason": "qfq_unavailable:%s" % getattr(q, "reason", "?")[:80]})
                per_code[code] = {"qfq_ok": False, "reason": getattr(q, "reason", None)}
                continue
            d = df.reset_index(drop=True)
            n = len(d)
            if n < 300:
                skipped.append({"code": code, "reason": "insufficient_history:%d" % n})
                per_code[code] = {"qfq_ok": True, "rows": n, "reason": "insufficient_history"}
                continue
            ps, pe = _range_for(n)
            base = core.generate_samples(d, code, run_id, horizons=HORIZONS,
                                         models=("statistical_mc", "naive"), mc_sims=MC_SIMS,
                                         pred_start=ps, pred_end=pe)
            lgb = L.generate_lightgbm_samples(d, code, run_id, horizons=HORIZONS,
                                              pred_start=ps, pred_end=pe,
                                              refit_interval=REFIT_INTERVAL, min_train=120,
                                              n_estimators=N_ESTIMATORS)
            all_samples.extend(base)
            all_samples.extend(lgb)
            per_code[code] = {
                "qfq_ok": True, "rows": n, "source": getattr(q, "source", None),
                "date_min": str(d["date"].iloc[0])[:10], "date_max": str(d["date"].iloc[-1])[:10],
                "pred_range": [ps, pe],
                "n_statistical_mc": sum(1 for s in base if s["model"] == "statistical_mc" and s.get("pred_targets")),
                "n_naive": sum(1 for s in base if s["model"] == "naive" and s.get("pred_targets")),
                "n_lightgbm": sum(1 for s in lgb if s.get("pred_targets")),
            }
            print(f"[ok] {code}: rows={n} mc={per_code[code]['n_statistical_mc']} "
                  f"naive={per_code[code]['n_naive']} lgbm={per_code[code]['n_lightgbm']}", flush=True)
        except Exception as e:  # noqa
            skipped.append({"code": code, "reason": "error:%s:%s" % (type(e).__name__, str(e)[:120])})
            per_code[code] = {"qfq_ok": False, "reason": "error:%s" % type(e).__name__}
            print(f"[ERR] {code}: {type(e).__name__}: {e}", flush=True)

    acc2 = metrics_v2.evaluate_accuracy_v2(all_samples)
    acc1 = core.evaluate_accuracy(all_samples)

    report = _build_report(run_id, all_samples, per_code, skipped, acc1, acc2, t0)
    _write_outputs(report)
    _print_summary(report)
    return report


MODELS = ("statistical_mc", "naive", "lightgbm")


def _g(d, k):
    return d.get(k) if isinstance(d, dict) else None


def _build_report(run_id, samples, per_code, skipped, acc1, acc2, t0):
    loaded = [c for c, v in per_code.items() if v.get("qfq_ok") and v.get("rows", 0) >= 300]
    model_sample_counts = {m: sum(1 for s in samples if s["model"] == m and s.get("pred_targets")) for m in MODELS}

    # 准确性/区间表（股票等权口径）
    accuracy = {}
    for m in MODELS:
        for h in HORIZONS:
            k = f"{m}|T+{h}"
            e = acc2.get(k, {})
            accuracy[k] = {
                "n": e.get("n"), "n_stocks": e.get("n_stocks"),
                "ew_mae": e.get("stock_equal_weight_mae"),
                "ew_nmae": e.get("stock_equal_weight_nmae"),
                "ew_mape": e.get("stock_equal_weight_mape"),
                "ew_ret_mae": e.get("stock_equal_weight_ret_mae"),
                "ew_direction": e.get("stock_equal_weight_direction"),
                "ew_cov80": e.get("stock_equal_weight_coverage80"),
                "ew_cov50": e.get("stock_equal_weight_coverage50"),
                "ew_width80": e.get("stock_equal_weight_width80"),
                "ew_relwidth80": e.get("stock_equal_weight_relwidth80"),
                "ew_pinball": e.get("stock_equal_weight_pinball"),
            }

    # 路径极值（core.evaluate_accuracy 的 path 段）
    path = {}
    for m in MODELS:
        for h in HORIZONS:
            e = acc1.get(f"{m}|T+{h}", {})
            p = e.get("path") if isinstance(e, dict) else None
            path[f"{m}|T+{h}"] = p if p else {"status": "no_path"}

    # 逐周期对比裁定
    verdict = {}
    for h in HORIZONS:
        mc = accuracy.get(f"statistical_mc|T+{h}", {})
        nv = accuracy.get(f"naive|T+{h}", {})
        lg = accuracy.get(f"lightgbm|T+{h}", {})

        def cmp(a, b, lower=True):
            if a is None or b is None:
                return None
            return (a < b) if lower else (a > b)

        verdict[f"T+{h}"] = {
            "lgbm_mae": lg.get("ew_mae"), "mc_mae": mc.get("ew_mae"), "naive_mae": nv.get("ew_mae"),
            "lgbm_beats_mc_mae": cmp(lg.get("ew_mae"), mc.get("ew_mae")),
            "lgbm_beats_naive_mae": cmp(lg.get("ew_mae"), nv.get("ew_mae")),
            "lgbm_pinball": lg.get("ew_pinball"), "mc_pinball": mc.get("ew_pinball"), "naive_pinball": nv.get("ew_pinball"),
            "lgbm_beats_mc_pinball": cmp(lg.get("ew_pinball"), mc.get("ew_pinball")),
            "lgbm_cov80": lg.get("ew_cov80"), "mc_cov80": mc.get("ew_cov80"),
            "lgbm_cov80_gap_to_08": (abs(lg["ew_cov80"] - 0.8) if lg.get("ew_cov80") is not None else None),
            "mc_cov80_gap_to_08": (abs(mc["ew_cov80"] - 0.8) if mc.get("ew_cov80") is not None else None),
            "lgbm_dir": lg.get("ew_direction"), "mc_dir": mc.get("ew_direction"), "naive_dir": nv.get("ew_direction"),
        }

    # 结论（诚实回答 §八 六问）
    any_beats_mc_mae = any(verdict[f"T+{h}"]["lgbm_beats_mc_mae"] for h in HORIZONS)
    any_beats_naive_mae = any(verdict[f"T+{h}"]["lgbm_beats_naive_mae"] for h in HORIZONS)
    any_beats_mc_pinball = any(verdict[f"T+{h}"]["lgbm_beats_mc_pinball"] for h in HORIZONS)
    # 最佳周期（按 lgbm nmae 最小）
    nn = {h: accuracy.get(f"lightgbm|T+{h}", {}).get("ew_nmae") for h in HORIZONS}
    best_h = min((h for h in HORIZONS if nn[h] is not None), key=lambda h: nn[h]) if any(v is not None for v in nn.values()) else None

    conclusions = {
        "n_stocks_loaded": len(loaded),
        "n_stocks_skipped": len(skipped),
        "lgbm_point_beats_mc_any_horizon": any_beats_mc_mae,
        "lgbm_point_beats_naive_any_horizon": any_beats_naive_mae,
        "lgbm_interval_pinball_beats_mc_any_horizon": any_beats_mc_pinball,
        "lgbm_best_horizon_by_nmae": best_h,
        "xgboost_recommended": bool(any_beats_mc_mae and any_beats_naive_mae),
        "overfitting_signals": "walk-forward 均为样本外；无随机打乱、无测试集调参。样本/股票数有限，结论仅供初步判断；不宜据此宣称统计显著。",
        "note": ("本轮为降规模真实数据受控对比（股票池 %d 只、预测日约 %d、周期 T+1/3/5）。"
                 "当前股票池均为仍上市股票 → 存在 Survivorship Bias，不代表完整 A 股历史。"
                 % (len(loaded), PRED_N_DATES)),
    }

    return {
        "run_id": run_id,
        "created_at": time.time(),
        "elapsed_sec": round(time.time() - t0, 1),
        "schema": L.SCHEMA, "strategy_version": L.STRATEGY_VERSION,
        "algorithm_version": L.ALGORITHM_VERSION,
        "config": {"universe": UNIVERSE, "horizons": list(HORIZONS), "mc_sims": MC_SIMS,
                   "pred_n_dates": PRED_N_DATES, "refit_interval": REFIT_INTERVAL,
                   "n_estimators": N_ESTIMATORS},
        "isolation": {"tags": [core.RESEARCH_TAG, core.HISTORICAL_REPLAY_TAG],
                      "writes_production": False, "oos_eligible": False,
                      "note": "研究样本，禁止计入正式 OOS/ELIGIBLE/STRICT_PRODUCTION"},
        "data_coverage": {
            "universe_n": len(UNIVERSE), "loaded_n": len(loaded), "skipped_n": len(skipped),
            "per_code": per_code, "skipped": skipped,
            "model_sample_counts": model_sample_counts,
            "total_samples": sum(model_sample_counts.values()),
        },
        "accuracy_stock_equal_weight": accuracy,
        "path_extremes": path,
        "verdict_by_horizon": verdict,
        "conclusions": conclusions,
        "acc_v2_raw": acc2,
    }


def _write_outputs(report):
    os.makedirs(OUT_DIR, exist_ok=True)
    jp = os.path.join(OUT_DIR, "lightgbm_walkforward_report.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=_jdefault)

    md = _render_md(report)
    mp = os.path.join(OUT_DIR, "lightgbm_walkforward_report.md")
    with open(mp, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[written] {jp}\n[written] {mp}", flush=True)


def _f(v, nd=5):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))


def _render_md(r):
    c = r["conclusions"]; dc = r["data_coverage"]; acc = r["accuracy_stock_equal_weight"]
    L_ = []
    L_.append("# Increment 17 · LightGBM 受控 Walk-forward 研究报告\n")
    L_.append(f"- run_id: `{r['run_id']}`  ·  strategy_version: `{r['strategy_version']}`  ·  algorithm: `{r['algorithm_version']}`")
    L_.append(f"- 耗时: {r['elapsed_sec']}s  ·  配置: {json.dumps(r['config'], ensure_ascii=False)}")
    L_.append(f"- 隔离: {json.dumps(r['isolation'], ensure_ascii=False)}\n")
    L_.append("## 1. 数据覆盖\n")
    L_.append(f"- 股票池 {dc['universe_n']} 只，成功加载 {dc['loaded_n']} 只，跳过 {dc['skipped_n']} 只。")
    L_.append(f"- 样本数（各模型，股票等权前总量）: {json.dumps(dc['model_sample_counts'], ensure_ascii=False)}")
    if dc["skipped"]:
        L_.append(f"- 跳过: {json.dumps(dc['skipped'], ensure_ascii=False)}")
    L_.append("- ⚠️ Survivorship Bias：股票池均为当前仍上市股票，不代表完整 A 股历史市场。\n")
    L_.append("## 2. 模型准确性对比（close 点预测，股票等权）\n")
    L_.append("| model | horizon | n | ew_MAE | ew_NMAE | ew_MAPE | ew_ret_MAE | ew_dir |")
    L_.append("|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        for h in HORIZONS:
            e = acc.get(f"{m}|T+{h}", {})
            L_.append(f"| {m} | T+{h} | {_f(e.get('n'),0)} | {_f(e.get('ew_mae'),4)} | {_f(e.get('ew_nmae'),5)} | "
                      f"{_f(e.get('ew_mape'),5)} | {_f(e.get('ew_ret_mae'),5)} | {_f(e.get('ew_direction'),4)} |")
    L_.append("\n## 3. 区间质量对比（close，股票等权）\n")
    L_.append("| model | horizon | cov80 | cov50 | width80 | relwidth80 | pinball |")
    L_.append("|---|---|---|---|---|---|---|")
    for m in MODELS:
        for h in HORIZONS:
            e = acc.get(f"{m}|T+{h}", {})
            L_.append(f"| {m} | T+{h} | {_f(e.get('ew_cov80'),4)} | {_f(e.get('ew_cov50'),4)} | "
                      f"{_f(e.get('ew_width80'),4)} | {_f(e.get('ew_relwidth80'),5)} | {_f(e.get('ew_pinball'),5)} |")
    L_.append("\n> ⚠️ 覆盖率更高不必然更好：须同时看区间宽度与 Pinball Loss。\n")
    L_.append("## 4. 路径极值（持有期最高/最低，core.evaluate_accuracy）\n")
    L_.append("| model | horizon | pred_mfe | actual_mfe | mfe_bias | pred_mae | actual_mae | mae_bias |")
    L_.append("|---|---|---|---|---|---|---|---|")
    for m in ("statistical_mc", "lightgbm"):
        for h in HORIZONS:
            p = r["path_extremes"].get(f"{m}|T+{h}", {})
            L_.append(f"| {m} | T+{h} | {_f(p.get('pred_mfe_mean'),4)} | {_f(p.get('actual_mfe_mean'),4)} | "
                      f"{_f(p.get('mfe_bias'),4)} | {_f(p.get('pred_mae_mean'),4)} | {_f(p.get('actual_mae_mean'),4)} | {_f(p.get('mae_bias'),4)} |")
    L_.append("\n## 5. 逐周期裁定（LightGBM vs statistical_mc vs Naive）\n")
    for h in HORIZONS:
        v = r["verdict_by_horizon"][f"T+{h}"]
        L_.append(f"- **T+{h}**: MAE — lgbm {_f(v.get('lgbm_mae'),4)} / mc {_f(v.get('mc_mae'),4)} / naive {_f(v.get('naive_mae'),4)}"
                  f" → lgbm<mc: {v.get('lgbm_beats_mc_mae')}, lgbm<naive: {v.get('lgbm_beats_naive_mae')};"
                  f" pinball lgbm {_f(v.get('lgbm_pinball'),5)} vs mc {_f(v.get('mc_pinball'),5)} (lgbm<mc: {v.get('lgbm_beats_mc_pinball')});"
                  f" cov80 lgbm {_f(v.get('lgbm_cov80'),4)} / mc {_f(v.get('mc_cov80'),4)};"
                  f" dir lgbm {_f(v.get('lgbm_dir'),4)} / mc {_f(v.get('mc_dir'),4)} / naive {_f(v.get('naive_dir'),4)}")
    L_.append("\n## 6. 结论（诚实回答 §八）\n")
    L_.append(f"- LightGBM 点预测是否优于 statistical_mc（任一周期）: **{c['lgbm_point_beats_mc_any_horizon']}**")
    L_.append(f"- LightGBM 点预测是否优于 Naive（任一周期）: **{c['lgbm_point_beats_naive_any_horizon']}**")
    L_.append(f"- LightGBM 区间是否更有参考价值（pinball 优于 statistical_mc 任一周期）: **{c['lgbm_interval_pinball_beats_mc_any_horizon']}**")
    L_.append(f"- 表现较好的周期（按 NMAE 最小）: **T+{c['lgbm_best_horizon_by_nmae']}**")
    L_.append(f"- 过拟合迹象: {c['overfitting_signals']}")
    L_.append(f"- 是否建议继续接入 XGBoost: **{'是' if c['xgboost_recommended'] else '否'}**（需 LightGBM 至少在点预测上同时优于 statistical_mc 与 Naive）")
    L_.append(f"- 说明: {c['note']}")
    L_.append("\n> 本报告由真实历史数据（qfq via tencent）Walk-forward 生成；区间为名义 P10–P90，未做共形校准；"
              "路径极值 P50 不等于止盈/止损成交概率，未据此强行套用路径止盈止损交易策略。")
    return "\n".join(L_) + "\n"


def _print_summary(r):
    print("\n==== Increment17 LightGBM Walk-forward 摘要 ====")
    print("loaded stocks:", r["conclusions"]["n_stocks_loaded"], "skipped:", r["conclusions"]["n_stocks_skipped"])
    print("sample counts:", r["data_coverage"]["model_sample_counts"])
    for h in HORIZONS:
        v = r["verdict_by_horizon"][f"T+{h}"]
        print(f"T+{h}: lgbm_mae={v['lgbm_mae']} mc_mae={v['mc_mae']} naive_mae={v['naive_mae']} "
              f"| lgbm<mc={v['lgbm_beats_mc_mae']} lgbm<naive={v['lgbm_beats_naive_mae']} "
              f"| pinball lgbm={v['lgbm_pinball']} mc={v['mc_pinball']}")
    print("conclusions:", json.dumps(r["conclusions"], ensure_ascii=False))


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        raise
