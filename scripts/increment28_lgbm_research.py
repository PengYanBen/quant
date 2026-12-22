"""Increment 28 · LightGBM RESEARCH_ONLY 研究闭环（严格时间切分、无未来泄漏）。

用途：在真实历史行情上，用与生产同源的因果特征(feature_engineering) + LightGBM 分位回归，
     对 600519 / 600000 产生 T+1/T+3/T+5 的 Close/High/Low P10..P90 研究预测，并：
       - 时间顺序切分 train/validation（不 shuffle、validation 严格在 train 之后）；
       - 计算验证集 MAE(p50) 与区间覆盖率(coverage80/50)、平均区间宽度；
       - 用全部已成熟样本训练“最终研究模型”，预测最新一行（真实行情）得到 live 预测；
       - 保存 RESEARCH_ONLY 制品（purpose=research，隔离于 production/fixture），reload 后复现预测；
       - 在 artifact_registry(DB) 以 artifact_purpose='research' 登记身份（绝非 production）。

研究隔离：不写 predictions/actuals/oos/prediction_events；不注册 production；不冒充前向 OOS。
"""
import json, os, sys, pickle, hashlib, time

sys.path.insert(0, "/root/workspace/quant")
import numpy as np
import pandas as pd

from app.prediction import data_adapter, feature_engineering as fe, config as pcfg
from app.prediction.research import lgbm_research as lg
from app.prediction.models import artifact_registry as ar
from app.prediction.models import persistence as mp

CODES = ["600519", "600000"]
HORIZONS = [1, 3, 5]
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
QK = ("p10", "p25", "p50", "p75", "p90")
MIN_TRAIN = 120
N_EST = int(getattr(pcfg, "PREDICTION_ML_N_EST", 120))
MODEL_VERSION = "lgbm_quantile_research_v1"
ALGO_VERSION = "lgbm_quantile_v1"
ART_ROOT = "/root/workspace/quant/data/prediction_models/research"
OUT_DIR = "/root/workspace/quant/data/research_increment28"

FEATURE_VERSION = mp.feature_version()


def _build(df, h):
    d = df.reset_index(drop=True)
    feats = fe.build_features(d)
    fcols = fe.feature_columns()
    yc, yh, yl = lg._horizon_labels(d, h)
    n = len(d)
    idx = [i for i in range(0, n - h)
           if np.isfinite(yc[i]) and np.isfinite(yh[i]) and np.isfinite(yl[i])]
    X = feats.iloc[idx][fcols].to_numpy(float)
    y = {"close": yc[idx], "high": yh[idx], "low": yl[idx]}
    return d, feats, fcols, idx, X, y


def _train(X, y):
    models = {}
    for tgt in ("close", "high", "low"):
        models[tgt] = {}
        for q in QUANTILES:
            m = lg._make_lgbm_quantile(q, N_EST)
            m.fit(X, y[tgt])
            models[tgt][q] = m
    return models


def _predict(models, feats, fcols, row_idx, cur_price):
    xt = feats.iloc[[row_idx]][fcols].to_numpy(float)
    pred_logret = {tgt: {q: float(models[tgt][q].predict(xt)[0]) for q in QUANTILES}
                   for tgt in ("close", "high", "low")}
    return lg._targets_from_logret(cur_price, pred_logret)


def _eval_and_live(df, code, h):
    d, feats, fcols, idx, X, y = _build(df, h)
    n_lab = len(idx)
    if n_lab < MIN_TRAIN + 20:
        return {"horizon": "T+%d" % h, "status": "BLOCKED", "reason": "insufficient_samples(%d)" % n_lab}
    split = max(MIN_TRAIN, int(n_lab * 0.8))
    tr = list(range(0, split)); va = list(range(split, n_lab))
    Xtr = X[tr]; ytr = {t: y[t][tr] for t in y}
    models_val = _train(Xtr, ytr)

    per = {t: {"ae": [], "c80": [], "c50": [], "w80": []} for t in ("close", "high", "low")}
    for k in va:
        i = idx[k]; ai = i + h; cur = float(d["close"].iloc[i])
        tg = _predict(models_val, feats, fcols, i, cur)
        act = {"close": float(d["close"].iloc[ai]), "high": float(d["high"].iloc[ai]),
               "low": float(d["low"].iloc[ai])}
        for t in ("close", "high", "low"):
            per[t]["ae"].append(abs(tg[t]["p50"] - act[t]))
            per[t]["c80"].append(1.0 if tg[t]["p10"] <= act[t] <= tg[t]["p90"] else 0.0)
            per[t]["c50"].append(1.0 if tg[t]["p25"] <= act[t] <= tg[t]["p75"] else 0.0)
            per[t]["w80"].append(tg[t]["p90"] - tg[t]["p10"])

    val_metrics = {}
    for t in ("close", "high", "low"):
        val_metrics[t] = {
            "mae_p50": round(float(np.mean(per[t]["ae"])), 4),
            "coverage80": round(float(np.mean(per[t]["c80"])), 4),
            "coverage50": round(float(np.mean(per[t]["c50"])), 4),
            "avg_width80": round(float(np.mean(per[t]["w80"])), 3),
            "n_valid": len(per[t]["ae"]),
        }

    # 最终研究模型：用全部已成熟样本训练，预测最新一行（真实行情）
    models_final = _train(X, y)
    n = len(d)
    cur_live = float(d["close"].iloc[n - 1])
    live_tg = _predict(models_final, feats, fcols, n - 1, cur_live)

    train_range = [str(d["date"].iloc[idx[0]])[:10], str(d["date"].iloc[idx[-1]])[:10]]
    val_range = [str(d["date"].iloc[idx[va[0]]])[:10], str(d["date"].iloc[idx[va[-1]]])[:10]]

    # 区间合理性检查（交叉/异常宽度）
    flags = []
    for t in ("close", "high", "low"):
        q = live_tg[t]
        if not (q["p10"] <= q["p50"] <= q["p90"]):
            flags.append("%s_quantile_cross" % t)
        if q["p90"] <= 0:
            flags.append("%s_nonpositive" % t)
    if not (live_tg["low"]["p50"] <= live_tg["close"]["p50"] <= live_tg["high"]["p50"]):
        flags.append("low_close_high_inconsistent")

    return {
        "horizon": "T+%d" % h, "status": "RESEARCH_ONLY",
        "train_samples": n_lab - len(va), "train_range": train_range,
        "val_samples": len(va), "val_range": val_range,
        "training_sample_count_total": n_lab,
        "live_as_of": str(d["date"].iloc[n - 1])[:10], "current_close": round(cur_live, 3),
        "live_pred_targets": live_tg,
        "validation_metrics": val_metrics,
        "interval_flags": flags,
        "_models_final": models_final,
        "_val_metrics": val_metrics,
    }


def _save_artifact(code, per_h, source, data_asof):
    aid = "lgbr_" + hashlib.sha256(
        ("%s|%s|%s|%s" % (code, FEATURE_VERSION, MODEL_VERSION, data_asof)).encode()).hexdigest()[:16]
    adir = os.path.join(ART_ROOT, code, "lgb_research", aid)
    os.makedirs(adir, exist_ok=True)
    models_by_h = {}
    horizons_meta = {}
    for _h in HORIZONS:
        _r = per_h.get(_h) or {}
        if _r.get("_models_final"):
            models_by_h["T+%d" % _h] = _r["_models_final"]
            horizons_meta["T+%d" % _h] = {
                "train_samples": _r["train_samples"], "train_range": _r["train_range"],
                "val_samples": _r["val_samples"], "val_range": _r["val_range"],
                "validation_metrics": _r["validation_metrics"],
                "training_sample_count_total": _r.get("training_sample_count_total"),
            }
    pkl_path = os.path.join(adir, "models.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(models_by_h, f); f.flush(); os.fsync(f.fileno())
    blobs = open(pkl_path, "rb").read()
    sha = hashlib.sha256(blobs).hexdigest()
    meta = {
        "artifact_id": aid, "code": code, "model_name": "lightgbm",
        "model_version": MODEL_VERSION, "algorithm_version": ALGO_VERSION,
        "artifact_purpose": "research", "feature_version": FEATURE_VERSION,
        "data_source": source, "data_asof": data_asof,
        "training_cutoff": data_asof,
        "created_at": time.time(), "pickle_sha256": sha,
        "horizons_in_artifact": list(models_by_h.keys()),
        "horizons": horizons_meta,
    }
    with open(os.path.join(adir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    total_samples = max((horizons_meta[k].get("training_sample_count_total") or 0 for k in horizons_meta), default=0)
    try:
        ar.register_artifact({
            "artifact_id": aid, "model_name": "lightgbm", "model_version": MODEL_VERSION,
            "algorithm_version": ALGO_VERSION, "training_cutoff": data_asof,
            "training_dataset_fingerprint": sha, "feature_version": FEATURE_VERSION,
            "feature_schema_version": FEATURE_VERSION, "artifact_purpose": "research",
            "training_sample_count": total_samples, "artifact_hash": sha,
        })
        registered = True
    except Exception as e:
        registered = "ERR:%s" % e
    return {"artifact_id": aid, "artifact_dir": adir, "manifest": meta, "registered": registered}


def _reload_verify(adir, pkl_path, code, df, h):
    """reload 制品并用其预测最新一行，验证可加载可预测。"""
    with open(pkl_path, "rb") as f:
        models_by_h = pickle.load(f)
    d = df.reset_index(drop=True)
    feats = fe.build_features(d); fcols = fe.feature_columns()
    n = len(d)
    key = "T+%d" % h
    if key not in models_by_h:
        return {"reload_ok": False, "reason": "horizon_missing_in_artifact"}
    tg = _predict(models_by_h[key], feats, fcols, n - 1, float(d["close"].iloc[n - 1]))
    return {"reload_ok": True, "reloaded_pred_close_p50": tg["close"]["p50"],
            "reloaded_targets": tg}


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {"increment": 28, "phase": "LightGBM RESEARCH_ONLY", "feature_version": FEATURE_VERSION,
              "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "codes": {}}
    for code in CODES:
        df, q = data_adapter.load_history(code, days=None)
        src = getattr(q, "source", None); asof = str(getattr(q, "data_asof", ""))
        ok = bool(getattr(q, "ok", False))
        cobj = {"data_ok": ok, "source": src, "rows": (None if df is None else len(df)),
                "data_asof": asof, "horizons": {}}
        if not ok or df is None:
            cobj["status"] = "BLOCKED"; cobj["reason"] = getattr(q, "reason", "data_unavailable")
            report["codes"][code] = cobj; continue
        per_h = {}
        for h in HORIZONS:
            try:
                r = _eval_and_live(df, code, h)
            except Exception as e:
                r = {"horizon": "T+%d" % h, "status": "ERROR", "reason": "%s: %s" % (type(e).__name__, e)}
            per_h[h] = r
        # save artifact (only horizons that produced models); per_h keyed by int h
        savable = any((per_h.get(h) or {}).get("_models_final") for h in HORIZONS)
        art = _save_artifact(code, per_h, src, asof) if savable else None
        # reload verify per horizon using the saved artifact
        for h in HORIZONS:
            key = "T+%d" % h
            row = per_h[h]
            if art and row.get("status") == "RESEARCH_ONLY":
                rv = _reload_verify(art["artifact_dir"], os.path.join(art["artifact_dir"], "models.pkl"), code, df, h)
                row["reload_verify"] = rv
                row["artifact_id"] = art["artifact_id"]
                row["artifact_dir"] = art["artifact_dir"]
                row["artifact_registered_purpose"] = "research"
            # strip non-serializable
            row.pop("_models_final", None)
            row.pop("_val_metrics", None)
            cobj["horizons"][key] = row
        if art:
            cobj["artifact"] = {"artifact_id": art["artifact_id"], "artifact_dir": art["artifact_dir"],
                                "registered": art["registered"], "purpose": "research"}
        cobj["status"] = "RESEARCH_ONLY"
        report["codes"][code] = cobj
    outp = os.path.join(OUT_DIR, "lgbm_research_report.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("\nREPORT_SAVED:", outp)


if __name__ == "__main__":
    run()
