"""增量13.8 · OOS 聚合服务。

只聚合 eligibility_status=ELIGIBLE 的**真实**样本（默认排除 is_test_fixture 夹具）。
不同 horizon / model / model_version / feature_version / 市场状态严格分组，绝不混合求平均。
样本不足 → INSUFFICIENT；无样本 → BLOCKED（由 overview 反映 OOS_STATUS）。
"""
from __future__ import annotations

import json

from . import repository, schemas

DEFAULT_MIN_SAMPLES = 20

GROUP_DIMS = ("symbol", "horizon", "model_name", "model_version",
              "feature_version", "calibration_version", "model_artifact_id")


def _mean(vals):
    xs = [float(v) for v in vals if v is not None]
    return round(sum(xs) / len(xs), 6) if xs else None


def _period(recs):
    dates = sorted({r.get("sample_date") for r in recs if r.get("sample_date")})
    return ("%s~%s" % (dates[0], dates[-1])) if dates else None


MIN_SAMPLES_FOR_RISK_QUANTILE = 20  # §四：样本不足不提供 MAE 风险分位（不得以小样本冒充分位）


def _percentile(vals, p):
    """线性插值分位数（等价 numpy percentile method='linear'）；无样本→None。"""
    import math
    xs = sorted(float(v) for v in vals if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return round(xs[0], 6)
    k = (len(xs) - 1) * (float(p) / 100.0)
    lo = int(math.floor(k)); hi = int(math.ceil(k))
    if lo == hi:
        return round(xs[lo], 6)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 6)


IDENTITY_DIMS = ("symbol", "horizon", "model_name", "model_version", "feature_version",
                 "calibration_version", "model_artifact_id")
_REQUIRED_QUANTILE_IDENTITY = ("symbol", "horizon", "model_name", "model_version",
                               "feature_version", "model_artifact_id")


def _norm_identity(value):
    return None if value in (None, "") else str(value)


def _mae_identity(recs, expected=None):
    """Bind MAE statistics to one complete model/artifact/horizon identity."""
    expected = expected or {}
    mismatches = []
    bound = {}
    for dim in IDENTITY_DIMS:
        values = {_norm_identity(r.get(dim)) for r in recs}
        if expected:
            exp = _norm_identity(expected.get(dim))
            actual = next(iter(values)) if len(values) == 1 else None
            if dim in _REQUIRED_QUANTILE_IDENTITY and exp is None:
                mismatches.append("%s_missing" % dim)
            if len(values) != 1 or actual != exp:
                mismatches.append("%s_mixed_or_mismatched" % dim)
            bound[dim] = exp
        else:
            if len(values) > 1:
                mismatches.append("%s_mixed" % dim)
            bound[dim] = next(iter(values)) if len(values) == 1 else None
    bound["artifact_id"] = bound.get("model_artifact_id")
    return bound, mismatches


def _mae_risk_stats(recs, identity=None):
    """P0: real OOS path-MAE mean plus P50/P75/P90/P95 risk quantiles.

    Quantiles are null unless there are at least 20 MAE samples, every MAE row has one
    calculation_version, and the complete symbol/model/artifact/horizon identity is consistent.
    The mean remains available for legacy display, but is never labelled as a quantile.
    """
    mae_recs = [r for r in recs if r.get("path_mae") is not None]
    vals = [r.get("path_mae") for r in mae_recs]
    n = len(vals)
    versions = sorted({str(r.get("calculation_version")) for r in mae_recs
                       if r.get("calculation_version") not in (None, "")})
    any_missing_version = any(r.get("calculation_version") in (None, "") for r in mae_recs)
    version_consistent = (not any_missing_version) and (len(versions) == 1)
    calc_version = versions[0] if version_consistent else None
    bound_identity, identity_issues = _mae_identity(mae_recs, identity)
    identity_consistent = not identity_issues
    sample_period = _period(mae_recs)
    sample_period_complete = bool(mae_recs) and all(
        r.get("sample_date") not in (None, "") for r in mae_recs)
    reliable = (n >= MIN_SAMPLES_FOR_RISK_QUANTILE and version_consistent
                and identity_consistent and sample_period_complete)
    note = ("mean MAE and P50/P75/P90/P95 risk MAE; quantiles are null when samples<%d, "
            "calculation versions are missing/mixed, or model identity/artifact is inconsistent"
            % MIN_SAMPLES_FOR_RISK_QUANTILE)
    if any_missing_version and n > 0:
        note = "存在缺失 calculation_version 的 MAE 样本：风险分位置空（不用默认版本冒充真实版本）"
    elif len(versions) > 1:
        note = "跨计算版本样本拒绝合并：风险分位置空 %s" % (versions,)
    elif identity_issues:
        note = "MAE 身份/制品不一致或缺失：风险分位置空 %s" % identity_issues
    return {
        "mean": _mean(vals),
        "p50": (_percentile(vals, 50) if reliable else None),
        "p75": (_percentile(vals, 75) if reliable else None),
        "p90": (_percentile(vals, 90) if reliable else None),
        "p95": (_percentile(vals, 95) if reliable else None),
        "sample_count": n,
        "sample_period": sample_period,
        "sample_period_complete": sample_period_complete,
        "calculation_version": calc_version,
        "calculation_versions": versions,
        "version_consistent": version_consistent,
        "identity": bound_identity,
        "identity_issues": identity_issues,
        "identity_consistent": identity_consistent,
        "quantile_reliable": reliable,
        "min_samples_for_quantile": MIN_SAMPLES_FOR_RISK_QUANTILE,
        "quantile_mapping": {"p50": 50, "p75": 75, "p90": 90, "p95": 95},
        "source": "real_oos_eligible_path_mae",
        "note": note,
    }


_PINBALL_KEYS = ("p10", "p25", "p50", "p75", "p90")


def _pinball_mean(recs):
    """P0-02：按目标聚合 Pinball Loss（P10..P90），跨记录求均值；无则 None。"""
    agg = {}
    for field in ("high_pinball_json", "low_pinball_json", "close_pinball_json"):
        per = {k: [] for k in _PINBALL_KEYS}
        for r in recs:
            raw = r.get(field)
            if not raw:
                continue
            try:
                d = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            for k in _PINBALL_KEYS:
                v = d.get(k)
                if isinstance(v, (int, float)):
                    per[k].append(float(v))
        if any(per[k] for k in per):
            agg[field.replace("_json", "")] = {k: _mean(per[k]) for k in _PINBALL_KEYS}
    return agg or None


def _market_state_dist(recs):
    """P0-02：市场状态分布（若记录含 market_state/market_regime 字段）。"""
    dist = {}
    for r in recs:
        st = r.get("market_state") or r.get("market_regime")
        if st:
            dist[str(st)] = dist.get(str(st), 0) + 1
    return dist or None


def _summarize(recs, identity=None):
    """P0-02：统一指标汇总（供 aggregate 与 aggregate_model_comparison 共用）。"""
    risk = _mae_risk_stats(recs, identity=identity)
    return {
        "path_mae": _mean([r.get("path_mae") for r in recs]),
        "path_mae_risk": risk,
        "path_mfe": _mean([r.get("path_mfe") for r in recs]),
        "high_mae": _mean([r.get("high_mae") for r in recs]),
        "low_mae": _mean([r.get("low_mae") for r in recs]),
        "close_mae": _mean([r.get("close_mae") for r in recs]),
        "coverage_80": _mean([r.get("coverage_80") for r in recs]),
        "coverage_50": _mean([r.get("coverage_50") for r in recs]),
        "interval_width_80": _mean([r.get("interval_width_80") for r in recs]),
        "endpoint_return": _mean([r.get("endpoint_return") for r in recs]),
        "executable_return": _mean([r.get("executable_return") for r in recs]),
        "pinball_loss": _pinball_mean(recs),
        "market_state_distribution": _market_state_dist(recs),
        "calculation_version": risk.get("calculation_version"),
    }


def aggregate(symbol=None, horizon=None, model_name=None, model_version=None,
              feature_version=None, calibration_version=None, model_artifact_id=None,
              min_samples=DEFAULT_MIN_SAMPLES, include_fixtures=False):
    recs = repository.list_evaluations(
        symbol=symbol, horizon=horizon, model_name=model_name, model_version=model_version,
        feature_version=feature_version, calibration_version=calibration_version,
        model_artifact_id=model_artifact_id,
        eligibility_status=schemas.ELIGIBLE, include_fixtures=include_fixtures)
    n = len(recs)
    identity = {
        "symbol": symbol, "horizon": horizon, "model_name": model_name,
        "model_version": model_version, "feature_version": feature_version,
        "calibration_version": calibration_version,
        "model_artifact_id": model_artifact_id,
    }
    metrics = _summarize(recs, identity=identity)
    ok = (n >= min_samples and metrics["path_mae"] is not None)
    risk = metrics.get("path_mae_risk") or {}
    return {
        "status": "OK" if ok else ("INSUFFICIENT" if n > 0 else "BLOCKED"),
        "sample_count": n,
        "min_samples": int(min_samples),
        "sample_period": _period(recs),
        "identity": identity,
        "identity_consistent": bool(risk.get("identity_consistent")),
        "evaluation_ids": [r.get("evaluation_id") for r in recs][:200],
        "model_versions": sorted({r.get("model_version") for r in recs if r.get("model_version")}),
        "feature_versions": sorted({r.get("feature_version") for r in recs if r.get("feature_version")}),
        "metrics": metrics,
    }


def aggregate_grouped(group_by=("horizon", "model_name", "model_version", "feature_version"),
                      min_samples=DEFAULT_MIN_SAMPLES, include_fixtures=False):
    recs = repository.list_evaluations(eligibility_status=schemas.ELIGIBLE,
                                       include_fixtures=include_fixtures)
    buckets = {}
    for r in recs:
        key = tuple(str(r.get(k)) for k in group_by)
        buckets.setdefault(key, []).append(r)
    groups = []
    for key, rs in buckets.items():
        n = len(rs)
        groups.append({
            "group": dict(zip(group_by, key)),
            "sample_count": n,
            "sample_period": _period(rs),
            "path_mae": _mean([x.get("path_mae") for x in rs]),
            "path_mfe": _mean([x.get("path_mfe") for x in rs]),
            "close_mae": _mean([x.get("close_mae") for x in rs]),
            "coverage_80": _mean([x.get("coverage_80") for x in rs]),
            "status": "OK" if n >= min_samples else "INSUFFICIENT",
        })
    return sorted(groups, key=lambda g: str(g["group"]))


def overview(include_fixtures=False):
    """只读总览：无真实 ELIGIBLE 样本时 OOS_STATUS=BLOCKED，不返回虚假有效评分。"""
    total = repository.count(include_fixtures=include_fixtures)
    eligible = repository.count(eligibility_status=schemas.ELIGIBLE, include_fixtures=include_fixtures)
    blocked = repository.count(eligibility_status=schemas.BLOCKED, include_fixtures=include_fixtures)
    rejected = repository.count(eligibility_status=schemas.REJECTED, include_fixtures=include_fixtures)
    all_recs = repository.list_evaluations(include_fixtures=include_fixtures)
    by_horizon, by_model, by_version, reasons = {}, {}, {}, {}
    last = None
    for r in all_recs:
        h = r.get("horizon") or "UNKNOWN"
        by_horizon[h] = by_horizon.get(h, 0) + 1
        if r.get("eligibility_status") == schemas.ELIGIBLE:
            mn = r.get("model_name") or "UNKNOWN"
            by_model[mn] = by_model.get(mn, 0) + 1
            mv = r.get("model_version") or "UNKNOWN"
            by_version[mv] = by_version.get(mv, 0) + 1
        else:
            try:
                for reason in json.loads(r.get("eligibility_reasons_json") or "[]"):
                    key = str(reason).split("(")[0]
                    reasons[key] = reasons.get(key, 0) + 1
            except Exception:
                pass
        ca = r.get("created_at")
        if ca is not None and (last is None or ca > last):
            last = ca
    return {
        "OOS_SAMPLE_COUNT": total,
        "ELIGIBLE_SAMPLE_COUNT": eligible,
        "BLOCKED_SAMPLE_COUNT": blocked,
        "REJECTED_SAMPLE_COUNT": rejected,
        "OOS_STATUS": "OK" if eligible > 0 else "BLOCKED",
        "by_horizon": by_horizon,
        "eligible_by_model": by_model,
        "eligible_by_model_version": by_version,
        "top_blocked_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:10]),
        "last_evaluated_at": last,
    }



def aggregate_model_comparison(symbol=None, horizon=None, min_samples=DEFAULT_MIN_SAMPLES,
                               include_fixtures=False):
    """P0-02（增量13.9）：模型 OOS 评价对比。

    按 (symbol, horizon, model_name, model_version, feature_version, calibration_version, model_artifact_id) 独立分组，
    每组给出 MAE/MFE/Pinball/覆盖率/区间宽度/样本量/样本区间/状态；样本不足→INSUFFICIENT，
    无样本→BLOCKED。不同模型/版本绝不混合（LightGBM/XGBoost/ARIMA/GARCH/HMM/MonteCarlo/Ensemble）。
    """
    recs = repository.list_evaluations(symbol=symbol, horizon=horizon,
                                       eligibility_status=schemas.ELIGIBLE,
                                       include_fixtures=include_fixtures)
    buckets = {}
    for r in recs:
        key = (r.get("symbol"), r.get("horizon"), r.get("model_name"), r.get("model_version"),
               r.get("feature_version"), r.get("calibration_version"),
               r.get("model_artifact_id"))
        buckets.setdefault(key, []).append(r)
    models = []
    for key, rs in buckets.items():
        n = len(rs)
        identity = {"symbol": key[0], "horizon": key[1], "model_name": key[2],
                    "model_version": key[3], "feature_version": key[4],
                    "calibration_version": key[5], "model_artifact_id": key[6]}
        m = _summarize(rs, identity=identity)
        status = ("OK" if (n >= min_samples and m.get("path_mae") is not None)
                  else ("INSUFFICIENT" if n > 0 else "BLOCKED"))
        models.append({
            "symbol": key[0], "horizon": key[1],
            "model_name": key[2], "model_version": key[3], "feature_version": key[4],
            "calibration_version": key[5], "model_artifact_id": key[6],
            "artifact_id": key[6], "sample_count": n, "min_samples": int(min_samples),
            "sample_period": _period(rs), "status": status, "metrics": m,
        })
    models.sort(key=lambda x: (str(x["model_name"]), str(x["model_version"])))
    return {"symbol": symbol, "horizon": horizon, "min_samples": int(min_samples),
            "model_count": len(models), "models": models,
            "note": "每个 symbol+horizon+model/version/feature/calibration/artifact 独立聚合，绝不混算；"
                    "无合格真实 OOS 样本的模型为 INSUFFICIENT/BLOCKED，不填充虚构数据。"}
