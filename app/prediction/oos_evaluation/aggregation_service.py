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
              "feature_version", "calibration_version")


def _mean(vals):
    xs = [float(v) for v in vals if v is not None]
    return round(sum(xs) / len(xs), 6) if xs else None


def _period(recs):
    dates = sorted({r.get("sample_date") for r in recs if r.get("sample_date")})
    return ("%s~%s" % (dates[0], dates[-1])) if dates else None


def aggregate(symbol=None, horizon=None, model_name=None, model_version=None,
              feature_version=None, calibration_version=None,
              min_samples=DEFAULT_MIN_SAMPLES, include_fixtures=False):
    recs = repository.list_evaluations(
        symbol=symbol, horizon=horizon, model_name=model_name, model_version=model_version,
        feature_version=feature_version, calibration_version=calibration_version,
        eligibility_status=schemas.ELIGIBLE, include_fixtures=include_fixtures)
    n = len(recs)
    metrics = {
        "path_mae": _mean([r.get("path_mae") for r in recs]),
        "path_mfe": _mean([r.get("path_mfe") for r in recs]),
        "high_mae": _mean([r.get("high_mae") for r in recs]),
        "low_mae": _mean([r.get("low_mae") for r in recs]),
        "close_mae": _mean([r.get("close_mae") for r in recs]),
        "coverage_80": _mean([r.get("coverage_80") for r in recs]),
        "coverage_50": _mean([r.get("coverage_50") for r in recs]),
        "interval_width_80": _mean([r.get("interval_width_80") for r in recs]),
        "high_coverage_80": _mean([r.get("high_coverage_80") for r in recs]),
        "low_coverage_80": _mean([r.get("low_coverage_80") for r in recs]),
        "close_coverage_80": _mean([r.get("close_coverage_80") for r in recs]),
        "high_interval_width_80": _mean([r.get("high_interval_width_80") for r in recs]),
        "low_interval_width_80": _mean([r.get("low_interval_width_80") for r in recs]),
        "close_interval_width_80": _mean([r.get("close_interval_width_80") for r in recs]),
        "endpoint_return": _mean([r.get("endpoint_return") for r in recs]),
        "executable_return": _mean([r.get("executable_return") for r in recs]),
        "calculation_version": (recs[0].get("calculation_version") if recs else None),
    }
    ok = (n >= min_samples and metrics["path_mae"] is not None)
    return {
        "status": "OK" if ok else ("INSUFFICIENT" if n > 0 else "BLOCKED"),
        "sample_count": n,
        "min_samples": int(min_samples),
        "sample_period": _period(recs),
        "evaluation_ids": [r.get("evaluation_id") for r in recs][:200],
        "model_versions": sorted({r.get("model_version") for r in recs if r.get("model_version")}),
        "feature_versions": sorted({r.get("feature_version") for r in recs if r.get("feature_version")}),
        "metrics": metrics,
    }


def aggregate_grouped(group_by=("symbol", "horizon", "model_name", "model_version", "feature_version", "calibration_version"),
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
