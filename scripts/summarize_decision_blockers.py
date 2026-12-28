#!/usr/bin/env python3
"""Create compact blocker counts from full walk-forward details.json.

Works with both old exports (which only have flat decision fields) and new
exports (which also carry approval_block_reason/blocked_fields).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.prediction.research import historical_oos as ho  # noqa: E402


def legacy_gate(d):
    if d.get("approval_block_reason"):
        return d["approval_block_reason"]
    if d.get("approved_for_simulation"):
        return "APPROVED"
    if d.get("risk_status") != "OK":
        reasons = d.get("risk_reasons") or []
        return ho.FD.risk_reason_code(reasons[0] if reasons else None)
    reason = str(d.get("buy_reason") or "")
    if reason.startswith("t_plus_1"):
        return "BLOCKED_HORIZON_T1"
    if reason.startswith("planned_exit("):
        return "EXIT_DISTRIBUTION_MISMATCH"
    if d.get("p10_risk_ok") is False:
        return "P10_RISK_LIMIT_FAILED"
    if not d.get("buy_feasible"):
        return ho.FD.buy_failure_code(d)
    return "BUY_CONSTRAINTS_NOT_SATISFIED"


def summarize_old(ds):
    approval = collections.Counter()
    by_model = collections.defaultdict(collections.Counter)
    by_horizon = collections.defaultdict(collections.Counter)
    by_quantile = collections.defaultdict(collections.Counter)
    risk_reasons = collections.Counter()
    mismatch_targets = collections.Counter()
    for d in ds:
        gate = legacy_gate(d)
        approval[gate] += 1
        by_model[str(d.get("model"))][gate] += 1
        by_horizon["T+%s" % d.get("horizon")][gate] += 1
        by_quantile[str(d.get("risk_quantile"))][gate] += 1
        risk_reasons.update(d.get("risk_reasons") or [])
        if gate == "EXIT_DISTRIBUTION_MISMATCH":
            reason = str(d.get("buy_reason") or "")
            if "prediction_target(None)" in reason:
                mismatch_targets["prediction_target_date_null_in_stale_sample_cache"] += 1
            else:
                mismatch_targets["planned_exit_target_date_conflict"] += 1
    return {
        "decision_count": len(ds),
        "unique_sample_count": len({d.get("sample_id") for d in ds}),
        "approved_count": sum(1 for d in ds if d.get("approved_for_simulation")),
        "risk_status_counts": dict(collections.Counter(str(d.get("risk_status")) for d in ds)),
        "buy_feasible_counts": dict(collections.Counter(str(d.get("buy_feasible")) for d in ds)),
        "approval_block_counts": dict(approval.most_common()),
        "by_model": {k: dict(v.most_common()) for k, v in sorted(by_model.items())},
        "by_horizon": {k: dict(v.most_common()) for k, v in sorted(by_horizon.items())},
        "by_risk_quantile": {k: dict(v.most_common()) for k, v in sorted(by_quantile.items())},
        "risk_reason_counts": dict(risk_reasons.most_common()),
        "date_mismatch_detail": dict(mismatch_targets),
        "cache_diagnosis": ("Old flat export lacks prediction_target_date even for T+2/T+3; "
                            "cached samples predating the date contract were reused without "
                            "schema invalidation. This is the primary zero-approval cause."),
    }



def reproject_field_diagnostics(ds):
    """Recompute presentation-only field reasons from stored real outputs.

    This is used when an existing details.json predates a diagnostics bug fix.
    It never changes prices, approval gates, orders, trades or P&L.
    """
    preserved = {"reprojected_field_diagnostics_version": "field_diagnostics_v1"}
    for d in ds:
        risk = {
            "status": d.get("risk_status"),
            "reasons": d.get("risk_reasons") or [],
            "mae": d.get("mae_used"),
            "mfe": d.get("mfe_used"),
            "mae_sample_count": d.get("mae_sample_count"),
        }
        buy = {
            "feasible": bool(d.get("buy_feasible")),
            "decision_status": d.get("decision_status"),
            "reason": d.get("buy_reason"),
            "buy_low": d.get("buy_low"),
            "buy_high": d.get("buy_high"),
            "reasonable_buy_low": d.get("buy_low"),
            "max_acceptable_buy_price": d.get("buy_high"),
            "order_shares": d.get("order_shares"),
            "stop_ref": d.get("stop_ref"),
            "p10_risk": d.get("p10_risk"),
            "expected_net_return": d.get("expected_net_return"),
        }
        contract = d.get("date_contract") or {
            "prediction_target_date": d.get("prediction_target_date") or d.get("label_date"),
            "planned_exit_date": d.get("planned_exit_date"),
            "entry_date": d.get("entry_date"),
            "earliest_exit_date": d.get("earliest_exit_date"),
            "holding_horizon": d.get("holding_horizon"),
            "tradable": d.get("tradable"),
            "date_match": d.get("date_match"),
        }
        gate = d.get("approval_block_reason")
        if not gate and not d.get("approved_for_simulation"):
            gate = legacy_gate(d)
        pass_entry_block = gate not in (
            None, "", "APPROVED", "BLOCKED_HORIZON_T1", "EXIT_DISTRIBUTION_MISMATCH")
        diag = ho.FD.diagnose_fields(
            risk=risk, buy=buy, sell=d.get("sell") or {},
            horizon=d.get("horizon"), date_contract=contract,
            oos={"status": "HISTORICAL_REPLAY_ONLY", "sample_count": 0,
                 "historical_replay_sample_count": d.get("mae_sample_count")},
            calibration={"status": d.get("calibration_version")
                         or ho.CALIBRATION_VERSION},
            expected_distribution=False,
            entry_block_code=gate if pass_entry_block else None,
        )
        d["field_status"] = diag["field_status"]
        d["blocked_fields"] = diag["blocked_fields"]
    return preserved

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--reproject-fields", action="store_true",
                    help="recompute field-level reason metadata without changing trading results")
    args = ap.parse_args()
    with open(args.details, "r", encoding="utf-8") as f:
        details = json.load(f)
    ds = details.get("decisions") or []
    reprojection = reproject_field_diagnostics(ds) if args.reproject_fields else None
    if any(d.get("approval_block_reason") for d in ds):
        report = ho.summarize_decision_diagnostics(ds)
    else:
        report = summarize_old(ds)
    report["label"] = args.label
    report["source_details"] = str(Path(args.details))
    if reprojection:
        report.update(reprojection)
        report["diagnostics_semantics"] = (
            "Only field-level reason metadata was recomputed from stored risk/buy/sell outputs; "
            "approval counts, prices, orders, fills and P&L are unchanged.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report.get(k) for k in
                      ("decision_count", "approved_count", "approval_block_counts",
                       "date_mismatch_detail")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
