#!/usr/bin/env python3
"""Validate entry/exit rules from an existing walk-forward details.json.

Example:
  .venv/Scripts/python.exe scripts/validate_decision_rules.py \
    --details data/research/.../600000/details.json \
    --qfq-csv data/research/.../600000/qfq.csv \
    --output docs/historical_oos/diagnostics/600000_rule_validation.json

Optional --raw-csv enables raw-open execution. Windows with changing qfq/raw
conversion (possible corporate action windows) is excluded conservatively.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.prediction.research.decision_validation import (  # noqa: E402
    build_path_events,
    validate_entry_rules,
    validate_exit_allocations,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", required=True)
    ap.add_argument("--qfq-csv", required=True)
    ap.add_argument("--raw-csv")
    ap.add_argument("--risk-quantile", default="p75")
    ap.add_argument("--exit-entry-candidates",
                    default="max_acceptable,close_p25,close_p50,close_p75,close_p90",
                    help="comma-separated pre-specified entry limits for conditional exit research")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import pandas as pd
    with open(args.details, "r", encoding="utf-8") as f:
        details = json.load(f)
    qfq = pd.read_csv(args.qfq_csv)
    raw = pd.read_csv(args.raw_csv) if args.raw_csv else None
    events, scan = build_path_events(
        details.get("decisions") or [], qfq, raw, risk_quantile=args.risk_quantile)
    exit_entry_candidates = [x.strip() for x in args.exit_entry_candidates.split(",") if x.strip()]
    entry_validation = validate_entry_rules(events)
    verified_entry_rules = {
        key: group.get("validated_entry_rule")
        for key, group in entry_validation["groups"].items()
        if str(group.get("status", "")).startswith("VERIFIED")
        and group.get("validated_entry_rule")
    }
    report = {
        "source_details": str(Path(args.details)),
        "source_qfq_csv": str(Path(args.qfq_csv)),
        "source_raw_csv": str(Path(args.raw_csv)) if args.raw_csv else None,
        "scan": scan,
        "entry_validation": entry_validation,
        "exit_validation": validate_exit_allocations(
            events, exit_entry_candidates, verified_entry_rules=verified_entry_rules),
        "production_activation_allowed": False,
        "activation_policy": ("No report value is copied into production unless its scope, "
                             "holdout, matching entry-rule and raw execution requirements are "
                             "satisfied and it is explicitly wired to prediction artifacts; UI "
                             "never computes prices from this aggregate report."),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "events": len(events), "scan": scan},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
