#!/usr/bin/env python3
"""Make a research-only forecast from a local OHLC/qfq CSV.

This is the offline counterpart to run_historical_oos_replay.py. It never
writes prediction events or OOS databases. Use --as-of to truncate the input
before forecasting; rows after that date are not passed to the model.

Example:
    .venv/Scripts/python.exe scripts/predict_from_history.py \
        --csv data/research/historical_oos/RUN_ID/600000/qfq.csv \
        --as-of 2026-12-24 --horizon 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction.research import core

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")


def forecast_csv(csv_path: str, code: str, as_of: str | None = None,
                 horizon: int = 1, mc_sims: int = 2000) -> dict:
    code = str(code).strip()
    if not (len(code) == 6 and code.isdigit()):
        raise ValueError("code must be a 6-digit symbol")
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    mc_sims = int(mc_sims)
    if mc_sims < 100:
        raise ValueError("mc_sims must be >= 100")

    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: %s" % ",".join(missing))
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    if df["date"].isna().any():
        raise ValueError("date contains null or unparseable values")
    if df["date"].duplicated().any():
        raise ValueError("date contains duplicate rows; deduplicate before forecasting")
    df = df.sort_values("date").reset_index(drop=True)

    requested_as_of = as_of
    if as_of:
        try:
            cutoff = pd.Timestamp(date.fromisoformat(as_of))
        except ValueError as exc:
            raise ValueError("as-of must be a valid YYYY-MM-DD date") from exc
        df = df[df["date"] <= cutoff].reset_index(drop=True)
    if len(df) < 60:
        raise ValueError("fewer than 60 bars remain after the as-of cutoff")

    actual_as_of = str(df["date"].iloc[-1])[:10]
    result = core.predict_statistical(
        df, code, mc_sims=mc_sims, horizon_days=horizon)
    # Raw MC sample arrays are large and unnecessary for CLI consumers.
    prediction = {k: v for k, v in result.items() if k != "samples"}
    return {
        "ok": True,
        "code": code,
        "requested_as_of": requested_as_of,
        "as_of": actual_as_of,
        "rows_used": int(len(df)),
        "horizon_days": horizon,
        "source_csv": os.path.abspath(csv_path),
        "mode": "OFFLINE_RESEARCH_FORECAST",
        "pit_note": ("Input is truncated to rows <= as_of. Current qfq history may have "
                     "been adjusted after that date, so this is not archived Strict PIT."),
        "prediction": prediction,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, help="qfq.csv exported by the replay or an OHLCV CSV")
    ap.add_argument("--code", required=True, help="6-digit symbol, for example 600000")
    ap.add_argument("--as-of", default=None,
                    help="use only bars on/before this date; earlier trading day if non-trading")
    ap.add_argument("--horizon", type=int, default=1,
                    help="trading-day horizon, commonly 1/2/3/5/10/20; default 1")
    ap.add_argument("--mc-sims", type=int, default=2000, help="Monte Carlo paths; default 2000")
    ap.add_argument("--output", default=None, help="optional path for the JSON report")
    args = ap.parse_args()

    try:
        report = forecast_csv(args.csv, args.code, args.as_of,
                              args.horizon, args.mc_sims)
    except Exception as exc:  # Keep CLI errors concise and actionable.
        ap.exit(2, "forecast failed: %s: %s\n" % (type(exc).__name__, exc))

    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if args.output:
        parent = os.path.dirname(os.path.abspath(args.output))
        os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
