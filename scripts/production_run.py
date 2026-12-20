#!/usr/bin/env python3
"""Increment 14 · 真实预测事件生产 / 标签成熟 / OOS / 生产状态 命令行入口。

用法：
  # 生产真实预测事件（真实行情 + 真实 production 制品；缺失即 BLOCKED）
  python scripts/production_run.py produce --symbols 600000,000001 --horizons T+1,T+3 --models lightgbm,xgboost

  # 交易日调度（生产→成熟→OOS；非交易日跳过）
  python scripts/production_run.py daily --symbols 600000 --horizons T+1

  # 标签成熟
  python scripts/production_run.py mature --symbols 600000

  # OOS 评价
  python scripts/production_run.py oos --symbol 600000 --horizon T+1

  # 生产状态报告（真实数据库计数）
  python scripts/production_run.py status [--symbol 600000] [--json]

所有命令需 PREDICTION_ENABLED=1（环境变量或 .env）。本脚本不合成任何行情/模型；
真实数据/制品缺失时如实返回 BLOCKED，绝不伪造。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# 允许直接以 scripts/production_run.py 运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("PREDICTION_ENABLED", "1")

from app.prediction import config as pconfig  # noqa: E402


def _csv(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def _dump(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def cmd_produce(args):
    from app.prediction.production.producer import produce_events
    res = produce_events(_csv(args.symbols), trade_date=args.trade_date,
                         horizons=_csv(args.horizons) or None,
                         models=_csv(args.models) or None)
    _dump({k: res[k] for k in res if k not in ("items",)})
    for it in res.get("items", []):
        print("  - %s %-4s %-9s %-8s %s" % (it.get("symbol"), it.get("horizon"),
              it.get("model_name"), it.get("status"), it.get("reason") or ""))


def cmd_mature(args):
    from app.prediction.production.pipeline import mature_events
    _dump(mature_events(symbols=_csv(args.symbols) or None, horizon_ids=_csv(args.horizons) or None))


def cmd_oos(args):
    from app.prediction.production.pipeline import run_oos
    _dump(run_oos(symbol=args.symbol, horizon=args.horizon))


def cmd_daily(args):
    from app.prediction.production.scheduler import run_daily
    res = run_daily(_csv(args.symbols), trade_date=args.trade_date,
                    horizons=_csv(args.horizons) or None, models=_csv(args.models) or None,
                    force=args.force)
    _dump(res)


def cmd_status(args):
    from app.prediction.production.status import status_report
    res = status_report(symbol=args.symbol)
    if args.json:
        _dump(res)
    else:
        print("=== Increment 14 生产状态报告 ===")
        print("预测运行次数:", res["prediction_runs"])
        print("预测事件总数:", res["prediction_events_total"])
        print("  按模型:", res["events_by_model"])
        print("  按周期:", res["events_by_horizon"])
        print("失败/阻断条目:", res["failed_or_blocked_items"])
        print("  阻断原因:", res["blocked_reasons"])
        print("标签: total=%s pending=%s mature=%s" % (
            res["labels_total"], res["labels_pending"], res["labels_mature"]))
        print("OOS: total=%s ELIGIBLE=%s BLOCKED=%s REJECTED=%s" % (
            res["oos_total"], res["oos_eligible"], res["oos_blocked"], res["oos_rejected"]))
        print("最近成功生产:", res["last_success_production_at"])
        print("最近成功标签:", res["last_success_label_at"])
        print("最近 OOS 评价:", res["last_oos_evaluation_at"])
        if res["query_errors"]:
            print("查询错误:", res["query_errors"])


def main():
    ap = argparse.ArgumentParser(description="Increment 14 真实预测生产 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("produce", help="生产真实预测事件")
    p.add_argument("--symbols", required=True)
    p.add_argument("--trade-date", default=None)
    p.add_argument("--horizons", default="T+1")
    p.add_argument("--models", default="lightgbm,xgboost")
    p.set_defaults(func=cmd_produce)

    p = sub.add_parser("mature", help="标签成熟")
    p.add_argument("--symbols", default="")
    p.add_argument("--horizons", default="")
    p.set_defaults(func=cmd_mature)

    p = sub.add_parser("oos", help="OOS 评价")
    p.add_argument("--symbol", default=None)
    p.add_argument("--horizon", default=None)
    p.set_defaults(func=cmd_oos)

    p = sub.add_parser("daily", help="交易日调度（生产→成熟→OOS）")
    p.add_argument("--symbols", required=True)
    p.add_argument("--trade-date", default=None)
    p.add_argument("--horizons", default="T+1")
    p.add_argument("--models", default="lightgbm,xgboost")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_daily)

    p = sub.add_parser("status", help="生产状态报告")
    p.add_argument("--symbol", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    args = ap.parse_args()
    if args.cmd == "status":
        args.func(args)
        return
    if not pconfig.PREDICTION_ENABLED:
        print("PREDICTION_ENABLED 未启用（设为 1）", file=sys.stderr)
        sys.exit(2)
    args.func(args)


if __name__ == "__main__":
    main()
