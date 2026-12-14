#!/usr/bin/env python3
"""Phase 3/5 · walk-forward 评估运行器（含交易成本建模）。

用法（项目根目录）：
    .venv/bin/python scripts/agent_eval/run_eval.py                       # 默认池/参数
    .venv/bin/python scripts/agent_eval/run_eval.py --json                # 只输出结构化 JSON
    .venv/bin/python scripts/agent_eval/run_eval.py --out docs/stage1/progress/phase3-eval-report.md
    .venv/bin/python scripts/agent_eval/run_eval.py --cost-bps 20         # 指定往返交易成本(基点)

无需 LLM；使用缓存 kline（不足时会尝试联网抓取，可能受限流影响）。
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import evaluation  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Phase 3/5 walk-forward 评估")
    ap.add_argument("--codes", default=None, help="逗号分隔股票池；缺省用 evaluation.DEFAULT_UNIVERSE")
    ap.add_argument("--asof-step", type=int, default=20)
    ap.add_argument("--hold", type=int, default=10)
    ap.add_argument("--top-n", type=int, default=3)
    ap.add_argument("--cost-bps", type=float, default=15.0, help="往返交易成本(基点，1bp=0.01%%)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default=None, help="把 Markdown 报告写到该路径")
    args = ap.parse_args()

    codes = [c.strip() for c in args.codes.split(",") if c.strip()] if args.codes else None
    t0 = time.time()
    res = evaluation.eval_walkforward(codes=codes, asof_step=args.asof_step,
                                      hold=args.hold, top_n=args.top_n, cost_bps=args.cost_bps)
    report = evaluation.build_report(res)
    res["elapsed_sec"] = round(time.time() - t0, 1)

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report, encoding="utf-8")
        print("报告已写入:", p)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
