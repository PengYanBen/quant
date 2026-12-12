#!/usr/bin/env python3
"""Phase 2 · 深度研究（Deep Agents）演示/验收脚本。

用法（项目根目录）：
    .venv/bin/python scripts/agent_poc/run_research_demo.py \
        --query "深度研究白酒龙头 600519贵州茅台 与 000858五粮液：技术面/基本面/资金面/风险对比"

需要 LLM 环境变量（AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY / AGENT_MODEL_STRONG）。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import llm  # noqa: E402
from app.agent.deep_agent import run_research, is_available  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Phase 2 深度研究演示")
    ap.add_argument("--query", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--json", action="store_true", help="输出结构化 JSON 摘要")
    args = ap.parse_args()

    if not is_available():
        print("[!] LLM 未配置，无法运行深度研究。请设置 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY。")
        return 2

    res = run_research(args.query, run_id=args.run_id)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        return 0

    print("===== 深度研究 | run_id=%s | LLM=%s | 耗时 %.1fs =====" %
          (res["run_id"], llm.is_available(), res["elapsed_sec"]))
    print("\n[中间产物文件]（虚拟文件系统，可追溯）")
    for f in res["files"]:
        print("   %-40s %6d B" % (f["path"], f["bytes"]))
    if not res["files"]:
        print("   （无文件，模型可能未写文件）")
    print("\n[工具/委派轨迹] 共 %d 步（前 30）" % len(res["trace"]))
    for t in res["trace"][:30]:
        print("   ", t)
    print("\n[消息数] %d" % res["n_messages"])
    print("\n===== 报告 =====\n")
    print(res["report"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
