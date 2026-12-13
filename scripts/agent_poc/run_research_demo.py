#!/usr/bin/env python3
"""Phase 2 · 深度研究（Deep Agents）演示/验收脚本。

用法（项目根目录）：
    # 有 LLM：完整深度研究报告
    .venv/bin/python scripts/agent_poc/run_research_demo.py \
        --query "深度研究白酒龙头 600519贵州茅台 与 000858五粮液：技术面/基本面/风险对比"

    # 无 LLM：自动降级为“数据版”综合报告（子代理仍会写虚拟文件），便于离线模拟测试
    .venv/bin/python scripts/agent_poc/run_research_demo.py --query "对比 600519 和 000858 的技术面与风险"

LLM 环境变量（可选）：AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY / AGENT_MODEL_STRONG。
未配置时走可靠编排模式的**数据版降级**（不空转）。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import llm  # noqa: E402
from app.agent.deep_agent import run_research  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Phase 2 深度研究演示")
    ap.add_argument("--query", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--json", action="store_true", help="输出结构化 JSON 摘要")
    args = ap.parse_args()

    if not llm.is_available():
        print("[!] 未配置 LLM：将以“数据版降级”模式运行深度研究（子代理写虚拟文件 + 数据综合报告）。")

    res = run_research(args.query, run_id=args.run_id)

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        return 0

    print("===== 深度研究 | run_id=%s | LLM=%s | 模式=%s | 耗时 %.1fs | degraded=%s =====" %
          (res.get("run_id"), llm.is_available(), res.get("mode"), res.get("elapsed_sec", 0.0),
           res.get("degraded")))
    print("\n[中间产物文件]（虚拟文件系统，可追溯）")
    for f in res.get("files") or []:
        print("   %-40s %6d B" % (f["path"], f["bytes"]))
    if not res.get("files"):
        print("   （无文件）")
    print("\n[子代理/委派轨迹] 共 %d 步（前 30）" % len(res.get("trace") or []))
    for t in (res.get("trace") or [])[:30]:
        print("   ", t)
    # 兼容两种模式：autonomous 返回 n_messages，orchestrated 无该字段 -> 安全取值
    if res.get("n_messages") is not None:
        print("\n[消息数] %d" % res["n_messages"])
    print("\n===== 报告 =====\n")
    print(res.get("report") or "（无报告）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
