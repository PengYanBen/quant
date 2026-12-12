#!/usr/bin/env python3
"""Phase 1 · 智能选股主链 演示/验收脚本。

用法（项目根目录）：
    # 无 LLM：验证主链结构 + 数值 grounding（数据版报告，降级路径）
    .venv/bin/python scripts/agent_poc/run_select_demo.py --query "帮我找低估值、涨幅居前的银行股"

    # 有 LLM：生成可解释选股报告
    .venv/bin/python scripts/agent_poc/run_select_demo.py --query "..." --report

    # 结构化输出（供自动验收解析）
    .venv/bin/python scripts/agent_poc/run_select_demo.py --query "..." --json

环境变量同 app/agent/config.py：AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY / AGENT_MODEL_STRONG。
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import config, llm  # noqa: E402
from app.agent.graph import run_select  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Phase 1 智能选股演示")
    ap.add_argument("--query", required=True, help="自然语言选股诉求")
    ap.add_argument("--json", action="store_true", help="输出结构化 JSON 摘要")
    ap.add_argument("--thread-id", default=None)
    args = ap.parse_args()

    t0 = time.time()
    state = run_select(args.query, thread_id=args.thread_id)
    dt = time.time() - t0

    intent = state.get("intent") or {}
    candidates = state.get("candidates") or []
    ranked = state.get("ranked") or []
    ground = state.get("grounding") or {}
    report = state.get("report") or ""
    degraded = state.get("degraded", False)

    summary = {
        "query": args.query,
        "llm_available": llm.is_available(),
        "elapsed_sec": round(dt, 1),
        "intent": intent,
        "candidates_count": len(candidates),
        "analyses_count": len(state.get("analyses") or []),
        "ranked": [{"code": r["code"], "name": r.get("name"), "score": r["score"],
                    "reasons": r.get("reasons")} for r in ranked],
        "grounding": ground,
        "degraded": degraded,
        "report_len": len(report),
        "notes": state.get("notes", []),
        "report_md": report,
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return 0

    print(f"===== 选股演示 | query={args.query!r} | LLM={llm.is_available()} | 耗时 {dt:.1f}s =====")
    print(f"\n[意图] {json.dumps(intent, ensure_ascii=False)}")
    print(f"\n[候选池] {len(candidates)} 只 -> {[c['code'] for c in candidates[:10]]}")
    print(f"\n[深度分析] {len(state.get('analyses') or [])} 只")
    print(f"\n[打分排序 Top]")
    for r in ranked:
        print(f"   {r['code']} {r.get('name')}  score={r['score']}  {'; '.join(r.get('reasons', []))}")
    print(f"\n[数值 grounding 自检] {json.dumps(ground, ensure_ascii=False)}")
    print(f"\n[降级] {degraded}")
    if state.get("notes"):
        print(f"[过程说明] {state['notes']}")
    print("\n===== 报告 =====\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
