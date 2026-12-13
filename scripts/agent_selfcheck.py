#!/usr/bin/env python3
"""Phase 5 · 无 LLM 自检 / 模拟测试框架。

目的：在**不配置任何 LLM** 的情况下，验证智能选股 Agent 的核心链路可用并可自证：
  1) 依赖与配置自检（模块可导入、LLM 是否配置）
  2) 选股主链（无 LLM 降级）：意图 -> 候选 -> narrow -> 逐票分析 -> 打分 -> 数据版报告；校验 grounding
  3) walk-forward 评估（纯本地）：含交易成本 gross/net、市场基准
  4) 深度研究（无 LLM 编排降级）：子代理写虚拟文件 + 数据版综合报告
  5) 运行时加固：并发/限流/审计 + 审计日志轮转字段

输出 PASS/FAIL 汇总表 + 可选 JSON；退出码 0=全部通过。

用法（项目根目录）：
    .venv/bin/python scripts/agent_selfcheck.py
    .venv/bin/python scripts/agent_selfcheck.py --json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description="Phase 5 无 LLM 自检")
    ap.add_argument("--json", action="store_true", help="输出 JSON 摘要")
    args = ap.parse_args()
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    # 1) imports / config
    try:
        from app.agent import config, llm, runtime, evaluation  # noqa
        from app.agent.graph import run_select  # noqa
        from app.agent import deep_agent  # noqa
        add("imports", True, "agent modules import OK; llm_configured=%s (无 LLM 也能跑降级)" % llm.is_available())
    except Exception as e:  # noqa
        add("imports", False, repr(e))
        return _emit(checks, args.json)

    # 5) runtime（并发/限流/审计 + 轮转字段）
    try:
        r = runtime.report()
        ok = ("audit_max_bytes" in r and "audit_backups" in r and r.get("max_concurrency", 0) >= 1
              and r.get("rate_max", 0) >= 1)
        add("runtime", ok, json.dumps({k: r.get(k) for k in
                                       ("max_concurrency", "rate_max", "rate_window_sec",
                                        "audit_max_bytes", "audit_backups")}, ensure_ascii=False))
    except Exception as e:  # noqa
        add("runtime", False, repr(e))

    # 2) 选股主链（无 LLM 降级）
    try:
        t = time.time()
        st = run_select("帮我找低估值、涨幅居前的银行股")
        ground = st.get("grounding") or {}
        ok = (bool((st.get("report") or "").strip())
              and ground.get("ratio", 0) >= 0.9
              and (st.get("ranked") is not None))
        add("select_no_llm", ok,
            "degraded=%s grounding=%s ranked=%d analyses=%d report_len=%d elapsed=%.1fs" % (
                st.get("degraded"), ground.get("ratio"), len(st.get("ranked") or []),
                len(st.get("analyses") or []), len(st.get("report") or ""), time.time() - t))
    except Exception as e:  # noqa
        add("select_no_llm", False, repr(e))

    # 3) 评估（含交易成本 gross/net + 市场基准）
    try:
        t = time.time()
        res = evaluation.eval_walkforward(cost_bps=15)
        R = res.get("results") or {}
        comp = R.get("composite", {})
        ok = (res.get("n_periods", 0) > 0 and "composite" in R
              and comp.get("net_cum_ret_pct") is not None and bool(res.get("market_benchmark")))
        add("eval_cost", ok,
            "n_periods=%s market=%s composite gross%%=%s net%%=%s cost_bps=%s elapsed=%.1fs" % (
                res.get("n_periods"), res.get("market_benchmark"), comp.get("cum_ret_pct"),
                comp.get("net_cum_ret_pct"), res.get("cost_bps"), time.time() - t))
    except Exception as e:  # noqa
        add("eval_cost", False, repr(e))

    # 4) 深度研究（无 LLM 编排降级）
    try:
        t = time.time()
        rr = deep_agent.run_research("对比 600519 和 000858 的技术面与风险")
        ok = bool((rr.get("report") or "").strip()) and len(rr.get("files") or []) > 0
        add("research_no_llm", ok,
            "degraded=%s files=%d report_len=%d elapsed=%.1fs" % (
                rr.get("degraded"), len(rr.get("files") or []), len(rr.get("report") or ""), time.time() - t))
    except Exception as e:  # noqa
        add("research_no_llm", False, repr(e))

    return _emit(checks, args.json)


def _emit(checks, as_json):
    all_ok = all(c["pass"] for c in checks)
    if as_json:
        print(json.dumps({"all_pass": all_ok, "checks": checks}, ensure_ascii=False, indent=2))
    else:
        print("=" * 68)
        print("  Phase 5 · 无 LLM 自检 / 模拟测试")
        print("=" * 68)
        for c in checks:
            print("[%s] %-16s %s" % ("PASS" if c["pass"] else "FAIL", c["name"], c["detail"]))
        print("-" * 68)
        print("结果：", "全部 PASS ✅" if all_ok else "存在 FAIL ❌")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
