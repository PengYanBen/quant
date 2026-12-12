#!/usr/bin/env python3
"""Phase 0 · 单票 PoC：工具 grounding 校验 +（可选）LLM 生成可解释报告。

用法（在项目根目录执行）：
    .venv/bin/python scripts/agent_poc/run_poc.py --code 600000
    .venv/bin/python scripts/agent_poc/run_poc.py --code 600000 --report    # 需已在 .env 配好 LLM

无 LLM 时：只跑工具 + 做数值 grounding 校验（工具输出 vs services.analyze 直取），
          并输出一份“数据版报告”，保证不空转。
有 LLM 时：额外用 langchain ``create_agent`` 让模型基于工具真实数据生成报告（禁止编造）。

验收线（Phase 0）：grounding 校验必须 PASS —— 报告中引用的指标数值与 /api/analyze 100% 一致。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import services                      # noqa: E402
from app.agent import config, llm, tools      # noqa: E402
from app.agent.prompts import DISCLAIMER, SYSTEM_PROMPT, SINGLE_STOCK_PROMPT  # noqa: E402


def _eq(a, b, tol: float = 1e-6) -> bool:
    if a is None and b is None:
        return True
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return a == b


def grounding_check(code: str) -> bool:
    """对比『工具 analyze_stock 输出』与『services.analyze 直取』的关键数值是否一致。"""
    print("=== [1] 工具调用 analyze_stock ===")
    t = tools.analyze_stock_impl(code)
    if not t.get("ok"):
        print("  ✗ 工具失败:", t.get("error"))
        return False
    data = t["data"]
    print(f"  股票: {data.get('name')} ({data.get('code')})  bars={data.get('bars')}  asof={t['meta'].get('asof')}")
    print(f"  最新指标: {json.dumps(data.get('latest'), ensure_ascii=False)}")
    print(f"  买卖研判: {(data.get('signals') or {}).get('recommendation')}  "
          f"net={(data.get('signals') or {}).get('net_score')}")

    print("\n=== [2] grounding 校验：工具数值 vs services.analyze 直取 ===")
    direct = services.analyze(code)
    if direct.get("error"):
        print("  ✗ 直取失败:", direct.get("error"))
        return False
    tl, dl = (data.get("latest") or {}), (direct.get("latest") or {})
    tsig, dsig = (data.get("signals") or {}), (direct.get("signals") or {})
    checks = []
    for k in ("DIF", "DEA", "MACD", "K", "D", "J"):
        checks.append((f"latest.{k}", tl.get(k), dl.get(k), _eq(tl.get(k), dl.get(k))))
    checks.append(("signals.recommendation", tsig.get("recommendation"),
                   dsig.get("recommendation"), tsig.get("recommendation") == dsig.get("recommendation")))
    checks.append(("signals.net_score", tsig.get("net_score"),
                   dsig.get("net_score"), _eq(tsig.get("net_score"), dsig.get("net_score"))))
    all_ok = True
    for name, tv, dv, ok in checks:
        flag = "✓" if ok else "✗"
        all_ok = all_ok and ok
        print(f"  {flag} {name:28s} tool={tv!r:<14} direct={dv!r}")
    print(f"\n  结果: {'✅ PASS 数值 grounding 一致' if all_ok else '❌ FAIL 存在不一致'}")
    return all_ok


def data_report(code: str) -> str:
    """无 LLM 的数据版报告：纯引用工具数据。"""
    t = tools.analyze_stock_impl(code)
    q = tools.get_quote_impl(code)
    if not t.get("ok"):
        return f"无法生成报告：{t.get('error')}"
    d = t["data"]
    name, latest = d.get("name"), (d.get("latest") or {})
    sig = d.get("signals") or {}
    chip = d.get("chip_stats") or {}
    quote = q.get("data") or {}
    lines = [
        f"## {name}（{code}）单票分析（数据版·无 LLM）",
        "",
        f"- 最新价: {quote.get('price')}  涨跌幅: {quote.get('pct_chg')}%  "
        f"PE: {quote.get('pe')}  PB: {quote.get('pb')}  行业: {quote.get('industry')}",
        f"- 指标: DIF={latest.get('DIF')} DEA={latest.get('DEA')} MACD={latest.get('MACD')} "
        f"K={latest.get('K')} D={latest.get('D')} J={latest.get('J')}",
        f"- 买卖研判: {sig.get('recommendation')}（买分 {sig.get('buy_score')} / 卖分 {sig.get('sell_score')} / 净分 {sig.get('net_score')}）",
        f"- 筹码: 获利比例 {chip.get('profit_ratio')}%  平均成本 {chip.get('avg_cost')}  "
        f"90%成本区间 {chip.get('cost_90')}",
        f"- 数据来源: {t['meta'].get('source')}  asof {t['meta'].get('asof')}",
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


def llm_report(code: str) -> bool:
    """有 LLM 时：用 langchain create_agent 让模型基于工具真实数据生成报告。"""
    if not llm.is_available():
        print("\n[LLM] 未配置，跳过 LLM 报告。请在 .env 设置 AGENT_LLM_BASE_URL / AGENT_LLM_API_KEY 后重试。")
        return False
    try:
        from langchain.agents import create_agent
    except Exception as e:  # pragma: no cover
        print("\n[LLM] create_agent 不可用:", e)
        return False
    try:
        name = services.stock_name(code)
        model = llm.get_llm(strong=True)
        agent = create_agent(model=model, tools=tools.CORE_TOOLS, system_prompt=SYSTEM_PROMPT)
        prompt = SINGLE_STOCK_PROMPT.format(code=code, name=name)
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})
        msgs = result.get("messages", []) if isinstance(result, dict) else []
        content = ""
        for m in reversed(msgs):
            c = getattr(m, "content", None) or (m.get("content") if isinstance(m, dict) else None)
            if c:
                content = c if isinstance(c, str) else str(c)
                break
        print("\n=== [3] LLM 生成的可解释报告 ===")
        print(content or "(模型未返回文本)")
        return True
    except Exception as e:  # noqa
        print("\n[LLM] 生成失败:", e)
        return False


def main():
    ap = argparse.ArgumentParser(description="Phase 0 单票 PoC")
    ap.add_argument("--code", default="600000", help="6 位股票代码")
    ap.add_argument("--report", action="store_true", help="尝试用 LLM 生成可解释报告（需配置 LLM）")
    args = ap.parse_args()

    print(f"===== Phase 0 PoC | code={args.code} | LLM configured={llm.is_available()} =====\n")
    ok = grounding_check(args.code)

    print("\n=== 数据版报告 ===")
    print(data_report(args.code))

    if args.report:
        llm_report(args.code)

    print("\n===== 完成 =====")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
