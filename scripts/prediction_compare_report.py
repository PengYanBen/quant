"""Stage2 · 真实数据样本外对比报告生成器（迭代5）。

对本地缓存的前复权日线（东方财富），用 app.prediction.backtest.compare.run_compare
在最近 N 交易日窗口上做多模型 head-to-head（simulated_mc / atr / naive / lightgbm /
xgboost / ensemble），汇总收盘 MAE 与「融合是否更优」的数据裁定，生成 Markdown 报告到
docs/stage2/comparison-report.md。

铁律：结论仅代表所测样本，不预设融合更优；无法证明就写"保留独立模型、不标记更优"。
"""
import sys
import os
import time
import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.prediction.backtest.compare import run_compare

# 均已在本地缓存中（>=3000 行）。可按需调整。
CODES = os.environ.get("REPORT_CODES", "000001,000858,000651").split(",")
DAYS = int(os.environ.get("REPORT_DAYS", "10"))
MC_SIMS = int(os.environ.get("REPORT_MC", "400"))
OUT = os.path.join(ROOT, "docs", "stage2", "comparison-report.md")


def fmt(x):
    return "-" if x is None else "%.4f" % x


def main():
    rows = []
    verdicts = []
    for code in CODES:
        code = code.strip()
        if not code:
            continue
        t0 = time.time()
        print("compare %s ..." % code)
        try:
            r = run_compare(code, days=DAYS, mc_sims=MC_SIMS)
        except Exception as e:  # noqa
            print("  FAILED: %s" % e)
            rows.append((code, {"error": str(e)}))
            continue
        if r.get("status") != "done":
            err = (r.get("metrics") or {}).get("error")
            print("  not done: %s" % err)
            rows.append((code, {"error": err or r.get("status")}))
            continue
        m = r["metrics"]
        rows.append((code, m))
        verdicts.append((code, m.get("_verdict", {})))
        print("  done in %.1fs" % (time.time() - t0))

    lines = []
    lines.append("# Stage2 · 真实数据样本外对比报告（融合 vs 独立 vs 基准）\n")
    lines.append("> 生成时间：%s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("> 数据源：本地缓存·东方财富前复权日线；窗口：最近 %d 交易日；指标：样本外 MAE（越低越好）。" % DAYS)
    lines.append("> 铁律：是否「融合更优」由数据裁定，不预设。\n")
    lines.append("## 一、汇总（收盘 close MAE）\n")
    lines.append("| 股票 | 交易日 | statistical_mc | lightgbm | xgboost | ensemble(融合) | naive | 最佳模型 | 融合更优? |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for code, m in rows:
        if m.get("error"):
            lines.append("| %s | - | - | - | - | - | - | - | 数据不可用：%s |" % (code, m["error"]))
            continue

        def cm(model):
            try:
                return m[model]["close"]["mae"]
            except Exception:
                return None
        v = (m.get("_verdict") or {}).get("close", {})
        fb = v.get("fusion_better")
        fb_s = "是(有证据)" if fb is True else ("否" if fb is False else "未定")
        wd = (m.get("_window") or {}).get("test_days")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            code, wd, fmt(cm("statistical_mc")), fmt(cm("lightgbm")), fmt(cm("xgboost")),
            fmt(cm("ensemble")), fmt(cm("naive")), v.get("best_model", "-"), fb_s))

    lines.append("\n## 二、逐股裁定结论（收盘）\n")
    for code, v in verdicts:
        lines.append("- **%s**：%s" % (code, v.get("close", {}).get("conclusion", "无 verdict")))

    lines.append("\n## 三、总体结论\n")
    fb_list = [v.get("close", {}).get("fusion_better") for _, v in verdicts]
    t = sum(1 for x in fb_list if x is True)
    f = sum(1 for x in fb_list if x is False)
    lines.append("- 统计：%d 只样本中，融合在收盘 MAE 上明确更优 **%d** 只、未更优 **%d** 只（其余数据不足）。" % (len(fb_list), t, f))
    if t > f:
        lines.append("- **结论：所测样本上融合在收盘 MAE 上多数更优，具备初步样本外证据；但仍需更大样本/更长窗口确认。**")
    else:
        lines.append("- **结论：所测样本上融合未能证明优于最佳独立模型 → 保留独立模型结果，不将融合标记为更优（符合 stage2.md 要求）。**")

    lines.append("\n## 四、局限\n")
    lines.append("- 短窗口、单股单独训练；未做训练池/预测池分离、交易日历/停牌精细处理；结论仅代表所测样本，不作全市场泛化。\n")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("REPORT WRITTEN -> %s" % OUT)


if __name__ == "__main__":
    main()
