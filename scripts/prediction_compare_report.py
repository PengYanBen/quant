"""Stage2 · 真实数据样本外对比报告生成器（迭代6：更多股票 / 更长窗口 / 更多统计量）。

对本地缓存真实前复权日线，用 run_compare 在多只股票 × 更长窗口上做多模型 head-to-head，
输出：逐股明细、分行业汇总、总体均值统计、融合是否更优的数据裁定。
铁律：结论仅代表所测样本，不预设融合更优。
"""
import sys
import os
import time
import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.prediction.backtest.compare import run_compare

CODES = os.environ.get(
    "REPORT_CODES",
    "000001,000002,000651,000858,000725,600309,600585,601166").split(",")
DAYS = int(os.environ.get("REPORT_DAYS", "15"))
MC_SIMS = int(os.environ.get("REPORT_MC", "300"))
OUT = os.path.join(ROOT, "docs", "stage2", "comparison-report.md")

SECTOR = {
    "000001": "银行", "601166": "银行", "600036": "银行", "601398": "银行",
    "000002": "房地产", "600048": "房地产",
    "000651": "家电", "000333": "家电",
    "000858": "白酒", "600519": "白酒", "000568": "白酒",
    "000725": "面板/电子", "002415": "电子", "002475": "电子",
    "600309": "化工", "600585": "建材", "601857": "能源", "600028": "能源",
}
INDEPS = ["statistical_mc", "atr_baseline", "naive", "lightgbm", "xgboost"]
MODELS = INDEPS + ["ensemble"]


def fmt(x):
    return "-" if x is None else "%.4f" % x


def cm(m, model):
    try:
        return m[model]["close"]["mae"]
    except Exception:
        return None


def main():
    stocks = []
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
            stocks.append({"code": code, "error": str(e)})
            continue
        if r.get("status") != "done":
            err = (r.get("metrics") or {}).get("error")
            print("  not done: %s" % err)
            stocks.append({"code": code, "error": err or r.get("status")})
            continue
        m = r["metrics"]
        stocks.append({"code": code, "m": m, "v": m.get("_verdict", {}),
                       "window": (m.get("_window") or {}).get("test_days")})
        print("  done in %.1fs" % (time.time() - t0))

    valid = [s for s in stocks if "m" in s]

    # 各模型平均 close MAE
    model_mean = {}
    for mo in MODELS:
        vals = [cm(s["m"], mo) for s in valid if cm(s["m"], mo) is not None]
        model_mean[mo] = (sum(vals) / len(vals)) if vals else None

    # 逐股融合更优判定
    fb_counts = {"true": 0, "false": 0, "none": 0}
    for s in valid:
        fb = s["v"].get("close", {}).get("fusion_better")
        fb_counts["true" if fb is True else ("false" if fb is False else "none")] += 1

    # 分行业汇总
    sector_stats = {}
    for s in valid:
        sec = SECTOR.get(s["code"], "其他")
        d = sector_stats.setdefault(sec, {"n": 0, "fb_true": 0, "ens": [], "best_indep": []})
        d["n"] += 1
        if s["v"].get("close", {}).get("fusion_better") is True:
            d["fb_true"] += 1
        ens = cm(s["m"], "ensemble")
        if ens is not None:
            d["ens"].append(ens)
        indep_vals = [cm(s["m"], mo) for mo in INDEPS if cm(s["m"], mo) is not None]
        if indep_vals:
            d["best_indep"].append(min(indep_vals))

    # ---- 生成 Markdown ----
    lines = []
    lines.append("# Stage2 · 真实数据样本外对比报告（融合 vs 独立 vs 基准）\n")
    lines.append("> 生成时间：%s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("> 数据源：本地缓存·东方财富前复权日线；窗口：最近 %d 交易日；股票数：%d；指标：样本外 close MAE（越低越好）。" % (DAYS, len(valid)))
    lines.append("> 铁律：是否「融合更优」由数据裁定，不预设。\n")

    lines.append("## 一、逐股明细（收盘 close MAE）\n")
    lines.append("| 股票 | 行业 | 交易日 | statistical_mc | lightgbm | xgboost | ensemble(融合) | naive | 最佳模型 | 融合更优? |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in stocks:
        if s.get("error"):
            lines.append("| %s | %s | - | - | - | - | - | - | - | 数据不可用：%s |" % (s["code"], SECTOR.get(s["code"], "其他"), s["error"]))
            continue
        m = s["m"]
        v = s["v"].get("close", {})
        fb = v.get("fusion_better")
        fb_s = "是(有证据)" if fb is True else ("否" if fb is False else "未定")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            s["code"], SECTOR.get(s["code"], "其他"), s.get("window"),
            fmt(cm(m, "statistical_mc")), fmt(cm(m, "lightgbm")), fmt(cm(m, "xgboost")),
            fmt(cm(m, "ensemble")), fmt(cm(m, "naive")), v.get("best_model", "-"), fb_s))

    lines.append("\n## 二、分行业汇总\n")
    lines.append("| 行业 | 股票数 | 融合更优(是) | 平均 ensemble MAE | 平均最佳独立 MAE |")
    lines.append("|---|---|---|---|---|")
    for sec, d in sorted(sector_stats.items()):
        ens_avg = (sum(d["ens"]) / len(d["ens"])) if d["ens"] else None
        bi_avg = (sum(d["best_indep"]) / len(d["best_indep"])) if d["best_indep"] else None
        lines.append("| %s | %d | %d | %s | %s |" % (sec, d["n"], d["fb_true"], fmt(ens_avg), fmt(bi_avg)))

    lines.append("\n## 三、总体统计（跨 %d 只股票的平均 close MAE）\n" % len(valid))
    for mo in MODELS:
        lines.append("- %s：%s" % (mo, fmt(model_mean.get(mo))))
    lines.append("")
    lines.append("- 融合更优：**是 %d 只 / 否 %d 只 / 未定 %d 只**（共 %d 只）。" % (
        fb_counts["true"], fb_counts["false"], fb_counts["none"], len(valid)))
    ens_m = model_mean.get("ensemble")
    bi_vals = []
    for s in valid:
        vs = [cm(s["m"], mo) for mo in INDEPS if cm(s["m"], mo) is not None]
        if vs:
            bi_vals.append(min(vs))
    bi_m = (sum(bi_vals) / len(bi_vals)) if bi_vals else None
    if ens_m is not None and bi_m is not None:
        lines.append("- 平均 ensemble MAE = %s，平均「最佳独立模型」MAE = %s。" % (fmt(ens_m), fmt(bi_m)))
    lines.append("\n## 四、结论\n")
    if (ens_m is not None and bi_m is not None and ens_m < bi_m) and fb_counts["true"] > fb_counts["false"]:
        lines.append("- **所测样本上，融合在收盘 MAE 上整体更优并多数个股更优，具备初步样本外证据；仍需更大样本/更长窗口/样本外稳健性检验确认。**")
    else:
        lines.append("- **所测样本上，融合未能证明优于最佳独立模型（%d 只更优 vs %d 只未更优）→ 保留独立模型结果，不将融合标记为更优（符合 stage2.md 要求）。**" % (fb_counts["true"], fb_counts["false"]))
    lines.append("\n## 五、局限\n")
    lines.append("- 短窗口、单股单独训练（训练样本上限已限制以提速）；未做训练池/预测池分离、交易日历/停牌精细处理；结论仅代表所测样本，不作全市场泛化。")
    lines.append("- 报告为提速使用了较小的 tree 数与训练样本上限（可通过 PREDICTION_ML_N_EST / PREDICTION_ML_MAX_TRAIN 调整）。\n")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("REPORT WRITTEN -> %s" % OUT)


if __name__ == "__main__":
    main()
