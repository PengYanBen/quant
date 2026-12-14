"""Stage2 · 真实数据样本外对比报告生成器（代码审查 P1-08 后：NMAE + 探索性标注）。

对本地缓存真实前复权日线，用 run_compare 在多只股票 × 窗口上做多模型 head-to-head。
输出：逐股明细、分行业汇总、总体统计（以 NMAE 为主，跨股票可比）、融合裁定。
方法论修订（P1-08）：
  - 融合优劣以「预指定独立基准」(PREDICTION_REFERENCE_MODEL，默认 statistical_mc) 为对照，
    不在测试窗口上挑“最佳独立模型”再做比较（规避选择偏差）；
  - 跨股票总体统计使用 NMAE（分母=平均绝对真实价，去除价格尺度），不直接平均人民币 MAE；
  - 本报告为探索性小样本，结论仅代表所测样本，不作全市场泛化或统计证据。
铁律：不预设融合更优。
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


def met(m, model, tgt, key):
    try:
        return m[model][tgt].get(key)
    except Exception:
        return None


def cm(m, model):
    return met(m, model, "close", "mae")


def cnmae(m, model):
    return met(m, model, "close", "nmae")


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
        if r.get("status") not in ("done", "incomplete"):
            err = (r.get("metrics") or {}).get("error")
            print("  not done: %s" % err)
            stocks.append({"code": code, "error": err or r.get("status")})
            continue
        m = r["metrics"]
        stocks.append({"code": code, "m": m, "v": m.get("_verdict", {}),
                       "window": (m.get("_window") or {}).get("planned_days"),
                       "status": r.get("status")})
        print("  done in %.1fs (%s)" % (time.time() - t0, r.get("status")))

    valid = [s for s in stocks if "m" in s]

    # 各模型平均 close NMAE（跨股票可比）与平均 close MAE（仅参考，受价格尺度影响）
    nmae_mean, mae_mean = {}, {}
    for mo in MODELS:
        nv = [cnmae(s["m"], mo) for s in valid if cnmae(s["m"], mo) is not None]
        mv = [cm(s["m"], mo) for s in valid if cm(s["m"], mo) is not None]
        nmae_mean[mo] = (sum(nv) / len(nv)) if nv else None
        mae_mean[mo] = (sum(mv) / len(mv)) if mv else None

    fb_counts = {"true": 0, "false": 0, "none": 0}
    for s in valid:
        fb = s["v"].get("close", {}).get("fusion_better")
        fb_counts["true" if fb is True else ("false" if fb is False else "none")] += 1

    sector_stats = {}
    for s in valid:
        sec = SECTOR.get(s["code"], "其他")
        d = sector_stats.setdefault(sec, {"n": 0, "fb_true": 0, "ens": [], "ref": []})
        d["n"] += 1
        if s["v"].get("close", {}).get("fusion_better") is True:
            d["fb_true"] += 1
        en = cnmae(s["m"], "ensemble")
        if en is not None:
            d["ens"].append(en)
        rv = cnmae(s["m"], "statistical_mc")
        if rv is not None:
            d["ref"].append(rv)

    lines = []
    lines.append("# Stage2 · 真实数据样本外对比报告（探索性小样本）\n")
    lines.append("> 生成时间：%s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    lines.append("> 数据源：本地缓存·东方财富前复权日线；窗口：最近 %d 交易日；股票数：%d。" % (DAYS, len(valid)))
    lines.append("> 指标：样本外 **NMAE**（=MAE/平均绝对真实价，跨股票可比；越低越好）；close MAE 仅作参考（受价格尺度影响）。")
    lines.append("> **本报告为探索性小样本，禁止作为模型优劣的统计证据或全市场泛化结论。**\n")
    lines.append("> 方法论（P1-08 修订）：融合优劣以「预指定独立基准 statistical_mc」为对照，不在测试窗口上挑最佳独立模型（规避选择偏差）；跨股票不直接平均人民币 MAE。\n")

    lines.append("## 一、逐股明细（收盘 close）\n")
    lines.append("| 股票 | 行业 | 计划日 | statistical_mc | lightgbm | xgboost | ensemble(融合) | 状态 | 融合更优? |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s in stocks:
        if s.get("error"):
            lines.append("| %s | %s | - | - | - | - | - | 数据不可用：%s | - |" % (
                s["code"], SECTOR.get(s["code"], "其他"), s["error"]))
            continue
        m = s["m"]; v = s["v"].get("close", {})
        fb = v.get("fusion_better")
        fb_s = "是" if fb is True else ("否" if fb is False else "未定")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            s["code"], SECTOR.get(s["code"], "其他"), s.get("window"),
            fmt(cnmae(m, "statistical_mc")), fmt(cnmae(m, "lightgbm")), fmt(cnmae(m, "xgboost")),
            fmt(cnmae(m, "ensemble")), s.get("status"), fb_s))

    lines.append("\n## 二、分行业汇总（close NMAE）\n")
    lines.append("| 行业 | 股票数 | 融合更优(是) | 平均 ensemble NMAE | 平均参照基准 NMAE |")
    lines.append("|---|---|---|---|---|")
    for sec, d in sorted(sector_stats.items()):
        en = (sum(d["ens"]) / len(d["ens"])) if d["ens"] else None
        rf = (sum(d["ref"]) / len(d["ref"])) if d["ref"] else None
        lines.append("| %s | %d | %d | %s | %s |" % (sec, d["n"], d["fb_true"], fmt(en), fmt(rf)))

    lines.append("\n## 三、总体统计（跨 %d 只股票）\n" % len(valid))
    lines.append("| 模型 | 平均 close NMAE(跨股票可比) | 平均 close MAE(仅参考) |")
    lines.append("|---|---|---|")
    for mo in MODELS:
        lines.append("| %s | %s | %s |" % (mo, fmt(nmae_mean.get(mo)), fmt(mae_mean.get(mo))))
    lines.append("")
    lines.append("- 融合更优：**是 %d 只 / 否 %d 只 / 未定 %d 只**（共 %d 只）。" % (
        fb_counts["true"], fb_counts["false"], fb_counts["none"], len(valid)))

    lines.append("\n## 四、结论\n")
    ens_n, ref_n = nmae_mean.get("ensemble"), nmae_mean.get("statistical_mc")
    if (ens_n is not None and ref_n is not None and ens_n < ref_n) and fb_counts["true"] > fb_counts["false"]:
        lines.append("- 所测样本上，融合在 close NMAE 上整体略优且多数个股更优；仅为探索性小样本信号，需更大样本/更长窗口确认，暂不设为默认主模型。")
    else:
        lines.append("- **所测样本上，融合未能证明优于独立基准（是 %d / 否 %d）→ 保留独立模型结果，不将融合标记为更优（符合 stage2.md）。**" % (
            fb_counts["true"], fb_counts["false"]))
    lines.append("\n## 五、局限\n")
    lines.append("- 短窗口、单股单独训练；未做训练池/预测池分离、交易日历/停牌精细处理；仅日线口径；结论仅代表所测样本。")
    lines.append("- 报告为提速使用较小 tree 数与训练样本上限（PREDICTION_ML_N_EST / PREDICTION_ML_MAX_TRAIN 可调）。")
    lines.append("- 融合为“分位数点预测的加权”（非严格分布混合）；区间为名义 P10–P90（未经共形校准）。\n")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("REPORT WRITTEN -> %s" % OUT)


if __name__ == "__main__":
    main()
