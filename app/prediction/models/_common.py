"""模型层公共工具：分位数组装 + 单调性重排 + LOW<=CLOSE<=HIGH 一致性 + 统一涨跌停约束。

P1-03：所有模型（统计/ML/融合）最终都经过 finalize_targets 施加同一交易规则约束。
P1-05：ML 分位数分别训练可能交叉，build_price_targets 做单调重排；交叉幅度超阈值则抛出
       QuantileCrossError，由调用方标记可用性（不静默修正）。
"""
from __future__ import annotations

import numpy as np

QL = (0.10, 0.25, 0.50, 0.75, 0.90)
QKEYS = ("p10", "p25", "p50", "p75", "p90")


class QuantileCrossError(ValueError):
    """分位数交叉幅度超过阈值，模型结果不可信。"""


def _fix_consistency(d_by_target: dict) -> dict:
    """同一分位下强制 LOW<=CLOSE<=HIGH，并回填 interval_80/50。"""
    for k in QKEYS:
        hi, cl, lo = d_by_target["high"][k], d_by_target["close"][k], d_by_target["low"][k]
        cl2 = min(max(cl, lo), hi)
        hi2 = max(hi, cl2)
        lo2 = min(lo, cl2)
        d_by_target["high"][k], d_by_target["close"][k], d_by_target["low"][k] = hi2, cl2, lo2
    for tgt in d_by_target:
        d = d_by_target[tgt]
        d["interval_80"] = [d["p10"], d["p90"]]
        d["interval_50"] = [d["p25"], d["p75"]]
    return d_by_target


def finalize_targets(d_by_target: dict, cur_close: float, rule=None) -> dict:
    """对 {tgt:{p10..p90}} 统一施加涨跌停约束(clip) + LOW<=CLOSE<=HIGH 一致性修正。

    这是 P1-03 的统一后处理器：统计、ML、融合结果都走这里，避免"统计截断、ML/融合不截断"。
    P1-03：价格边界优先用 rule.reference_price（存在且有效时），否则回退 cur_close；
           一致性修正后再裁一次边界，确保修正过程不越界。
    """
    ref = cur_close
    if rule is not None:
        rp = getattr(rule, "reference_price", None)
        if rp:
            try:
                ref = float(rp)
            except Exception:
                ref = cur_close
    lo = hi = None
    if rule is not None and getattr(rule, "applies_limit", False) and ref:
        lo = ref * (1.0 - rule.limit_down_pct)
        hi = ref * (1.0 + rule.limit_up_pct)
    out = {}
    for tgt in ("high", "low", "close"):
        if tgt not in d_by_target:
            continue
        d = d_by_target[tgt]
        nd = {}
        for k in QKEYS:
            v = d.get(k)
            if v is None:
                nd[k] = None
                continue
            v = float(v)
            if lo is not None and hi is not None:
                v = min(max(v, lo), hi)
            nd[k] = round(v, 3)
        out[tgt] = nd
    out = _fix_consistency(out)
    if lo is not None and hi is not None:
        for tgt in out:
            for k in QKEYS:
                v = out[tgt].get(k)
                if v is not None:
                    out[tgt][k] = round(min(max(float(v), lo), hi), 3)
            out[tgt]["interval_80"] = [out[tgt].get("p10"), out[tgt].get("p90")]
            out[tgt]["interval_50"] = [out[tgt].get("p25"), out[tgt].get("p75")]
    return out


def build_price_targets(preds_logret: dict, cur_close: float, rule=None, cross_tol=None):
    """{tgt:{q:logret}} -> ({tgt:{p10..p90,interval}}, check_meta)。

    含：各目标分位数单调重排（P1-05）+ 交叉超阈值抛异常 + 统一涨跌停约束 + 一致性修正。
    """
    raw = {}
    max_viol = 0.0
    rearranged = False
    base = max(abs(float(cur_close)), 1e-9)

    for tgt in ("high", "low", "close"):
        qmap = preds_logret[tgt]
        prices = [float(cur_close * np.exp(qmap[q])) for q in QL]
        # 检测并记录交叉幅度（相对现价）
        viol_here = any(prices[i] < prices[i - 1] for i in range(1, len(prices)))
        if viol_here:
            rearranged = True
            for i in range(1, len(prices)):
                if prices[i] < prices[i - 1]:
                    max_viol = max(max_viol, (prices[i - 1] - prices[i]) / base)
            prices = sorted(prices)  # 单调重排(rearrangement)
        raw[tgt] = {k: round(v, 3) for k, v in zip(QKEYS, prices)}

    meta = {"rearranged": bool(rearranged), "max_violation": round(max_viol, 6)}
    if cross_tol is not None and max_viol > float(cross_tol):
        raise QuantileCrossError(
            "分位数交叉幅度 %.4f 超过阈值 %.4f（模型结果不可信，已标记不可用）"
            % (max_viol, float(cross_tol)))
    return finalize_targets(raw, cur_close, rule), meta


def assemble_targets(preds_logret: dict, cur_close: float, rule=None) -> dict:
    """向后兼容：只返回 targets（内部走 build_price_targets，不做严重交叉抛错）。"""
    targets, _ = build_price_targets(preds_logret, cur_close, rule=rule)
    return targets


def blend_targets(model_targets: dict, weights: dict) -> dict:
    """按权重对各模型的分位价格做加权平均，再一致性修正。

    注意（P2-02）：这是"分位数点预测的加权"，不是严格的概率分布混合；
    0.5*Q_A(0.1)+0.5*Q_B(0.1) 一般不等于两分布 50/50 mixture 的 10% 分位。命名与文案须如实。
    """
    total = sum(weights.get(m, 0.0) for m in model_targets) or 1.0
    out = {}
    for tgt in ("high", "low", "close"):
        d = {}
        for k in QKEYS:
            s = sum(model_targets[m][tgt][k] * weights.get(m, 0.0) for m in model_targets)
            d[k] = round(s / total, 3)
        out[tgt] = d
    return _fix_consistency(out)



def quantiles_to_samples(qmap: dict, n: int = 2000, cur_close=None):
    """由分位点 {p10..p90} 反推价格样本（单调分段线性逆CDF + 尾部外推）。

    用于把「只给分位点」的模型（LightGBM/XGBoost 分位回归）转成可用于「样本级分布混合」
    的样本集。样本缺失返回 None。尾部按 (p90-p10)*0.5 外推到 0/1 分位，避免边界截断。
    """
    ks = ("p10", "p25", "p50", "p75", "p90")
    vals = []
    for k in ks:
        v = qmap.get(k)
        if v is None:
            return None
        vals.append(float(v))
    for i in range(1, len(vals)):
        if vals[i] < vals[i - 1]:
            vals[i] = vals[i - 1]
    spread = max(vals[-1] - vals[0], 1e-6)
    xs = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
    ys = [vals[0] - 0.5 * spread] + vals + [vals[-1] + 0.5 * spread]
    u = np.random.default_rng(12345).random(int(n))
    return np.interp(u, xs, ys)
