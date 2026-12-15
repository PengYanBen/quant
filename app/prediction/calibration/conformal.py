"""滚动共形预测（Conformal Prediction）——区间校准脚手架（第一版）。

说明：第一版预测区间来自 Monte Carlo 经验分布；本模块提供「绝对残差分位」型
split-conformal 校准工具，供后续把经验区间替换为经历史误差校准的区间。
- 训练/校准数据时间必须严格分离（调用方保证只传入历史残差）。
- 不宣称非平稳市场具有无条件覆盖保证。

R5-P1-03 fail-closed：``widen_targets`` 扩张 P10/P90 后必须重新施加并校验交易价格边界，
缺规则/现价、finalize 异常或校验不通过时**拒绝**校准结果（抛 ``CalibrationError``），
绝不把未经验证的扩大区间返回供上层标记为 ``conformal_calibrated``。
"""
from __future__ import annotations

import math

import numpy as np


class CalibrationError(Exception):
    """共形校准失败（缺交易规则/现价、finalize 异常、校验不通过）——fail-closed。"""


def conformal_quantile(residuals, alpha: float = 0.20) -> float:
    """给定历史绝对残差，返回覆盖 1-alpha 的分位阈值（用于对称区间半宽）。"""
    r = np.abs(np.asarray(residuals, dtype=float))
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    # 有限样本修正分位
    n = r.size
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(r, q))


def rolling_conformal_width(residuals, alpha: float = 0.20, window: int = 120) -> float:
    """滚动窗口共形半宽（用最近 window 个残差）。"""
    r = list(residuals)[-window:]
    return conformal_quantile(r, alpha)



def nonconformity_scores(records):
    """records: list of (actual, lo, hi)；非一致性分数 = max(lo-actual, actual-hi)。

    >0 表示实际值落在 [lo,hi] 之外（越大越离谱），<=0 表示落入区间内。
    """
    import numpy as _np
    out = []
    for a, lo, hi in records:
        out.append(max(float(lo) - float(a), float(a) - float(hi)))
    return _np.asarray(out, dtype=float)


def conformal_qhat(records, alpha: float = 0.20):
    """split-conformal 半宽：给定校准集 (actual, lo, hi)，返回需向外扩 qhat 才达 1-alpha 覆盖。

    有限样本修正分位水平 ceil((n+1)*(1-alpha))/n；无有效样本返回 None。
    """
    import numpy as _np
    s = nonconformity_scores(records)
    s = s[_np.isfinite(s)]
    n = s.size
    if n == 0:
        return None
    level = min(1.0, _np.ceil((n + 1) * (1 - alpha)) / n)
    return float(max(0.0, _np.quantile(s, level)))


def calibrate_coverage(records, qhat):
    """在评估集上比较「名义」与「共形校准后」的覆盖率与区间宽度。"""
    if not records:
        return None
    nom = cov = 0
    w1 = w2 = 0.0
    for a, lo, hi in records:
        nom += 1 if lo <= a <= hi else 0
        cov += 1 if (lo - qhat) <= a <= (hi + qhat) else 0
        w1 += hi - lo
        w2 += (hi + qhat) - (lo - qhat)
    n = len(records)
    return {"n": n, "nominal_coverage": round(nom / n, 4),
            "calibrated_coverage": round(cov / n, 4),
            "nominal_width": round(w1 / n, 4), "calibrated_width": round(w2 / n, 4)}


_QKEYS = ("p10", "p25", "p50", "p75", "p90")


def _price_band(cur_close, rule):
    ref = cur_close
    rp = getattr(rule, "reference_price", None)
    if rp:
        try:
            ref = float(rp)
        except Exception:
            ref = cur_close
    if rule is not None and getattr(rule, "applies_limit", False) and ref:
        return ref * (1.0 - rule.limit_down_pct), ref * (1.0 + rule.limit_up_pct)
    return None, None


def _validate_targets(targets, cur_close, rule):
    """R5-P1-03：对校准后 targets 做严格校验（有限/单调/LOW≤CLOSE≤HIGH/价格带/interval 一致）。"""
    lo, hi = _price_band(cur_close, rule)
    for tgt in ("high", "low", "close"):
        d = targets.get(tgt)
        if not d:
            raise CalibrationError("校准结果缺少目标 %s" % tgt)
        prev = None
        for k in _QKEYS:
            v = d.get(k)
            if v is None or not math.isfinite(float(v)):
                raise CalibrationError("分位 %s.%s 缺失/非有限" % (tgt, k))
            fv = float(v)
            if prev is not None and fv < prev - 1e-6:
                raise CalibrationError("分位 %s 非单调(%s)" % (tgt, k))
            prev = fv
            if lo is not None and hi is not None and not (lo - 1e-6 <= fv <= hi + 1e-6):
                raise CalibrationError("分位 %s.%s=%.4f 超出涨跌停带[%.4f,%.4f]" % (tgt, k, fv, lo, hi))
        iv80 = d.get("interval_80")
        if iv80 is not None and (iv80[0] != d.get("p10") or iv80[1] != d.get("p90")):
            raise CalibrationError("interval_80 与 p10/p90 不一致 (%s)" % tgt)
    for k in _QKEYS:
        lo_v = (targets.get("low") or {}).get(k)
        cl_v = (targets.get("close") or {}).get(k)
        hi_v = (targets.get("high") or {}).get(k)
        if None in (lo_v, cl_v, hi_v):
            continue
        if not (float(lo_v) - 1e-6 <= float(cl_v) <= float(hi_v) + 1e-6):
            raise CalibrationError("一致性失败 %s: low<=close<=high" % k)


def widen_targets(targets, qhat_by_target, *, code=None, current_close=None,
                  trade_date=None, name=None, rule=None):
    """按每目标 qhat（如 {'close':{'80':x,...}}）向外扩 P10/P90，生成校准后 targets。

    R5-P1-03（fail-closed）：
      - 扩张 P10/P90 后必须能重新施加交易价格边界并做完整校验；
      - 缺 ``rule``（且无法由 code+current_close 构建）或 ``current_close`` 为 None -> 抛 CalibrationError；
      - 复用 models/_common.finalize_targets 施加涨跌停裁剪 + LOW≤CLOSE≤HIGH 一致性；
      - 任何异常或校验不通过 -> 抛 CalibrationError（调用方据此回退到已验证的名义区间）。
    """
    import copy as _copy
    if not targets:
        raise CalibrationError("无名义 targets，无法校准")
    if current_close is None:
        raise CalibrationError("缺少现价 current_close，无法验证校准区间")
    out = _copy.deepcopy(targets)
    for tgt, q in (qhat_by_target or {}).items():
        qv = q.get("80") if isinstance(q, dict) else q
        if qv is None:
            continue
        td = out.get(tgt)
        if not td:
            continue
        if td.get("p10") is not None:
            td["p10"] = round(td["p10"] - qv, 3)
        if td.get("p90") is not None:
            td["p90"] = round(td["p90"] + qv, 3)
        td["interval_80"] = [td.get("p10"), td.get("p90")]
        if "p25" in td and "p75" in td:
            td["interval_50"] = [td.get("p25"), td.get("p75")]
    _rule = rule
    if _rule is None and code is not None:
        try:
            from .. import security_status as _ss, trading_rules as _tr
            _status = _ss.get_status(code, trade_date=trade_date, name=name)
            _rule = _tr.get_rule(code, trade_date=trade_date,
                                 reference_price=current_close, status=_status)
        except Exception as e:
            raise CalibrationError("交易规则构建失败: %s" % type(e).__name__)
    if _rule is None:
        raise CalibrationError("缺少交易规则，无法验证校准区间（拒绝 fail-open）")
    try:
        from ..models._common import finalize_targets as _finalize
        out = _finalize(out, float(current_close), _rule)
    except Exception as e:
        raise CalibrationError("finalize 失败: %s: %s" % (type(e).__name__, e))
    _validate_targets(out, float(current_close), _rule)
    return out
