"""P2-01：因果滚动「数学统计特征」——把 ARIMA/GARCH/EGARCH/HMM 的输出注入机器学习特征。

严格无未来泄漏：第 t 行的数学特征只用 [0..t] 的数据；按 `step` 周期在「截至当前行」的滚动窗口上
重新拟合，其余行向前填充（forward-fill）。这样每个历史时点只用该时点可计算的统计模型输出。

成本控制：step（默认 20）控制重算频率，window（默认 250）控制单次拟合样本量。
缺库/拟合失败 -> 该点对应列为 NaN（不伪造、不中断）。默认关闭（config.PREDICTION_USE_MATH_FEATURES），
因其对长历史逐点拟合成本较高；推荐用 scripts/math_feature_compare.py 先做“纯技术 vs 数学增强”样本外对比。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MATH_FEATURE_COLUMNS = ["mf_arima_mu", "mf_garch_vol", "mf_egarch_vol",
                        "mf_hmm_p0", "mf_hmm_p1", "mf_hmm_p2",
                        "mf_hmm_mapping_similarity"]
_NAN = {c: np.nan for c in MATH_FEATURE_COLUMNS}


def _fit_point(logret: np.ndarray, window: int = 250, previous_profile=None) -> dict:
    """在截至当前的 log 收益序列上拟合各统计模型，返回该点的数学特征（失败项为 NaN）。

    P2-03：window 由 build_math_features 显式传入（不再固定 250）；win 取其最近 window 个样本。
    """
    out = dict(_NAN)
    r = logret[np.isfinite(logret)]
    window = max(30, int(window))
    if r.size < 120:
        return out
    win = r[-window:]
    if win.size < 60:
        return out
    try:
        from statsmodels.tsa.arima.model import ARIMA
        m = ARIMA(win, order=(1, 0, 1)).fit()
        out["mf_arima_mu"] = float(m.forecast(1)[0])
    except Exception:
        pass
    try:
        from arch import arch_model
        rr = win * 100.0
        for kind, key in (("Garch", "mf_garch_vol"), ("EGARCH", "mf_egarch_vol")):
            try:
                if kind == "EGARCH":
                    am = arch_model(rr, vol="EGARCH", p=1, o=1, q=1, dist="normal")
                else:
                    am = arch_model(rr, vol="Garch", p=1, q=1, dist="normal")
                res = am.fit(disp="off")
                fc = res.forecast(horizon=1)
                out[key] = float(np.sqrt(fc.variance.values[-1, 0]))
            except Exception:
                pass
    except Exception:
        pass
    try:
        from hmmlearn.hmm import GaussianHMM
        X = np.column_stack([win, np.abs(win)])
        hm = GaussianHMM(n_components=3, covariance_type="diag", n_iter=50, random_state=42)
        hm.fit(X)
        states = hm.predict(X)
        # P2-03：按「状态条件波动率」对隐状态稳定排序（p0=低波动,p1=中,p2=高），
        # 避免每次重拟合 state 编号置换导致同名特征语义漂移。
        vol_by_state = {}
        for _s in range(3):
            _mask = states == _s
            if int(_mask.sum()) < 5:
                vol_by_state = None
                break
            vol_by_state[_s] = float(np.std(win[_mask]))
        if vol_by_state is not None and len(set(round(v, 12) for v in vol_by_state.values())) == 3:
            profile = {
                s: {
                    "mean": float(np.mean(win[states == s])) if int((states == s).sum()) else 0.0,
                    "vol": vol_by_state[s],
                    "share": float(np.mean(states == s)),
                }
                for s in range(3)
            }
            order = sorted(vol_by_state, key=lambda s: vol_by_state[s])
            if previous_profile:
                import itertools
                # R5-P2-04：对 mean/vol 标准化后再比较（避免原始日收益量级导致相似度虚高）
                _vols = [profile[s]["vol"] for s in range(3)] + [previous_profile[i]["vol"] for i in range(3)]
                _means = [profile[s]["mean"] for s in range(3)] + [previous_profile[i]["mean"] for i in range(3)]
                _vs = float(np.std(_vols)) or (abs(float(np.mean(_vols))) * 0.01 + 1e-9)
                _ms = float(np.std(_means)) or (abs(float(np.mean(_means))) * 0.01 + 1e-9)
                best_order = None
                best_cost = float("inf")
                for candidate in itertools.permutations(range(3)):
                    cost = 0.0
                    for i in range(3):
                        dv = (profile[candidate[i]]["vol"] - previous_profile[i]["vol"]) / _vs
                        dm = (profile[candidate[i]]["mean"] - previous_profile[i]["mean"]) / _ms
                        cost += dv * dv + dm * dm
                    if cost < best_cost:
                        best_cost = cost
                        best_order = candidate
                if best_order is not None:
                    order = list(best_order)
                # 归一化距离 -> 相似度分数（语义明确：值越小越不像，非“置信度”）
                out["mf_hmm_mapping_similarity"] = float(1.0 / (1.0 + best_cost / 6.0))
            # 首次拟合（无 previous_profile）：不输出相似度（保持 NaN），不臆造“置信度=1”
            p = hm.predict_proba(X)[-1]
            out["mf_hmm_p0"] = float(p[order[0]])
            out["mf_hmm_p1"] = float(p[order[1]])
            out["mf_hmm_p2"] = float(p[order[2]])
            out["_hmm_profile"] = [profile[s] for s in order]
        # 无法可靠匹配（样本过少/波动率并列）-> 保持 NaN，不静默错配
    except Exception:
        pass
    return out


def build_math_features(df: pd.DataFrame, step: int = 20, window: int = 250) -> pd.DataFrame:
    """返回与 df.index 对齐的因果滚动数学特征 DataFrame（列见 MATH_FEATURE_COLUMNS）。"""
    d = df.reset_index(drop=True)
    close = pd.to_numeric(d["close"], errors="coerce")
    lr = np.log(close).diff().values
    n = len(d)
    cols = {c: np.full(n, np.nan) for c in MATH_FEATURE_COLUMNS}
    step = max(1, int(step))
    window = max(30, int(window))
    last = None
    previous_profile = None
    for t in range(n):
        need = (t % step == 0) or (last is None)
        if need and np.isfinite(lr[:t + 1]).sum() >= 120:
            last = _fit_point(lr[:t + 1], window, previous_profile=previous_profile)
            previous_profile = last.pop("_hmm_profile", previous_profile)
        if last is not None:
            for c in MATH_FEATURE_COLUMNS:
                cols[c][t] = last[c]
    return pd.DataFrame(cols, index=d.index)
