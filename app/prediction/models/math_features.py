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
                        "mf_hmm_p0", "mf_hmm_p1", "mf_hmm_p2"]
_NAN = {c: np.nan for c in MATH_FEATURE_COLUMNS}


def _fit_point(logret: np.ndarray) -> dict:
    """在截至当前的 log 收益序列上拟合各统计模型，返回该点的数学特征（失败项为 NaN）。"""
    out = dict(_NAN)
    r = logret[np.isfinite(logret)]
    if r.size < 120:
        return out
    win = r[-250:]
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
        p = hm.predict_proba(X)[-1]
        out["mf_hmm_p0"], out["mf_hmm_p1"], out["mf_hmm_p2"] = float(p[0]), float(p[1]), float(p[2])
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
    last = None
    for t in range(n):
        need = (t % step == 0) or (last is None)
        if need and np.isfinite(lr[:t + 1]).sum() >= 120:
            last = _fit_point(lr[:t + 1])
        if last is not None:
            for c in MATH_FEATURE_COLUMNS:
                cols[c][t] = last[c]
    return pd.DataFrame(cols, index=d.index)
