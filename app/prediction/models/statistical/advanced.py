"""统计进阶模型：ARIMA(收益)、GARCH/EGARCH(波动)、HMM(市场状态)。

均为可选依赖，缺库/样本不足时 available=False 并给原因，绝不抛异常、绝不伪造。
这些是「模型竞技场」的对照项：ARIMA 给收益点预测，GARCH/EGARCH 给条件波动率，
HMM 给市场状态概率；不作为默认区间来源（默认区间来自 Monte Carlo / ML 分位）。
"""
from __future__ import annotations

import numpy as np


def _logret(df):
    return np.log(df["close"]).diff().dropna().values


def run_arima(df, order=(1, 0, 1)):
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except Exception as e:
        return {"available": False, "error": "statsmodels 未安装: %s" % e}
    try:
        r = _logret(df)
        if len(r) < 60:
            return {"available": False, "error": "样本不足(<60)"}
        m = ARIMA(r, order=order).fit()
        fc = float(m.forecast(1)[0])
        cur = float(df["close"].iloc[-1])
        return {"available": True, "next_logret": round(fc, 6),
                "next_close": round(cur * float(np.exp(fc)), 3),
                "aic": round(float(m.aic), 3), "order": list(order)}
    except Exception as e:
        return {"available": False, "error": "%s: %s" % (type(e).__name__, e)}


def _garch(df, kind):
    try:
        from arch import arch_model
    except Exception as e:
        return {"available": False, "error": "arch 未安装: %s" % e}
    try:
        r = _logret(df) * 100.0  # arch 用百分比收益
        if len(r) < 100:
            return {"available": False, "error": "样本不足(<100)"}
        if kind == "EGARCH":
            am = arch_model(r, vol="EGARCH", p=1, o=1, q=1, dist="normal")
        else:
            am = arch_model(r, vol="Garch", p=1, q=1, dist="normal")
        res = am.fit(disp="off")
        fc = res.forecast(horizon=1)
        cond_vol_pct = float(np.sqrt(fc.variance.values[-1, 0]))
        return {"available": True, "cond_vol_pct": round(cond_vol_pct, 4),
                "annualized_vol": round(cond_vol_pct * np.sqrt(252) / 100.0, 4),
                "model": kind}
    except Exception as e:
        return {"available": False, "error": "%s: %s" % (type(e).__name__, e)}


def run_garch(df):
    return _garch(df, "GARCH")


def run_egarch(df):
    return _garch(df, "EGARCH")


def run_hmm(df, n_states=3):
    try:
        from hmmlearn.hmm import GaussianHMM
    except Exception as e:
        return {"available": False, "error": "hmmlearn 未安装: %s" % e}
    try:
        r = _logret(df)
        if len(r) < 120:
            return {"available": False, "error": "样本不足(<120)"}
        X = np.column_stack([r, np.abs(r)])
        m = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=80, random_state=42)
        m.fit(X)
        probs = m.predict_proba(X)[-1].tolist()
        return {"available": True, "state_probs": [round(p, 4) for p in probs],
                "n_states": n_states, "latest_state": int(np.argmax(probs))}
    except Exception as e:
        return {"available": False, "error": "%s: %s" % (type(e).__name__, e)}
