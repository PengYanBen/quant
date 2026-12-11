"""Buy/Sell signal rules derived from indicator thresholds, per the product spec.

Each rule reads the *last bar* of an indicator and returns a signal dict:
    {"indicator","signal": "buy"|"sell"|"neutral","score": int, "reason": str}
Thresholds follow the user's specification (KDJ/RSI/CCI/CR/WR/VR).
"""
import pandas as pd
from . import indicators as I


def _last(s: pd.Series):
    try:
        return float(s.dropna().iloc[-1])
    except Exception:
        return None


def kdj_signal(df):
    k = I.kdj(df); K, D, J = _last(k["K"]), _last(k["D"]), _last(k["J"])
    if None in (K, D, J):
        return None
    # 超买: K>80 & D>70 & J>90 -> sell ; 超卖: K<20 & D<30 -> buy
    if K > 80 and D > 70 and J > 90:
        return _sig("KDJ", "sell", 3, f"K={K:.1f}>80, D={D:.1f}>70, J={J:.1f}>90 超买区，股价可能下跌")
    if K < 20 and D < 30:
        return _sig("KDJ", "buy", 3, f"K={K:.1f}<20, D={D:.1f}<30 超卖区，股价可能反弹")
    return _sig("KDJ", "neutral", 0, f"K={K:.1f} D={D:.1f} J={J:.1f} 中性区")


def rsi_signal(df):
    r = _last(I.rsi(df, 6).iloc[:, 0])
    if r is None:
        return None
    if r >= 90:
        return _sig("RSI", "sell", 3, f"RSI6={r:.1f}>=90 严重超买警戒区，头部形成，可能反转")
    if r >= 80:
        return _sig("RSI", "sell", 2, f"RSI6={r:.1f}>=80 超买现象，注意回调")
    if r <= 10:
        return _sig("RSI", "buy", 3, f"RSI6={r:.1f}<=10 严重超卖区，可能止跌回升")
    if r <= 20:
        return _sig("RSI", "buy", 2, f"RSI6={r:.1f}<=20 超卖现象，反弹机会增大")
    return _sig("RSI", "neutral", 0, f"RSI6={r:.1f} 中性")


def cci_signal(df):
    c = _last(I.cci(df)["CCI"])
    if c is None:
        return None
    if c > 100:
        return _sig("CCI", "sell", 2, f"CCI={c:.1f}>+100 进入超买区间，注意异动")
    if c < -100:
        return _sig("CCI", "buy", 2, f"CCI={c:.1f}<-100 进入超卖区间，可逢低吸纳")
    return _sig("CCI", "neutral", 0, f"CCI={c:.1f} 常态区间")


def cr_signal(df):
    cr = I.cr(df); c = _last(cr["CR"])
    if c is None:
        return None
    if c < 40:
        return _sig("CR", "buy", 2, f"CR={c:.1f}<40 建仓良机")
    if 40 <= c and c < 100:
        return _sig("CR", "neutral", 0, f"CR={c:.1f} 低位整理")
    return _sig("CR", "neutral", 0, f"CR={c:.1f}")


def wr_signal(df):
    w = _last(I.wr(df, 10)["WR10"])
    if w is None:
        return None
    # WR: 达到20超买(见顶, sell), 达到80超卖(见底, buy)
    if w <= 20:
        return _sig("WR", "sell", 2, f"W&R={w:.1f}<=20 超买，走势可能见顶")
    if w >= 80:
        return _sig("WR", "buy", 2, f"W&R={w:.1f}>=80 超卖，走势可能见底")
    return _sig("WR", "neutral", 0, f"W&R={w:.1f} 中性")


def vr_signal(df):
    v = _last(I.vr(df)["VR"])
    if v is None:
        return None
    if 40 <= v <= 70:
        return _sig("VR", "buy", 2, f"VR={v:.1f} 低价区(40-70)，可以买进")
    if 160 <= v <= 450:
        return _sig("VR", "sell", 2, f"VR={v:.1f} 获利区(160-450)，根据情况获利了结")
    return _sig("VR", "neutral", 0, f"VR={v:.1f} 安全区")


def _sig(ind, signal, score, reason):
    return {"indicator": ind, "signal": signal, "score": score, "reason": reason}


_RULES = [kdj_signal, rsi_signal, cci_signal, cr_signal, wr_signal, vr_signal]


def evaluate(df) -> dict:
    """Run all buy/sell rules, aggregate a recommendation."""
    df = df.reset_index(drop=True)
    results = [r(df) for r in _RULES]
    results = [r for r in results if r]
    buy = sum(r["score"] for r in results if r["signal"] == "buy")
    sell = sum(r["score"] for r in results if r["signal"] == "sell")
    if buy > sell:
        rec, net = "买入", buy - sell
    elif sell > buy:
        rec, net = "卖出", sell - buy
    else:
        rec, net = "观望", 0
    return {"recommendation": rec, "buy_score": buy, "sell_score": sell,
            "net_score": net, "signals": results}
