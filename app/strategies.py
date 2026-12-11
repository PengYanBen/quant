"""Strategy stock-selection engine + backtest.

11 built-in strategies from the product spec, each expressed as an extensible
Strategy object evaluated on the LAST bar of an OHLCV window. Fundamentals-based
strategy #11 accepts an optional `funda` dict {pe, pb, roe}.

To add your own strategy: subclass Strategy, implement evaluate(), and register
with @register. The web layer auto-discovers registered strategies.
"""
import numpy as np
import pandas as pd
from . import indicators as I


def _arr(df, col):
    return np.asarray(df[col], dtype=float)


def _ma(s, n):
    return pd.Series(s).rolling(n, min_periods=1).mean().values


class Strategy:
    key = ""
    name = ""
    desc = ""
    requires_fundamental = False

    def evaluate(self, df: pd.DataFrame, funda: dict | None = None) -> dict:
        raise NotImplementedError

    def _match(self, ok, reason, **extra):
        return {"matched": bool(ok), "reason": reason, **extra}


REGISTRY: dict[str, Strategy] = {}


def register(cls):
    REGISTRY[cls.key] = cls()
    return cls


# ---- 1 放量上涨 ----
@register
class VolUp(Strategy):
    key, name = "vol_up", "放量上涨"
    desc = "当日涨幅<2%或收盘<开盘；成交额≥2亿；成交量/5日均量≥2"

    def evaluate(self, df, funda=None):
        if len(df) < 6:
            return self._match(False, "数据不足")
        c, o = _arr(df, "close"), _arr(df, "open")
        pct = _arr(df, "pct_chg"); amt = _arr(df, "amount"); vol = _arr(df, "volume")
        ma5v = _ma(vol, 5)[-1]
        cond1 = (pct[-1] < 2) or (c[-1] < o[-1])
        cond2 = amt[-1] >= 2e8
        ratio = vol[-1] / ma5v if ma5v else 0
        cond3 = ratio >= 2
        ok = cond1 and cond2 and cond3
        return self._match(ok, f"涨幅{pct[-1]:.2f}% 成交额{amt[-1]/1e8:.2f}亿 量比{ratio:.2f}",
                           metrics={"pct": round(float(pct[-1]),2), "amount_yi": round(float(amt[-1]/1e8),2), "vol_ratio5": round(float(ratio),2)})


# ---- 2 均线多头 (MA30向上) ----
@register
class MABull(Strategy):
    key, name = "ma_bull", "均线多头"
    desc = "MA30[-30]<MA30[-20]<MA30[-10]<MA30[今]，且今/30前>1.2"

    def evaluate(self, df, funda=None):
        if len(df) < 62:
            return self._match(False, "数据不足(需>61日)")
        ma30 = _ma(_arr(df, "close"), 30)
        a, b, cc, d = ma30[-31], ma30[-21], ma30[-11], ma30[-1]
        order = a < b < cc < d
        growth = d / a if a else 0
        ok = order and growth > 1.2
        return self._match(ok, f"MA30序列 {'多头' if order else '非多头'}，30日增幅{growth:.2f}",
                           metrics={"ma30_now": round(float(d),3), "growth": round(float(growth),3)})


# ---- 3 停机坪 ----
@register
class Tarmac(Strategy):
    key, name = "tarmac", "停机坪"
    desc = "近15日有涨幅>9.5%放量上涨；随后3日高开、收涨、|收-开|<3%、涨跌幅<5%"

    def evaluate(self, df, funda=None):
        if len(df) < 20:
            return self._match(False, "数据不足")
        c, o = _arr(df, "close"), _arr(df, "open")
        pct = _arr(df, "pct_chg"); vol = _arr(df, "volume")
        n = len(df)
        # big up-volume day must be 3 bars before last
        d = n - 4
        if d < 0:
            return self._match(False, "数据不足")
        ma5v = _ma(vol, 5)
        big = pct[d] > 9.5 and vol[d] > ma5v[d]
        if not big:
            return self._match(False, "未找到3日前的涨停放量启动")
        ok = True; reasons = []
        for k in range(n - 3, n):
            high_open = o[k] > c[k - 1]
            up_close = c[k] > c[k - 1]
            narrow = abs(c[k] - o[k]) / o[k] < 0.03 if o[k] else False
            small = abs(pct[k]) < 5
            if not (high_open and up_close and narrow and small):
                ok = False
                reasons.append(f"第{k-(n-3)+1}日不满足")
        return self._match(ok, "启动日放量涨停，随后3日" + ("符合停机坪" if ok else "不符:" + ",".join(reasons)),
                           metrics={"launch_pct": round(float(pct[d]),2)})


# ---- 4 回踩年线 ----
@register
class PullbackYearLine(Strategy):
    key, name = "pullback_ma250", "回踩年线"
    desc = "前段由年线下向上突破；后段在年线上运行，回踩缩量，低/高<0.8"

    def evaluate(self, df, funda=None):
        if len(df) < 260:
            return self._match(False, "数据不足(需>259日)")
        c, o, l = _arr(df, "close"), _arr(df, "open"), _arr(df, "low")
        vol = _arr(df, "volume")
        ma250 = _ma(c, 250)
        w = slice(len(df) - 60, len(df))
        wc = c[w]; wl = l[w]; wv = vol[w]; wma = ma250[w]
        hi_rel = int(np.argmax(wc))
        if hi_rel == 0 or hi_rel >= len(wc) - 1:
            return self._match(False, "后段区间不足")
        pre_idx = range(len(df) - 60, len(df) - 60 + hi_rel)
        crossed = any(c[i] > ma250[i] and c[i-1] <= ma250[i-1] for i in pre_idx if i > 0)
        post_close = wc[hi_rel:]; post_ma = wma[hi_rel:]
        above = bool(np.all(post_close > post_ma))
        lo_rel = hi_rel + int(np.argmin(wl[hi_rel:]))
        gap = lo_rel - hi_rel
        shrink = (wv[hi_rel] / wv[lo_rel] > 2) if wv[lo_rel] else False
        deep = (wl[lo_rel] / wc[hi_rel] < 0.8) if wc[hi_rel] else False
        ok = crossed and above and (10 <= gap <= 50) and shrink and deep
        return self._match(ok, f"突破年线{crossed} 年线上{'是' if above else '否'} 间隔{gap}日 缩量{shrink} 回踩{deep}",
                           metrics={"gap": int(gap), "crossed": crossed})


# ---- 5 突破平台 ----
@register
class BreakPlatform(Strategy):
    key, name = "break_platform", "突破平台"
    desc = "60日内收盘≥MA60>开盘且放量上涨；此前存在偏离MA60在-5%~20%的交易日"

    def evaluate(self, df, funda=None):
        if len(df) < 65:
            return self._match(False, "数据不足")
        c, o = _arr(df, "close"), _arr(df, "open")
        vol = _arr(df, "volume"); pct = _arr(df, "pct_chg")
        ma60 = _ma(c, 60); ma5v = _ma(vol, 5)
        start = len(df) - 60
        found = -1
        for i in range(len(df) - 1, start - 1, -1):
            if c[i] >= ma60[i] > o[i] and vol[i] > ma5v[i]:
                found = i; break
        if found < 0:
            return self._match(False, "60日内无突破放量日")
        dev_ok = False
        for j in range(start, found):
            if ma60[j]:
                dev = c[j] / ma60[j] - 1
                if -0.05 <= dev <= 0.20:
                    dev_ok = True; break
        ok = dev_ok
        return self._match(ok, f"突破日{found}，平台偏离{'符合' if dev_ok else '不符'}",
                           metrics={"found": int(found)})


# ---- 6 无大幅回撤 ----
@register
class NoBigDrawdown(Strategy):
    key, name = "no_drawdown", "无大幅回撤"
    desc = "较60日前涨幅<60%；近60日无单日跌>7%、无两日累计跌>10%等"

    def evaluate(self, df, funda=None):
        if len(df) < 61:
            return self._match(False, "数据不足")
        c, o = _arr(df, "close"), _arr(df, "open")
        pct = _arr(df, "pct_chg")
        rise = c[-1] / c[-61] - 1
        w = slice(len(df) - 60, len(df))
        wc, wo, wp = c[w], o[w], pct[w]
        single_drop = bool(np.any(wp < -7))
        # 高开低走: open>prev close and (open-close)/prev_close > 7%
        prev = np.concatenate([[wc[0]], wc[:-1]])
        high_open_low = bool(np.any((wo > prev) & ((wo - wc) / prev > 0.07)))
        two_day = wc[2:] / wc[:-2] - 1
        two_day_drop = bool(np.any(two_day < -0.10))
        ok = (rise < 0.6) and (not single_drop) and (not high_open_low) and (not two_day_drop)
        return self._match(ok, f"60日涨幅{rise*100:.1f}%；回撤检查 单日{'-' if not single_drop else '有'} 高开低走{'-' if not high_open_low else '有'} 两日{'-' if not two_day_drop else '有'}",
                           metrics={"rise_60": round(float(rise*100),2)})


# ---- 7 海龟交易法则 ----
@register
class Turtle(Strategy):
    key, name = "turtle", "海龟交易法则"
    desc = "当日收盘价≥最近60日最高收盘价（创新高）"

    def evaluate(self, df, funda=None):
        if len(df) < 60:
            return self._match(False, "数据不足")
        c = _arr(df, "close")
        hi = float(np.max(c[-60:]))
        ok = c[-1] >= hi
        return self._match(ok, f"收盘{c[-1]:.2f} vs 60日高{hi:.2f}", metrics={"close": round(float(c[-1]),3), "high60": round(hi,3)})


# ---- 8 高而窄的旗形 ----
@register
class HighNarrowFlag(Strategy):
    key, name = "high_narrow_flag", "高而窄的旗形"
    desc = "上市≥60日；收盘/前24~10日最低≥1.9；该区间连续两日涨幅≥9.5%"

    def evaluate(self, df, funda=None):
        if len(df) < 60:
            return self._match(False, "数据不足")
        c, l = _arr(df, "close"), _arr(df, "low")
        pct = _arr(df, "pct_chg")
        win_low = l[-24:-9]
        if len(win_low) == 0:
            return self._match(False, "区间不足")
        lo = float(np.min(win_low))
        ratio = c[-1] / lo if lo else 0
        win_pct = pct[-24:-9]
        consec = any(win_pct[k] >= 9.5 and win_pct[k+1] >= 9.5 for k in range(len(win_pct)-1))
        ok = ratio >= 1.9 and consec
        return self._match(ok, f"收盘/前低={ratio:.2f}，连续涨停{'有' if consec else '无'}",
                           metrics={"ratio": round(float(ratio),2)})


# ---- 9 放量跌停 ----
@register
class VolDown(Strategy):
    key, name = "vol_down", "放量跌停"
    desc = "跌幅>9.5%；成交额≥2亿；成交量≥5日均量4倍"

    def evaluate(self, df, funda=None):
        if len(df) < 6:
            return self._match(False, "数据不足")
        pct = _arr(df, "pct_chg"); amt = _arr(df, "amount"); vol = _arr(df, "volume")
        ma5v = _ma(vol, 5)[-1]
        ratio = vol[-1] / ma5v if ma5v else 0
        ok = (pct[-1] < -9.5) and (amt[-1] >= 2e8) and (ratio >= 4)
        return self._match(ok, f"跌幅{pct[-1]:.2f}% 成交额{amt[-1]/1e8:.2f}亿 量比{ratio:.2f}",
                           metrics={"pct": round(float(pct[-1]),2), "vol_ratio5": round(float(ratio),2)})


# ---- 10 低ATR成长 ----
@register
class LowATRGrowth(Strategy):
    key, name = "low_atr_growth", "低ATR成长"
    desc = "上市≥250日；近10日最高收盘>最低收盘×1.1"

    def evaluate(self, df, funda=None):
        if len(df) < 250:
            return self._match(False, "数据不足(需>249日)")
        c = _arr(df, "close")
        win = c[-10:]
        hi, lo = float(np.max(win)), float(np.min(win))
        ratio = hi / lo if lo else 0
        ok = ratio > 1.1
        return self._match(ok, f"近10日高/低={ratio:.3f}", metrics={"hi_lo_ratio": round(float(ratio),3)})


# ---- 11 股票基本面选股 ----
@register
class Fundamental(Strategy):
    key, name = "fundamental", "基本面选股"
    desc = "0<市盈率≤20；市净率≤10；净资产收益率≥15"
    requires_fundamental = True

    def evaluate(self, df, funda=None):
        if not funda:
            return self._match(False, "缺少基本面数据")
        pe = funda.get("pe"); pb = funda.get("pb"); roe = funda.get("roe")
        try:
            ok = (pe is not None and 0 < float(pe) <= 20) and \
                 (pb is not None and float(pb) <= 10) and \
                 (roe is not None and float(roe) >= 15)
        except Exception:
            return self._match(False, "基本面数据异常")
        return self._match(ok, f"PE={pe} PB={pb} ROE={roe}",
                           metrics={"pe": pe, "pb": pb, "roe": roe})


def list_strategies():
    return [{"key": s.key, "name": s.name, "desc": s.desc,
             "requires_fundamental": s.requires_fundamental} for s in REGISTRY.values()]


def run_strategy(key: str, df: pd.DataFrame, funda: dict | None = None):
    s = REGISTRY.get(key)
    if not s:
        return {"error": f"unknown strategy {key}"}
    df = df.reset_index(drop=True)
    try:
        r = s.evaluate(df, funda)
    except Exception as e:
        r = {"matched": False, "reason": f"计算异常: {e}"}
    r["strategy"] = s.name
    r["key"] = s.key
    return r


def backtest(key: str, df: pd.DataFrame, hold_days: int = 5, min_history: int = 60,
             funda: dict | None = None, max_points: int = 500):
    """Walk-forward backtest: each bar where strategy matches -> buy next open, sell after hold_days."""
    s = REGISTRY.get(key)
    if not s:
        return {"error": f"unknown strategy {key}"}
    df = df.reset_index(drop=True)
    n = len(df)
    trades = []
    start = min_history
    step = max(1, (n - start) // max_points) if n - start > max_points else 1
    for i in range(start, n - 1, step):
        window = df.iloc[:i+1]
        try:
            r = s.evaluate(window, funda)
        except Exception:
            continue
        if r.get("matched"):
            buy = float(df["open"].iloc[i+1])
            sell_i = min(i + 1 + hold_days, n - 1)
            sell = float(df["close"].iloc[sell_i])
            if buy <= 0:
                continue
            ret = sell / buy - 1
            trades.append({"date": str(df["date"].iloc[i]), "buy": round(buy, 3),
                           "sell": round(sell, 3), "ret_pct": round(ret*100, 2),
                           "hold_days": sell_i - (i+1)})
    n_trades = len(trades)
    if n_trades == 0:
        return {"strategy": s.name, "trades": [], "n_trades": 0, "win_rate": 0,
                "avg_ret": 0, "total_ret": 0, "max_win": 0, "max_loss": 0,
                "note": "该区间内未触发买入信号"}
    rets = [t["ret_pct"] for t in trades]
    wins = [r for r in rets if r > 0]
    return {
        "strategy": s.name, "n_trades": n_trades, "trades": trades[-60:],
        "win_rate": round(len(wins) / n_trades * 100, 2),
        "avg_ret": round(float(np.mean(rets)), 2),
        "total_ret": round(float(np.sum(rets)), 2),
        "max_win": round(float(np.max(rets)), 2),
        "max_loss": round(float(np.min(rets)), 2),
        "hold_days": hold_days,
    }
