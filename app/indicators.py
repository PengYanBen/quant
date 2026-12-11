"""Technical indicator engine — pure pandas/numpy, no TA-Lib dependency.

Formulas follow TongHuaShun / TongDaXin (通达信/同花顺) conventions:
  * SMA(X,N,M) here is the TDX weighted MA: Y = (M*X + (N-M)*Y_prev)/N
  * EMA/CROSS/HHV/LLV/REF mirror TDX semantics
  * BOLL uses population std (ddof=0) to match TDX
Every public function takes a tidy OHLCV DataFrame (cols: open/high/low/close/volume,
lower-case) and returns a DataFrame or Series. `compute_all()` bundles them.
"""
import numpy as np
import pandas as pd


# ---------------- primitives ----------------
def REF(s: pd.Series, n: int = 1) -> pd.Series:
    return s.shift(n)


def MA(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).mean()


def EMA(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def SMA(s: pd.Series, n: int, m: int = 1) -> pd.Series:
    """TDX SMA(X,N,M): Y=(M*X+(N-M)*Y_prev)/N."""
    return s.ewm(alpha=m / n, adjust=False).mean()


def HHV(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).max()


def LLV(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).min()


def SUM(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).sum()


def STD(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).std(ddof=0)


def CROSS(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a > b) & (a.shift(1) <= b.shift(1))


def _c(df): return df["close"]
def _h(df): return df["high"]
def _l(df): return df["low"]
def _v(df): return df["volume"]
def _o(df): return df["open"]


# ---------------- 1 MACD ----------------
def macd(df, fast=12, slow=26, signal=9):
    dif = EMA(_c(df), fast) - EMA(_c(df), slow)
    dea = EMA(dif, signal)
    m = 2 * (dif - dea)
    return pd.DataFrame({"DIF": dif, "DEA": dea, "MACD": m})


# ---------------- 2 KDJ ----------------
def kdj(df, n=9, m1=3, m2=3):
    low_n, high_n = LLV(_l(df), n), HHV(_h(df), n)
    rsv = (_c(df) - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    k = SMA(rsv.fillna(50), m1, 1)
    d = SMA(k, m2, 1)
    j = 3 * k - 2 * d
    return pd.DataFrame({"K": k, "D": d, "J": j})


# ---------------- 3 BOLL ----------------
def boll(df, n=20, p=2):
    mid = MA(_c(df), n)
    st = STD(_c(df), n)
    return pd.DataFrame({"BOLL_MID": mid, "BOLL_UP": mid + p * st, "BOLL_DN": mid - p * st})


# ---------------- 4 TRIX / TRMA ----------------
def trix(df, n=12, m=9):
    tr = EMA(EMA(EMA(_c(df), n), n), n)
    trix_line = (tr - REF(tr, 1)) / REF(tr, 1).replace(0, np.nan) * 100
    return pd.DataFrame({"TRIX": trix_line, "TRMA": MA(trix_line, m)})


# ---------------- 5 CR ----------------
def cr(df, n=26, m1=5, m2=10, m3=20):
    mid = REF((_h(df) + _l(df)) / 2, 1)
    up = SUM((_h(df) - mid).clip(lower=0), n)
    dn = SUM((mid - _l(df)).clip(lower=0), n)
    cr_line = up / dn.replace(0, np.nan) * 100
    ma1 = REF(MA(cr_line, m1), m1 // 2 + 1)
    ma2 = REF(MA(cr_line, m2), m2 // 2 + 1)
    ma3 = REF(MA(cr_line, m3), m3 // 2 + 1)
    return pd.DataFrame({"CR": cr_line, "MA1": ma1, "MA2": ma2, "MA3": ma3})


# ---------------- 6 SMA (weighted MA exposed as indicator) ----------------
def sma_indicator(df, n=20, m=1):
    return pd.DataFrame({"SMA": SMA(_c(df), n, m)})


# ---------------- 7 RSI ----------------
def rsi(df, n=6):
    diff = _c(df).diff()
    up = SMA(diff.clip(lower=0), n, 1)
    total = SMA(diff.abs(), n, 1)
    return pd.DataFrame({f"RSI{n}": (up / total.replace(0, np.nan) * 100)})


# ---------------- 8 VR / MAVR ----------------
def vr(df, n=26, m=6):
    up = SUM((_c(df) - _c(df).shift(1)).clip(lower=0), n)
    dn = SUM((_c(df).shift(1) - _c(df)).clip(lower=0), n)
    flat = SUM(pd.Series(np.where(_c(df) == _c(df).shift(1), _v(df), 0), index=df.index), n)
    vr_line = (up + flat / 2) / (dn + flat / 2).replace(0, np.nan) * 100
    return pd.DataFrame({"VR": vr_line, "MAVR": MA(vr_line, m)})


# ---------------- 9 ROC ----------------
def roc(df, n=12, m=6):
    roc_line = (_c(df) - REF(_c(df), n)) / REF(_c(df), n).replace(0, np.nan) * 100
    return pd.DataFrame({"ROC": roc_line, "MAROC": MA(roc_line, m)})


# ---------------- 10 DMI family ----------------
def dmi(df, n=14, m=6):
    hd = _h(df) - REF(_h(df), 1)
    ld = REF(_l(df), 1) - _l(df)
    tr = pd.concat([_h(df) - _l(df), (_h(df) - REF(_c(df), 1)).abs(),
                    (_l(df) - REF(_c(df), 1)).abs()], axis=1).max(axis=1)
    hdm = pd.Series(np.where((hd > 0) & (hd > ld), hd, 0), index=df.index)
    ldm = pd.Series(np.where((ld > 0) & (ld > hd), ld, 0), index=df.index)
    tr_n = SUM(tr, n)
    pdi = SUM(hdm, n) / tr_n.replace(0, np.nan) * 100
    mdi = SUM(ldm, n) / tr_n.replace(0, np.nan) * 100
    dx = (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan) * 100
    adx = MA(dx, m)
    adxr = (adx + REF(adx, m)) / 2
    return pd.DataFrame({"+DI": pdi, "-DI": mdi, "DX": dx, "ADX": adx, "ADXR": adxr})


# ---------------- 11 W&R ----------------
def wr(df, n=10, n2=6):
    hh, ll = HHV(_h(df), n), LLV(_l(df), n)
    w = (hh - _c(df)) / (hh - ll).replace(0, np.nan) * 100
    hh2, ll2 = HHV(_h(df), n2), LLV(_l(df), n2)
    w2 = (hh2 - _c(df)) / (hh2 - ll2).replace(0, np.nan) * 100
    return pd.DataFrame({f"WR{n}": w, f"WR{n2}": w2})


# ---------------- 12 CCI ----------------
def cci(df, n=14):
    tp = (_h(df) + _l(df) + _c(df)) / 3
    ma_tp = MA(tp, n)
    md = (tp - ma_tp).abs().rolling(n, min_periods=1).mean()
    return pd.DataFrame({"CCI": (tp - ma_tp) / (0.015 * md.replace(0, np.nan))})


# ---------------- 13 TR / ATR ----------------
def atr(df, n=14):
    tr = pd.concat([_h(df) - _l(df), (_h(df) - REF(_c(df), 1)).abs(),
                    (_l(df) - REF(_c(df), 1)).abs()], axis=1).max(axis=1)
    return pd.DataFrame({"TR": tr, "ATR": MA(tr, n)})


# ---------------- 14 DMA / AMA ----------------
def dma(df, n1=10, n2=50, m=10):
    dif = MA(_c(df), n1) - MA(_c(df), n2)
    return pd.DataFrame({"DMA": dif, "AMA": MA(dif, m)})


# ---------------- 15 OBV ----------------
def obv(df):
    sign = np.sign(_c(df).diff().fillna(0))
    return pd.DataFrame({"OBV": (sign * _v(df)).cumsum()})


# ---------------- 16 SAR ----------------
def sar(df, n=10, step=0.02, maxstep=0.2):
    h, l = _h(df).values, _l(df).values
    length = len(df)
    sar_v = np.zeros(length)
    if length == 0:
        return pd.DataFrame({"SAR": []}, index=df.index)
    bull = True
    af = step
    ep = h[0]
    sar_v[0] = l[0]
    for i in range(1, length):
        prev = sar_v[i - 1]
        sar_v[i] = prev + af * (ep - prev)
        if bull:
            if l[i] < sar_v[i]:
                bull = False; sar_v[i] = ep; ep = l[i]; af = step
            else:
                if h[i] > ep: ep = h[i]; af = min(af + step, maxstep)
                sar_v[i] = min(sar_v[i], l[i - 1], l[i])
        else:
            if h[i] > sar_v[i]:
                bull = True; sar_v[i] = ep; ep = h[i]; af = step
            else:
                if l[i] < ep: ep = l[i]; af = min(af + step, maxstep)
                sar_v[i] = max(sar_v[i], h[i - 1], h[i])
    return pd.DataFrame({"SAR": sar_v}, index=df.index)


# ---------------- 17 PSY ----------------
def psy(df, n=12, m=6):
    up = (_c(df) > REF(_c(df), 1)).astype(float)
    p = SUM(up, n) / n * 100
    return pd.DataFrame({"PSY": p, "PSYMA": MA(p, m)})


# ---------------- 18 BRAR ----------------
def brar(df, n=26):
    ho = (_h(df) - _o(df)).clip(lower=0)
    ol = (_o(df) - _l(df)).clip(lower=0)
    hc = (_h(df) - REF(_c(df), 1)).clip(lower=0)
    cl = (REF(_c(df), 1) - _l(df)).clip(lower=0)
    br = SUM(ho, n) / SUM(ol, n).replace(0, np.nan) * 100
    ar = SUM(hc, n) / SUM(cl, n).replace(0, np.nan) * 100
    return pd.DataFrame({"BR": br, "AR": ar})


# ---------------- 19 EMV ----------------
def emv(df, n=14, m=9):
    mid = (_h(df) + _l(df)) / 2
    emv_raw = ((mid - REF(mid, 1)) * (_h(df) - _l(df)) / (_v(df).replace(0, np.nan))) / \
              ((_h(df) + _l(df)) / 2)
    emv_line = MA(emv_raw.fillna(0), n)
    return pd.DataFrame({"EMV": emv_line, "MAEMV": MA(emv_line, m)})


# ---------------- 20 BIAS ----------------
def bias(df, n1=6, n2=12, n3=24):
    c = _c(df)
    return pd.DataFrame({
        "BIAS1": (c - MA(c, n1)) / MA(c, n1).replace(0, np.nan) * 100,
        "BIAS2": (c - MA(c, n2)) / MA(c, n2).replace(0, np.nan) * 100,
        "BIAS3": (c - MA(c, n3)) / MA(c, n3).replace(0, np.nan) * 100,
    })


# ---------------- 21 TEMA ----------------
def tema(df, n=10):
    e1 = EMA(_c(df), n); e2 = EMA(e1, n); e3 = EMA(e2, n)
    return pd.DataFrame({"TEMA": 3 * e1 - 3 * e2 + e3})


# ---------------- 22 MFI ----------------
def mfi(df, n=14):
    tp = (_h(df) + _l(df) + _c(df)) / 3
    mf = tp * _v(df)
    pos = pd.Series(np.where(tp > REF(tp, 1), mf, 0), index=df.index)
    neg = pd.Series(np.where(tp < REF(tp, 1), mf, 0), index=df.index)
    mr = SUM(pos, n) / SUM(neg, n).replace(0, np.nan)
    return pd.DataFrame({"MFI": 100 - 100 / (1 + mr)})


# ---------------- 23 VWMA ----------------
def vwma(df, n=20):
    pv = (_c(df) * _v(df)).rolling(n, min_periods=1).sum()
    vv = _v(df).rolling(n, min_periods=1).sum()
    return pd.DataFrame({"VWMA": pv / vv.replace(0, np.nan)})


# ---------------- 24 PPO ----------------
def ppo(df, fast=12, slow=26, signal=9):
    dif = (EMA(_c(df), fast) - EMA(_c(df), slow)) / EMA(_c(df), slow).replace(0, np.nan) * 100
    sig = EMA(dif, signal)
    return pd.DataFrame({"PPO": dif, "PPO_SIGNAL": sig, "PPO_HIST": dif - sig})


# ---------------- 25 WT (Wave Trend) ----------------
def wt(df, n1=10, n2=21):
    ap = (_h(df) + _l(df) + _c(df)) / 3
    esa = EMA(ap, n1)
    d = EMA((ap - esa).abs(), n1)
    ci = (ap - esa) / (0.015 * d.replace(0, np.nan))
    tci = EMA(ci, n2)
    wt1 = tci
    wt2 = MA(wt1, 4)
    return pd.DataFrame({"WT1": wt1, "WT2": wt2})


# ---------------- 26 Supertrend ----------------
def supertrend(df, n=10, mult=3.0):
    hl2 = (_h(df) + _l(df)) / 2
    atr_v = atr(df, n)["ATR"]
    upper = hl2 + mult * atr_v
    lower = hl2 - mult * atr_v
    length = len(df)
    st = np.zeros(length); direction = np.ones(length, dtype=int)
    close = _c(df).values; up = upper.values; lo = lower.values
    final_up = up.copy(); final_lo = lo.copy()
    for i in range(1, length):
        final_up[i] = up[i] if (up[i] < final_up[i-1] or close[i-1] > final_up[i-1]) else final_up[i-1]
        final_lo[i] = lo[i] if (lo[i] > final_lo[i-1] or close[i-1] < final_lo[i-1]) else final_lo[i-1]
        if direction[i-1] == 1:
            direction[i] = -1 if close[i] < final_lo[i] else 1
        else:
            direction[i] = 1 if close[i] > final_up[i] else -1
        st[i] = final_lo[i] if direction[i] == 1 else final_up[i]
    return pd.DataFrame({"SUPERTREND": st, "ST_DIR": direction}, index=df.index)


# ---------------- 27 DPO ----------------
def dpo(df, n=20):
    shift = n // 2 + 1
    return pd.DataFrame({"DPO": _c(df) - REF(MA(_c(df), n), shift)})


# ---------------- 28 VHF ----------------
def vhf(df, n=28):
    hh, ll = HHV(_c(df), n), LLV(_c(df), n)
    denom = SUM((_c(df) - REF(_c(df), 1)).abs(), n)
    return pd.DataFrame({"VHF": (hh - ll) / denom.replace(0, np.nan)})


# ---------------- 29 RVI ----------------
def rvi(df, n=10, m=4):
    num = _c(df) - _o(df)
    den = _h(df) - _l(df)
    v = SUM(num, n) / SUM(den, n).replace(0, np.nan)
    return pd.DataFrame({"RVI": v, "RVIMA": MA(v, m)})


# ---------------- 30 FI (Force Index) ----------------
def fi(df, n=13):
    f = (_c(df) - REF(_c(df), 1)) * _v(df)
    return pd.DataFrame({"FI": EMA(f.fillna(0), n)})


# ---------------- 31 ENE (Envelope) ----------------
def ene(df, n=25, m1=6, m2=6):
    mid = MA(_c(df), n)
    return pd.DataFrame({"ENE_UP": mid * (1 + m1 / 100), "ENE_DN": mid * (1 - m2 / 100)})


# ---------------- 32 STOCHRSI ----------------
def stochrsi(df, n=14, m=3, k=3):
    r = rsi(df, n).iloc[:, 0]
    low_r, high_r = LLV(r, n), HHV(r, n)
    st = (r - low_r) / (high_r - low_r).replace(0, np.nan) * 100
    kk = MA(st, m)
    dd = MA(kk, k)
    return pd.DataFrame({"STOCHRSI_K": kk, "STOCHRSI_D": dd})


# ---------------- main moving averages (chart overlay) ----------------
def ma_set(df, periods=(5, 10, 20, 30, 60)):
    out = pd.DataFrame(index=df.index)
    for p in periods:
        out[f"MA{p}"] = MA(_c(df), p)
    return out


# ---------------- master bundle ----------------
def compute_all(df: pd.DataFrame) -> dict:
    """Return {group_name: DataFrame(aligned to df.index)} for all 32 indicators."""
    df = df.reset_index(drop=True)
    return {
        "MA": ma_set(df),
        "MACD": macd(df),
        "KDJ": kdj(df),
        "BOLL": boll(df),
        "TRIX": trix(df),
        "CR": cr(df),
        "SMA": sma_indicator(df),
        "RSI": rsi(df, 6),
        "RSI12": rsi(df, 12),
        "VR": vr(df),
        "ROC": roc(df),
        "DMI": dmi(df),
        "WR": wr(df),
        "CCI": cci(df),
        "ATR": atr(df),
        "DMA": dma(df),
        "OBV": obv(df),
        "SAR": sar(df),
        "PSY": psy(df),
        "BRAR": brar(df),
        "EMV": emv(df),
        "BIAS": bias(df),
        "TEMA": tema(df),
        "MFI": mfi(df),
        "VWMA": vwma(df),
        "PPO": ppo(df),
        "WT": wt(df),
        "SUPERTREND": supertrend(df),
        "DPO": dpo(df),
        "VHF": vhf(df),
        "RVI": rvi(df),
        "FI": fi(df),
        "ENE": ene(df),
        "STOCHRSI": stochrsi(df),
    }


# names shown in UI for toggles
INDICATOR_LABELS = {
    "MA": "均线 MA", "MACD": "MACD", "KDJ": "KDJ", "BOLL": "BOLL 布林带", "TRIX": "TRIX/TRMA",
    "CR": "CR", "SMA": "SMA", "RSI": "RSI(6)", "RSI12": "RSI(12)", "VR": "VR/MAVR", "ROC": "ROC",
    "DMI": "DMI/ADX", "WR": "W&R 威廉", "CCI": "CCI", "ATR": "TR/ATR", "DMA": "DMA/AMA",
    "OBV": "OBV", "SAR": "SAR 抛物线", "PSY": "PSY", "BRAR": "BR/AR", "EMV": "EMV",
    "BIAS": "BIAS 乖离", "TEMA": "TEMA", "MFI": "MFI", "VWMA": "VWMA", "PPO": "PPO",
    "WT": "WT 波浪", "SUPERTREND": "Supertrend", "DPO": "DPO", "VHF": "VHF", "RVI": "RVI",
    "FI": "FI 强力", "ENE": "ENE 轨道", "STOCHRSI": "STOCHRSI",
}
