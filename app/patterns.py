"""K-line (candlestick) pattern recognition — 61 patterns via TA-Lib CDL* functions.

The 61 Chinese pattern names map 1:1 onto TA-Lib's candlestick functions. TA-Lib
returns +100 (bullish / 买入信号), -100 (bearish / 卖出信号), 0 (no pattern); a few
return +-200 for "confirmed" variants. We normalise to the product convention:
    正 (>0)  = 买入信号   -> signal = 1
    0        = 未出现     -> signal = 0
    负 (<0)  = 卖出信号   -> signal = -1
"""
import numpy as np
import pandas as pd

try:
    import talib
    _HAS_TALIB = True
except Exception:                                   # pragma: no cover
    _HAS_TALIB = False

# ordered list of the 61 patterns: (id, chinese_name, talib_func)
PATTERNS = [
    (1, "两只乌鸦", "CDL2CROWS"),
    (2, "三只乌鸦", "CDL3BLACKCROWS"),
    (3, "三内部上涨和下跌", "CDL3INSIDE"),
    (4, "三线打击", "CDL3LINESTRIKE"),
    (5, "三外部上涨和下跌", "CDL3OUTSIDE"),
    (6, "南方三星", "CDL3STARSINSOUTH"),
    (7, "三个白兵", "CDL3WHITESOLDIERS"),
    (8, "弃婴", "CDLABANDONEDBABY"),
    (9, "大敌当前", "CDLADVANCEBLOCK"),
    (10, "捉腰带线", "CDLBELTHOLD"),
    (11, "脱离", "CDLBREAKAWAY"),
    (12, "收盘缺影线", "CDLCLOSINGMARUBOZU"),
    (13, "藏婴吞没", "CDLCONCEALBABYSWALL"),
    (14, "反击线", "CDLCOUNTERATTACK"),
    (15, "乌云压顶", "CDLDARKCLOUDCOVER"),
    (16, "十字", "CDLDOJI"),
    (17, "十字星", "CDLDOJISTAR"),
    (18, "蜻蜓十字/T形十字", "CDLDRAGONFLYDOJI"),
    (19, "吞噬模式", "CDLENGULFING"),
    (20, "十字暮星", "CDLEVENINGDOJISTAR"),
    (21, "暮星", "CDLEVENINGSTAR"),
    (22, "向上/下跳空并列阳线", "CDLGAPSIDESIDEWHITE"),
    (23, "墓碑十字/倒T十字", "CDLGRAVESTONEDOJI"),
    (24, "锤头", "CDLHAMMER"),
    (25, "上吊线", "CDLHANGINGMAN"),
    (26, "母子线", "CDLHARAMI"),
    (27, "十字孕线", "CDLHARAMICROSS"),
    (28, "风高浪大线", "CDLHIGHWAVE"),
    (29, "陷阱", "CDLHIKKAKE"),
    (30, "修正陷阱", "CDLHIKKAKEMOD"),
    (31, "家鸽", "CDLHOMINGPIGEON"),
    (32, "三胞胎乌鸦", "CDLIDENTICAL3CROWS"),
    (33, "颈内线", "CDLINNECK"),
    (34, "倒锤头", "CDLINVERTEDHAMMER"),
    (35, "反冲形态", "CDLKICKING"),
    (36, "由较长缺影线决定的反冲形态", "CDLKICKINGBYLENGTH"),
    (37, "梯底", "CDLLADDERBOTTOM"),
    (38, "长脚十字", "CDLLONGLEGGEDDOJI"),
    (39, "长蜡烛", "CDLLONGLINE"),
    (40, "光头光脚/缺影线", "CDLMARUBOZU"),
    (41, "相同低价", "CDLMATCHINGLOW"),
    (42, "铺垫", "CDLMATHOLD"),
    (43, "十字晨星", "CDLMORNINGDOJISTAR"),
    (44, "晨星", "CDLMORNINGSTAR"),
    (45, "颈上线", "CDLONNECK"),
    (46, "刺透形态", "CDLPIERCING"),
    (47, "黄包车夫", "CDLRICKSHAWMAN"),
    (48, "上升/下降三法", "CDLRISEFALL3METHODS"),
    (49, "分离线", "CDLSEPARATINGLINES"),
    (50, "射击之星", "CDLSHOOTINGSTAR"),
    (51, "短蜡烛", "CDLSHORTLINE"),
    (52, "纺锤", "CDLSPINNINGTOP"),
    (53, "停顿形态", "CDLSTALLEDPATTERN"),
    (54, "条形三明治", "CDLSTICKSANDWICH"),
    (55, "探水竿", "CDLTAKURI"),
    (56, "跳空并列阴阳线", "CDLTASUKIGAP"),
    (57, "插入", "CDLTHRUSTING"),
    (58, "三星", "CDLTRISTAR"),
    (59, "奇特三河床", "CDLUNIQUE3RIVER"),
    (60, "向上跳空的两只乌鸦", "CDLUPSIDEGAP2CROWS"),
    (61, "上升/下降跳空三法", "CDLXSIDEGAP3METHODS"),
]

PATTERN_NAMES = {pid: name for pid, name, _ in PATTERNS}


def _arrays(df):
    o = np.asarray(df["open"], dtype=np.float64)
    h = np.asarray(df["high"], dtype=np.float64)
    l = np.asarray(df["low"], dtype=np.float64)
    c = np.asarray(df["close"], dtype=np.float64)
    return o, h, l, c


def compute_all(df: pd.DataFrame, selected_ids=None) -> dict:
    """Return {pattern_id: {"name","series"(raw talib), "last","signal","signal_text"}}.

    `selected_ids` (optional list/int) restricts computation to chosen patterns.
    """
    if not _HAS_TALIB or len(df) < 10:
        return {}
    df = df.reset_index(drop=True)
    o, h, l, c = _arrays(df)
    if selected_ids is None:
        ids = [p[0] for p in PATTERNS]
    elif isinstance(selected_ids, int):
        ids = [selected_ids]
    else:
        ids = list(selected_ids)
    out = {}
    by_id = {p[0]: p for p in PATTERNS}
    for pid in ids:
        if pid not in by_id:
            continue
        _, name, func = by_id[pid]
        try:
            raw = getattr(talib, func)(o, h, l, c)
        except Exception:
            continue
        last_raw = int(raw[-1])
        sig = 1 if last_raw > 0 else (-1 if last_raw < 0 else 0)
        text = "买入信号" if sig > 0 else ("卖出信号" if sig < 0 else "未出现")
        out[pid] = {
            "id": pid, "name": name,
            "last_raw": last_raw, "signal": sig, "signal_text": text,
        }
    return out


def active(df: pd.DataFrame, window: int = 1) -> list:
    """Patterns that fired within the last `window` bars (non-zero)."""
    if not _HAS_TALIB or len(df) < 10:
        return []
    df = df.reset_index(drop=True)
    o, h, l, c = _arrays(df)
    hits = []
    for pid, name, func in PATTERNS:
        try:
            raw = getattr(talib, func)(o, h, l, c)
        except Exception:
            continue
        if raw[-window:].any():
            last = int(raw[-1])
            hits.append({"id": pid, "name": name,
                         "signal": 1 if last > 0 else (-1 if last < 0 else 0),
                         "signal_text": "买入信号" if last > 0 else ("卖出信号" if last < 0 else "近期出现")})
    return hits
