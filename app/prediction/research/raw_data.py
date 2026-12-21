"""Increment 16.1 — 原始未复权成交数据 + 公司行为（RESEARCH / HISTORICAL_REPLAY）。

用途：**预测与连续收益评价继续使用 qfq 前复权**（见 core.py），但**真实成交模拟使用未复权原始 OHLC**。
  - 原始价格缺失/非未复权 → 标记 ok=False，调用方须将该样本标记为不可执行（不得用 qfq 冒充成交价）。
  - 公司行为（现金分红 / 送股 / 转股）：来自 akshare `stock_fhps_detail_em`，含「除权除息日」。
  - 无法可靠重建的样本 → 数据质量状态明确标记。
"""
from __future__ import annotations

import pandas as pd

from ... import services   # app.services

_DIV_TAX_SHORT = 0.20  # A股持股<1个月红利税20%（本研究持有期 T+1/3/5，均属短期）


def load_raw(code: str, days: int = 1500):
    """读取**未复权**日线。返回 (df|None, quality)。df 列 date/open/high/low/close/volume。
    仅接受 adjust ∈ {'', 'none'} 的真实未复权源；否则 ok=False（不拿 qfq 冒充）。"""
    code = str(code).strip()
    try:
        df = services.get_kline(code, days=days, period="daily", adjust="")
    except Exception as e:  # noqa
        return None, {"ok": False, "reason": f"fetch_error:{type(e).__name__}"}
    if df is None or len(df) == 0:
        return None, {"ok": False, "reason": "empty"}
    m = dict(getattr(df, "attrs", {}) or {})
    adj = str(m.get("adjust", "")).lower()
    src = str(m.get("source", "unknown"))
    q = {"source": src, "adjust": adj, "rows": int(len(df)),
         "date_min": str(df["date"].iloc[0])[:10], "date_max": str(df["date"].iloc[-1])[:10]}
    if adj not in ("", "none"):
        q["ok"] = False; q["reason"] = f"not_unadjusted(adjust={adj})"
        return None, q
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    need = ["open", "high", "low", "close"]
    d = d.dropna(subset=[c for c in need if c in d.columns]).reset_index(drop=True)
    if "volume" not in d.columns:
        d["volume"] = 0.0
    q["ok"] = len(d) > 0
    q["n"] = int(len(d))
    if not q["ok"]:
        q["reason"] = "no_valid_bars"
    return (d if q["ok"] else None), q


def load_corporate_actions(code: str):
    """返回 (actions, status)。actions = [{ex_date, cash_per_share, share_multiplier}] 升序。
    现金分红比例（每10股派X元 -> 每股 X/10）；送转比例（每10股送转Y股 -> 乘数 1+Y/10）。"""
    code = str(code).strip()
    try:
        import akshare as ak
        df = ak.stock_fhps_detail_em(symbol=code)
    except Exception as e:  # noqa
        return [], {"ok": False, "reason": f"{type(e).__name__}:{str(e)[:60]}", "n": 0}
    if df is None or len(df) == 0:
        return [], {"ok": True, "n": 0}

    def _num(x):
        try:
            v = float(x)
            return v if v == v else 0.0
        except Exception:
            return 0.0

    acts = []
    for _, r in df.iterrows():
        exd = r.get("除权除息日")
        if exd is None or (isinstance(exd, float) and exd != exd):
            continue
        try:
            exd = str(pd.Timestamp(exd))[:10]
        except Exception:
            continue
        cash10 = _num(r.get("现金分红-现金分红比例"))     # 每10股派X元
        song = _num(r.get("送转股份-送股比例"))           # 每10股送X股
        zhuan = _num(r.get("送转股份-转股比例"))          # 每10股转X股
        cash_per_share = cash10 / 10.0
        mult = 1.0 + (song + zhuan) / 10.0
        if cash_per_share > 0 or mult > 1.0000001:
            acts.append({"ex_date": exd, "cash_per_share": round(cash_per_share, 6),
                         "share_multiplier": round(mult, 6)})
    acts.sort(key=lambda a: a["ex_date"])
    return acts, {"ok": True, "n": len(acts)}


def div_tax_rate():
    return _DIV_TAX_SHORT
