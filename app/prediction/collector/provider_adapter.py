"""增量11 Task A：行情 provider 适配。

复用 data_adapter 的严格读取与校验；记录**真实系统首次观察时间**（first_observed_at）。
东财/akshare 不提供历史发布时刻 → vendor_published_at 明确为非真实值（None），绝不伪造。
"""
from __future__ import annotations

from .. import data_adapter
from .. import timeutil


def fetch_history(symbol, days=None):
    """抓取单只股票历史日线。返回 (df, data_quality, meta)。

    meta: symbol/provider/first_observed_at(真实观察时间)/data_as_of/vendor_published_at(供应商无→None)/ok/reason。
    """
    df, q = data_adapter.load_history(str(symbol), days=days)
    first_observed_at = timeutil.now_iso()  # P1-02：带时区（Asia/Shanghai）真实观察时间
    attrs = dict(getattr(df, "attrs", {}) or {}) if df is not None else {}
    meta = {
        "symbol": str(symbol),
        "provider": (getattr(q, "source", None) or attrs.get("source") or "unknown"),
        "first_observed_at": first_observed_at,
        "data_as_of": getattr(q, "data_asof", None) or attrs.get("data_asof"),
        "vendor_published_at": None,   # 明确：供应商无历史发布时刻，不伪造
        "ok": bool(getattr(q, "ok", False)),
        "reason": getattr(q, "reason", None),
    }
    return df, q, meta
