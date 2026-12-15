"""行情数据版本化（P0-2）：把「来源元数据」与「内容级指纹」拆开。

背景（审查报告 P0-2）：
  旧 ``price_data_version`` 仅由 ``data_asof | source | adjust`` 拼接，例如
  ``2026-12-10|eastmoney|qfq``，不含实际 OHLCV 内容 hash。若供应商修订了历史 K 线，
  但 asof/source/adjust 未变，则版本号不变、标签唯一键不变、``INSERT OR IGNORE`` 会
  保留旧标签，导致历史特征/收益标签无法复现、污染训练与 OOS。

本模块提供：
  - ``content_hash(df)``：对规范化后的 OHLCV 内容计算 SHA-256（稳定、可复现）。
  - ``source_version(df)``：来源元数据版本（asof|source|adjust）。
  - ``price_data_version(df)``：source_version + content_hash，供标签/快照唯一键引用。
  - ``data_snapshot_fields(df)``：data_snapshot_metadata 需要的完整字段。

约定：
  - 浮点统一 round 到 6 位（够精度且稳定）；NaN/Inf 归一为 None。
  - 行按 date 升序；字段集合固定，避免列顺序/缺列造成 hash 漂移。
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

CONTENT_VERSION = "ohlcv_content_v1"
_PRICE_FIELDS = ("open", "high", "low", "close", "volume", "amount", "pct_chg")
_PRECISION = 6


def _norm(v):
    """把单元格规范化为可比对、可稳定序列化的值。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f or f in (float("inf"), float("-inf")):  # NaN / Inf
        return None
    return round(f, _PRECISION)


def _sorted_dates(df) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d[d["date"].notna()].sort_values("date").reset_index(drop=True)
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d


def content_hash(df) -> str:
    """对规范化后的行情内容计算 SHA-256（同一内容→同一 hash；任一价格修订→hash 改变）。"""
    d = _sorted_dates(df)
    attrs = dict(getattr(df, "attrs", {}) or {})
    adjust = str(attrs.get("adjust", "unknown"))
    source = str(attrs.get("source", "unknown"))
    rows = []
    for _, r in d.iterrows():
        row = [r["date"]]
        row.extend(_norm(r.get(c)) for c in _PRICE_FIELDS)
        row.extend([adjust, source])
        rows.append(row)
    payload = json.dumps(rows, sort_keys=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_version(df) -> str:
    """来源元数据版本：data_asof | source | adjust（不含内容）。"""
    attrs = dict(getattr(df, "attrs", {}) or {})
    asof = attrs.get("data_asof")
    if not asof and len(df):
        try:
            asof = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").iloc[-1]
        except Exception:
            asof = "na"
    return "%s|%s|%s" % (asof or "na", attrs.get("source", "unknown"), attrs.get("adjust", "unknown"))


def price_data_version(df) -> str:
    """完整数据版本：来源元数据 + 内容指纹（标签/快照唯一键引用此值）。"""
    return "%s|content=%s" % (source_version(df), content_hash(df)[:32])


def data_snapshot_fields(df) -> dict:
    """data_snapshot_metadata 落库所需字段（含内容 hash、行数、日期范围、schema 版本）。"""
    d = _sorted_dates(df)
    attrs = dict(getattr(df, "attrs", {}) or {})
    return {
        "source": attrs.get("source", "unknown"),
        "adjust": attrs.get("adjust", "unknown"),
        "data_asof": attrs.get("data_asof"),
        "fetched_at": attrs.get("fetched_at") or attrs.get("data_asof"),
        "content_hash": content_hash(df),
        "row_count": int(len(d)),
        "date_min": (d["date"].iloc[0] if len(d) else None),
        "date_max": (d["date"].iloc[-1] if len(d) else None),
        "schema_version": CONTENT_VERSION,
    }
