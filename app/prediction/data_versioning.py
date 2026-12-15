"""行情数据版本化 + 不可变行情快照（Gate C · P1-04）。

第二轮审查整改：
- 除 content_hash 外，**保存完整 OHLCV 内容**（full_content_json），使历史行情可重建。
- Hash 基于**完整精度**（repr(float)，不用 round(6) 掩盖修订）+ schema/复权规则版本一起入 hash，
  只有真正相同内容才得到相同 hash。
- `fetched_at` 必须是真实抓取时间；未知则 None（**不再用 data_asof 代替**）。
- 相同内容 → 相同 (content_hash / snapshot_id)；任一行情修订 → 新 hash / 新 snapshot，不覆盖旧快照。

仍提供 `source_version` / `price_data_version`（标签/特征快照唯一键引用）。
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

CONTENT_VERSION = "ohlcv_content_v2"
_PRICE_FIELDS = ("open", "high", "low", "close", "volume", "amount", "pct_chg")


def _norm(v):
    """完整精度规范化：用 repr(float)（最短可往返表示），不做精度截断。"""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f or f in (float("inf"), float("-inf")):  # NaN / Inf
        return None
    return repr(f)


def _header(df) -> dict:
    attrs = dict(getattr(df, "attrs", {}) or {})
    return {
        "schema_version": CONTENT_VERSION,
        "source": str(attrs.get("source", "unknown")),
        "adjust": str(attrs.get("adjust", "unknown")),
        "adjust_factor_version": str(attrs.get("adjust_factor_version", "unknown")),
        "data_asof": attrs.get("data_asof"),
    }


def _sorted_dates(df) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d[d["date"].notna()].sort_values("date").reset_index(drop=True)
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d


def content_hash(df) -> str:
    """完整内容 SHA-256：OHLCV 全精度 + schema 版本 + 复权/来源规则版本 一起入 hash。"""
    d = _sorted_dates(df)
    rows = []
    for _, r in d.iterrows():
        rows.append([r["date"]] + [_norm(r.get(c)) for c in _PRICE_FIELDS])
    payload = json.dumps({"header": _header(df), "rows": rows}, sort_keys=True,
                         separators=(",", ":"), default=str)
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
    """完整数据版本：来源元数据 + 完整内容指纹（64 位，优先唯一匹配，不截断）。"""
    return "%s|content=%s" % (source_version(df), content_hash(df))


def full_content_json(df) -> str:
    """确定性序列化完整 OHLCV 内容（含 header），用于不可变快照落库与历史重建。"""
    d = _sorted_dates(df)
    rows = []
    for _, r in d.iterrows():
        row = {"date": r["date"]}
        for c in _PRICE_FIELDS:
            v = r.get(c)
            if v is None or (isinstance(v, float) and v != v):
                row[c] = None
            else:
                try:
                    row[c] = float(v)
                except (TypeError, ValueError):
                    row[c] = v
        rows.append(row)
    return json.dumps({"header": _header(df), "rows": rows}, ensure_ascii=False,
                      separators=(",", ":"), sort_keys=True)


def df_from_content_json(content_json) -> pd.DataFrame:
    """从 full_content_json 重建 DataFrame（含 attrs），用于历史行情重建/校验。"""
    obj = json.loads(content_json)
    df = pd.DataFrame(obj["rows"])
    hdr = obj.get("header", {})
    df.attrs = {"source": hdr.get("source"), "adjust": hdr.get("adjust"),
                "adjust_factor_version": hdr.get("adjust_factor_version"),
                "data_asof": hdr.get("data_asof"), "schema_version": hdr.get("schema_version")}
    return df


def data_snapshot_fields(df) -> dict:
    """data_snapshot_metadata 落库所需字段（含内容、hash、日期范围、schema/复权版本）。"""
    d = _sorted_dates(df)
    attrs = dict(getattr(df, "attrs", {}) or {})
    return {
        "source": attrs.get("source", "unknown"),
        "adjust": attrs.get("adjust", "unknown"),
        "adjust_method": attrs.get("adjust", "unknown"),
        "adjust_factor_version": attrs.get("adjust_factor_version"),
        "source_version": source_version(df),
        "data_asof": attrs.get("data_asof"),
        "fetched_at": attrs.get("fetched_at"),          # 真实抓取时间；未知=None（不用 asof 代替）
        "content_hash": content_hash(df),
        "row_count": int(len(d)),
        "date_min": (d["date"].iloc[0] if len(d) else None),
        "date_max": (d["date"].iloc[-1] if len(d) else None),
        "schema_version": CONTENT_VERSION,
        "content_json": full_content_json(df),
    }
