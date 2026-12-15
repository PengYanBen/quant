"""Feature Snapshot 构建（Phase 1 · Task B）+ 审查报告 P0-2 / P1-6 修复。

目的：记录「每次历史预测当时用了哪些特征、每个特征何时真正可用、原始数据版本」，
以满足严格 PIT 可追溯。禁止丢失特征名/计算版本/可用时间/原始数据版本/计算时间。

修复：
- P0-2：``source_data_version`` 改用 data_versioning（含内容级 SHA-256），历史行情内容被修订
        即产生新版本，不覆盖旧快照。
- P1-6：``available_at`` / ``per_feature_available_at`` 由「日期」升级为「带时区时间戳
        （anchor_date 收盘后 15:00）」，避免同日盘中/收盘混淆。

约定：
- 特征在 anchor_date 收盘后计算（日线派生），故 snapshot 级 available_at = anchor_date 15:00(+08:00)。
- 逐特征 available_at 全部为同一收盘后时刻（price/technical 特征均基于当日收盘）。
- 幂等：同一 (symbol, anchor_date, feature_version, source_data_version) 仅生成一份快照（稳定 snapshot_id）。
"""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

from . import feature_engineering as fe
from . import data_versioning as dv

MARKET_CLOSE_SUFFIX = "T15:00:00+08:00"


def feature_schema_version() -> str:
    return str(getattr(fe, "FEATURE_SCHEMA_VERSION", "v1"))


def registered_feature_versions() -> set:
    """已注册的特征版本集合（P2-2：调用方只能选择已注册版本，禁止随意贴版本号）。"""
    return {feature_schema_version()}


def source_data_version(df) -> str:
    """原始数据版本（含内容指纹，P0-2）。"""
    return dv.price_data_version(df)


def _det(parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
                          .encode("utf-8")).hexdigest()[:20]


def build_snapshot(symbol, df, anchor_date=None, feature_version=None, computed_at=None) -> dict:
    """构建单只股票在某 anchor_date 的特征快照。返回 snapshot dict（不写库）。"""
    symbol = str(symbol).strip()
    d = df.reset_index(drop=True).copy()
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    if anchor_date is None:
        anchor_date = d["date"].iloc[-1]
    anchor_date = pd.Timestamp(anchor_date).strftime("%Y-%m-%d")
    if anchor_date not in set(d["date"].tolist()):
        raise ValueError("anchor_date=%s 无该股行情，无法构建特征快照" % anchor_date)

    feats = fe.build_features(d)  # 与 d 同 index（0..n-1）
    idx = d.index[d["date"] == anchor_date]
    if len(idx) == 0:
        raise ValueError("anchor_date 行缺失")
    i = int(idx[0])
    row = feats.iloc[i]

    feature_values = {}
    for k, v in row.items():
        feature_values[str(k)] = None if pd.isna(v) else float(v)
    missing = sum(1 for v in feature_values.values() if v is None)
    n_feat = len(feature_values)

    fv = str(feature_version or feature_schema_version())
    sdv = source_data_version(df)
    avail_ts = "%s%s" % (anchor_date, MARKET_CLOSE_SUFFIX)   # P1-6：当日收盘后可用
    per_feature_avail = {k: avail_ts for k in feature_values}   # 价格/技术特征：当日收盘后可用
    quality = {
        "n_features": n_feat, "missing_feature_count": missing,
        "missing_ratio": (round(missing / n_feat, 4) if n_feat else 1.0),
        "ok": missing == 0,
        "per_feature_available_at": per_feature_avail,
        "event_time_rule": "daily_close_1500",
        "note": "price/technical 特征基于 anchor_date 收盘，available_at=anchor_date 15:00(+08:00) EOD；"
                "财务/新闻特征接入时须写入各自真实可用时间。",
    }
    snapshot_id = _det(["fs", symbol, anchor_date, fv, sdv])
    return {
        "snapshot_id": snapshot_id, "symbol": symbol, "anchor_date": anchor_date,
        "feature_version": fv, "feature_schema_version": feature_schema_version(),
        "source_data_version": sdv, "source_timestamp": anchor_date,
        "available_at": avail_ts, "available_at_date": anchor_date,
        "feature_values": feature_values,
        "feature_quality": quality, "missing_feature_count": missing,
        "computed_at": computed_at or time.time(), "created": time.time(),
    }
