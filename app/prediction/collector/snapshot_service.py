"""增量11 Task A：不可变 Data Snapshot + 绑定来源的 Feature Snapshot 创建。

关键语义（对齐报告）：区分 first_observed_at 与 vendor_published_at；历史回填行情标记 historical_non_pit，
不得进入 Strict PIT Production；同内容幂等（同 content_hash → 同 snapshot_id，不覆盖）。
"""
from __future__ import annotations

import datetime as _dt

import pandas as pd

from .. import data_versioning as dv
from .. import phase1_store
from .. import feature_snapshot


def classify_pit(data_as_of, first_observed_at) -> str:
    """PIT 类别：数据日期明显早于首次观察（>=2 自然日）→ historical_non_pit；否则 forward 实时观察。"""
    try:
        do = pd.Timestamp(data_as_of)
        fo = pd.Timestamp(str(first_observed_at)[:10])
        if (fo - do).days >= 2:
            return "historical_non_pit"
        return "real_pit_forward"
    except Exception:
        return "unknown"


def observe_and_snapshot(symbol, df, trade_date):
    """保存不可变 Data Snapshot，并创建绑定 source_data_snapshot_id 的 Feature Snapshot。

    返回 {data_snapshot_id, feature_snapshot_id, content_hash, data_as_of,
          first_observed_at, vendor_published_at, pit_class}。
    """
    fields = dv.data_snapshot_fields(df)
    first_observed_at = _dt.datetime.now().isoformat(timespec="seconds")
    data_as_of = fields.get("data_asof")
    if not data_as_of and len(df):
        data_as_of = str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))
    pit_class = classify_pit(data_as_of, first_observed_at)

    dsid = phase1_store.save_data_snapshot_metadata(
        str(symbol), fields["source"], fields["adjust"], data_as_of, fields["content_hash"],
        content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
        date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at=first_observed_at,
        content_json=fields.get("content_json"), source_version=fields.get("source_version"),
        adjust_method=fields.get("adjust_method"), adjust_factor_version=fields.get("adjust_factor_version"))

    fsid = None
    try:
        snap = feature_snapshot.build_snapshot(
            str(symbol), df, anchor_date=trade_date,
            source_data_available_at=first_observed_at, source_data_snapshot_id=dsid)
        fsid = phase1_store.save_feature_snapshot(snap)
    except Exception:
        fsid = None

    return {
        "data_snapshot_id": dsid, "feature_snapshot_id": fsid,
        "content_hash": fields["content_hash"], "data_as_of": data_as_of,
        "first_observed_at": first_observed_at, "vendor_published_at": None,
        "pit_class": pit_class,
    }
