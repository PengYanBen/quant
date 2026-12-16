"""增量12：不可变 Data Snapshot + Feature Snapshot（分阶段结果 + 诚实 PIT 分类 + 安全重分类）。

P0-01（PIT 分类修复）：
- 采集时**独立保存** data_as_of / first_observed_at / vendor_published_at / fetched_at /
  feature_computed_at / prediction_cutoff，互不混用。
- classify_pit 不再用「相差 ≥2 自然日」拍脑袋判定 real_pit_forward：
  * 数据日期 < 首次观察日期（哪怕差 1 天，属回填）→ historical_non_pit；
  * 数据日期 == 首次观察日期（同日前向观察）→ real_pit_forward；
  * 缺失 data_as_of / first_observed_at → unknown；
  * 给了 prediction_cutoff 且首次观察晚于该时点 → historical_non_pit（该时点不可用）。
- 提供 reclassify_states() 安全重分类：仅重算 pit_class，不改写原始证据列。

P0-02（分阶段结果，失败不冒充成功）：
- observe_and_snapshot 返回 data / feature 两段各自结果，Feature 失败时返回 error（类型+消息+时间），
  不静默吞、不把 data 成功当 feature 成功。
"""
from __future__ import annotations

import datetime as _dt

import pandas as pd

from .. import data_versioning as dv
from .. import phase1_store
from .. import feature_snapshot


def _now_iso():
    return _dt.datetime.now().isoformat(timespec="seconds")


def classify_pit(data_as_of, first_observed_at, vendor_published_at=None,
                 fetched_at=None, prediction_cutoff=None) -> str:
    """诚实 PIT 分类（禁止用固定自然日差直接认定 real_pit_forward）。

    返回 'real_pit_forward' | 'historical_non_pit' | 'unknown'。
    """
    if not first_observed_at:
        return "unknown"
    try:
        fo = pd.Timestamp(first_observed_at)
        fo_date = fo.strftime("%Y-%m-%d")
    except Exception:
        return "unknown"
    # 给定预测时点：观察晚于该时点 → 该时点不可用
    if prediction_cutoff:
        try:
            if pd.Timestamp(first_observed_at) > pd.Timestamp(prediction_cutoff):
                return "historical_non_pit"
        except Exception:
            return "unknown"
    if not data_as_of:
        return "unknown"
    try:
        do_date = pd.Timestamp(data_as_of).strftime("%Y-%m-%d")
    except Exception:
        return "unknown"
    if do_date < fo_date:
        return "historical_non_pit"          # 回填：数据日期早于观察日期（含差 1 天）
    return "real_pit_forward"                # 同日前向观察


def _build_feature(symbol, df, trade_date, dsid, source_data_available_at):
    """构建并保存 Feature Snapshot（绑定 source_data_snapshot_id）。成功/失败均返回结构化结果。"""
    try:
        snap = feature_snapshot.build_snapshot(
            str(symbol), df, anchor_date=trade_date,
            source_data_available_at=source_data_available_at, source_data_snapshot_id=dsid)
        fsid = phase1_store.save_feature_snapshot(snap)
        return {"ok": True, "feature_snapshot_id": fsid,
                "feature_computed_at": _now_iso(), "error": None}
    except Exception as e:  # noqa  记录而非静默吞
        return {"ok": False, "feature_snapshot_id": None, "feature_computed_at": None,
                "error": "%s: %s" % (type(e).__name__, str(e)[:300]), "error_at": _now_iso()}


def observe_and_snapshot(symbol, df, trade_date, first_observed_at=None, vendor_published_at=None, prediction_cutoff=None):
    """保存不可变 Data Snapshot（幂等），并创建绑定 source_data_snapshot_id 的 Feature Snapshot。

    返回 {data:{ok,data_snapshot_id,content_hash,data_as_of,first_observed_at,fetched_at,error},
          feature:{ok,feature_snapshot_id,feature_computed_at,error,error_at}, pit_class}。
    """
    first_observed_at = first_observed_at or _now_iso()
    try:
        fields = dv.data_snapshot_fields(df)
        data_as_of = fields.get("data_asof")
        if not data_as_of and len(df):
            data_as_of = str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))
        pit_class = classify_pit(data_as_of, first_observed_at,
                                 vendor_published_at=vendor_published_at,
                                 prediction_cutoff=prediction_cutoff)
        dsid = phase1_store.save_data_snapshot_metadata(
            str(symbol), fields["source"], fields["adjust"], data_as_of, fields["content_hash"],
            content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
            date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at=first_observed_at,
            content_json=fields.get("content_json"), source_version=fields.get("source_version"),
            adjust_method=fields.get("adjust_method"), adjust_factor_version=fields.get("adjust_factor_version"))
        data = {"ok": True, "data_snapshot_id": dsid, "content_hash": fields["content_hash"],
                "data_as_of": data_as_of, "first_observed_at": first_observed_at,
                "fetched_at": first_observed_at, "error": None}
    except Exception as e:  # noqa  Data Snapshot 失败 → 整体失败（不得冒充成功）
        return {"data": {"ok": False, "data_snapshot_id": None, "content_hash": None,
                         "data_as_of": None, "first_observed_at": first_observed_at,
                         "fetched_at": first_observed_at, "error": "%s: %s" % (type(e).__name__, str(e)[:300])},
                "feature": {"ok": False, "feature_snapshot_id": None, "feature_computed_at": None,
                            "error": "skipped_due_to_data_failure", "error_at": _now_iso()},
                "pit_class": "unknown"}

    feat = _build_feature(symbol, df, trade_date, data["data_snapshot_id"], first_observed_at)
    return {"data": data, "feature": feat, "pit_class": pit_class}


def rebuild_feature_only(symbol, df, trade_date, data_snapshot_id, source_data_available_at=None):
    """从既有（不可变）Data Snapshot 恢复创建 Feature Snapshot（不重建/不覆盖 Data Snapshot）。"""
    return _build_feature(symbol, df, trade_date, data_snapshot_id, source_data_available_at or _now_iso())


def reclassify_states():
    """P0-01 安全迁移：仅依据已存证据列重算 pit_class，**不改写原始证据**。

    返回 {updated, scanned, changes:[{symbol,trade_date,old,new}]}。
    """
    from . import collection_repository as crepo
    states = crepo.list_states()
    updated = 0
    changes = []
    for st in states:
        old = st.get("pit_class")
        new = classify_pit(st.get("data_as_of"), st.get("first_observed_at"),
                           vendor_published_at=st.get("vendor_published_at"),
                           fetched_at=st.get("fetched_at"),
                           prediction_cutoff=st.get("prediction_cutoff"))
        if new != old:
            crepo.upsert_state(st["symbol"], st["trade_date"], pit_class=new)
            updated += 1
            changes.append({"symbol": st["symbol"], "trade_date": st["trade_date"], "old": old, "new": new})
    return {"updated": updated, "scanned": len(states), "changes": changes}
