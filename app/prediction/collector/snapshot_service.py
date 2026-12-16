"""增量12：不可变 Data Snapshot + Feature Snapshot（分阶段结果 + 诚实 PIT 分类 + 安全重分类）。

增量12.1 P0-02（Strict PIT 必须有明确预测时点证据）：
- 明确区分 5 类：historical_non_pit / forward_observed / strict_pit_pass / unknown / blocked；
- forward_observed ≠ strict_pit_pass：**没有明确 prediction_cutoff 时不得声称 Strict PIT 通过**；
- Strict PIT 通过要求：明确 prediction_cutoff，且 first_observed_at <= prediction_cutoff，
  且 fetched_at（真实采集完成时间，若记录）<= prediction_cutoff，
  且 vendor_published_at（若记录）<= prediction_cutoff；
- 不得根据 data_as_of 日期推断发布时间；data_as_of 日期 < first_observed_at 日期即回填 → historical_non_pit；
- 所有比较用带时区时间戳（Asia/Shanghai），禁止 naive/aware 混用（统一由 timeutil 处理）；
- vendor_published_at 缺失保持 NULL；fetched_at 记录真实采集完成时间（不再伪造=first_observed）；
- 保存 PIT 规则版本 PIT_RULE_VERSION，随结果一并落库便于历史可追溯。

增量12.1 P1-01：所有事件时间采用带时区 ISO 8601（Asia/Shanghai）；naive 视为业务时区，
不依赖系统本地时区；first_observed_at 与 fetched_at 记录各自真实语义（不强行相等）。

P0-02（分阶段结果，失败不冒充成功）：observe_and_snapshot 返回 data / feature 两段各自结果，
Feature 失败时返回 error（类型+消息+时间），不静默吞、不把 data 成功当 feature 成功。
"""
from __future__ import annotations

import pandas as pd

from .. import data_versioning as dv
from .. import phase1_store
from .. import feature_snapshot
from .. import timeutil

# 增量12.1 P0-02：PIT 判定规则版本（随分类结果一并落库，便于历史可追溯）
PIT_RULE_VERSION = "pit_v2"

# 五类 PIT 分类（诚实语义）
HISTORICAL_NON_PIT = "historical_non_pit"   # 历史回填 / 该时点不可用
FORWARD_OBSERVED = "forward_observed"        # 同日前向观察，但未绑定 prediction_cutoff
STRICT_PIT_PASS = "strict_pit_pass"          # 明确预测时点且证据齐备
UNKNOWN = "unknown"
BLOCKED = "blocked"


def _now_iso():
    return timeutil.now_iso()


def classify_pit(data_as_of, first_observed_at, vendor_published_at=None,
                 fetched_at=None, prediction_cutoff=None) -> str:
    """诚实 PIT 分类（禁止无 prediction_cutoff 却判 strict_pit_pass）。

    返回 'historical_non_pit' | 'forward_observed' | 'strict_pit_pass' | 'unknown' | 'blocked'。
    """
    fo = timeutil.to_aware(first_observed_at)
    if fo is None:
        return UNKNOWN
    do = timeutil.to_aware(data_as_of) if data_as_of else None

    # 回填判定：数据日期早于首次观察日期 → 历史回填（该预测时点不可用）
    if data_as_of:
        if do is None:
            return UNKNOWN
        if do.strftime("%Y-%m-%d") < fo.strftime("%Y-%m-%d"):
            return HISTORICAL_NON_PIT

    # 无明确预测时点：最多只能 forward_observed，绝不能声称 strict_pit_pass
    if not prediction_cutoff:
        if do is None:
            return UNKNOWN
        return FORWARD_OBSERVED

    pc = timeutil.to_aware(prediction_cutoff)
    if pc is None:
        return UNKNOWN
    # 首次观察晚于预测时点 → 该时点不可用
    if fo > pc:
        return HISTORICAL_NON_PIT
    # 真实采集完成时间晚于预测时点 → 该时点尚不可用（不得用未来采集的数据冒充 PIT）
    if fetched_at:
        fa = timeutil.to_aware(fetched_at)
        if fa is not None and fa > pc:
            return HISTORICAL_NON_PIT
    # 供应商发布时间晚于预测时点 → 该时点尚不可用
    if vendor_published_at:
        vp = timeutil.to_aware(vendor_published_at)
        if vp is not None and vp > pc:
            return HISTORICAL_NON_PIT
    return STRICT_PIT_PASS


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

    返回 {data:{ok,data_snapshot_id,content_hash,data_as_of,first_observed_at,vendor_published_at,
              fetched_at,error}, feature:{ok,feature_snapshot_id,feature_computed_at,error,error_at},
          pit_class, pit_rule_version}。
    """
    # P1-01：first_observed_at（首次观察）与 fetched_at（本次采集完成）记录各自真实语义
    first_observed_at = first_observed_at or _now_iso()
    fetched_at = _now_iso()
    try:
        fields = dv.data_snapshot_fields(df)
        data_as_of = fields.get("data_asof")
        if not data_as_of and len(df):
            data_as_of = str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))
        pit_class = classify_pit(data_as_of, first_observed_at,
                                 vendor_published_at=vendor_published_at,
                                 fetched_at=fetched_at,
                                 prediction_cutoff=prediction_cutoff)
        dsid = phase1_store.save_data_snapshot_metadata(
            str(symbol), fields["source"], fields["adjust"], data_as_of, fields["content_hash"],
            content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
            date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at=fetched_at,
            content_json=fields.get("content_json"), source_version=fields.get("source_version"),
            adjust_method=fields.get("adjust_method"), adjust_factor_version=fields.get("adjust_factor_version"))
        data = {"ok": True, "data_snapshot_id": dsid, "content_hash": fields["content_hash"],
                "data_as_of": data_as_of, "first_observed_at": first_observed_at,
                "vendor_published_at": vendor_published_at, "fetched_at": fetched_at, "error": None}
    except Exception as e:  # noqa  Data Snapshot 失败 → 整体失败（不得冒充成功）
        return {"data": {"ok": False, "data_snapshot_id": None, "content_hash": None,
                         "data_as_of": None, "first_observed_at": first_observed_at,
                         "vendor_published_at": vendor_published_at, "fetched_at": fetched_at,
                         "error": "%s: %s" % (type(e).__name__, str(e)[:300])},
                "feature": {"ok": False, "feature_snapshot_id": None, "feature_computed_at": None,
                            "error": "skipped_due_to_data_failure", "error_at": _now_iso()},
                "pit_class": "unknown", "pit_rule_version": PIT_RULE_VERSION}

    feat = _build_feature(symbol, df, trade_date, data["data_snapshot_id"], first_observed_at)
    return {"data": data, "feature": feat, "pit_class": pit_class, "pit_rule_version": PIT_RULE_VERSION}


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
            crepo.upsert_state(st["symbol"], st["trade_date"], pit_class=new,
                               pit_rule_version=PIT_RULE_VERSION)
            updated += 1
            changes.append({"symbol": st["symbol"], "trade_date": st["trade_date"], "old": old, "new": new})
    return {"updated": updated, "scanned": len(states), "changes": changes}
