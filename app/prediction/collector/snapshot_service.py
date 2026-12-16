"""增量12：不可变 Data Snapshot + Feature Snapshot（分阶段结果 + 诚实 PIT 分类 + 安全重分类）。

增量12.2（真实 PIT 采集闭环 + 预测时点一致性）：
P0-02：observe_and_snapshot 在保存 Data Snapshot 后，创建**本地采集证据 local_capture_evidence**
       （evidence_type=local_capture），并通过 verify_local_capture_evidence() **重算内容哈希**校验；
       证据与 Data Snapshot 精确绑定；不能凭创建记录自动 verified。
P0-01：记录每条样本的真实 prediction_at = max(fetched_at, feature_computed_at)（特征可用之后），
       供生产训练使用真实预测时点，不再依赖固定 15:00 推导。
P0-04：classify_pit 加固——data_as_of 缺失不判通过；data_as_of > 预测截止日拒绝；
       feature_available_at / fetched_at / first_observed_at / vendor_published_at 晚于预测时点拒绝；
       vendor 缺失时需已验证本地采集证据（否则降级 forward_observed）；forward_observed ≠ strict_pit_pass。
P1-01：所有事件时间带时区（Asia/Shanghai，timeutil），first_observed_at 与 fetched_at 语义分离。
"""
from __future__ import annotations

import pandas as pd

from .. import data_versioning as dv
from .. import phase1_store
from .. import feature_snapshot
from .. import timeutil

PIT_RULE_VERSION = "pit_v2"

HISTORICAL_NON_PIT = "historical_non_pit"
FORWARD_OBSERVED = "forward_observed"
STRICT_PIT_PASS = "strict_pit_pass"
UNKNOWN = "unknown"
BLOCKED = "blocked"


def _now_iso():
    return timeutil.now_iso()


def _day(ts):
    return ts.strftime("%Y-%m-%d") if ts is not None else None


def classify_pit(data_as_of, first_observed_at, vendor_published_at=None,
                 fetched_at=None, prediction_cutoff=None,
                 feature_available_at=None, local_evidence_verified=None) -> str:
    """诚实 PIT 时间分类（初步时间分类；完整训练资格见 models/multitarget 数据集构建）。

    返回 historical_non_pit | forward_observed | strict_pit_pass | unknown | blocked。
    forward_observed ≠ strict_pit_pass：无 prediction_cutoff 绝不 strict。
    local_evidence_verified=False（调用方显式声明本地证据缺失/未通过）→ 降级 forward_observed。
    local_evidence_verified=None 表示调用方未提供证据信息（时间分类口径）。
    """
    fo = timeutil.to_aware(first_observed_at)
    if fo is None:
        return UNKNOWN
    # P0-04：data_as_of 缺失不能仅凭首次观察时间判为严格通过
    if not data_as_of:
        return UNKNOWN
    do = timeutil.to_aware(data_as_of)
    if do is None:
        return UNKNOWN
    # 回填：数据日期早于首次观察日期 → 历史回填
    if _day(do) < _day(fo):
        return HISTORICAL_NON_PIT
    # 无明确预测时点 → 最多 forward_observed
    if not prediction_cutoff:
        return FORWARD_OBSERVED
    pc = timeutil.to_aware(prediction_cutoff)
    if pc is None:
        return UNKNOWN
    # 首次观察晚于预测时点
    if fo > pc:
        return HISTORICAL_NON_PIT
    # 数据日期晚于预测截止日期 → 拒绝
    if _day(do) > _day(pc):
        return BLOCKED
    # 采集完成时间晚于预测时点 → 不可用
    if fetched_at:
        fa = timeutil.to_aware(fetched_at)
        if fa is not None and fa > pc:
            return HISTORICAL_NON_PIT
    # 特征可用时间晚于预测时点 → 不可用
    if feature_available_at:
        fav = timeutil.to_aware(feature_available_at)
        if fav is not None and fav > pc:
            return BLOCKED
    # 供应商发布时间晚于预测时点
    if vendor_published_at:
        vp = timeutil.to_aware(vendor_published_at)
        if vp is not None and vp > pc:
            return HISTORICAL_NON_PIT
    # 来源证据：vendor 缺失且调用方显式声明本地证据未通过 → 仅 forward_observed
    if not vendor_published_at and local_evidence_verified is False:
        return FORWARD_OBSERVED
    return STRICT_PIT_PASS


def _build_feature(symbol, df, trade_date, dsid, source_data_available_at):
    try:
        snap = feature_snapshot.build_snapshot(
            str(symbol), df, anchor_date=trade_date,
            source_data_available_at=source_data_available_at, source_data_snapshot_id=dsid)
        fsid = phase1_store.save_feature_snapshot(snap)
        return {"ok": True, "feature_snapshot_id": fsid,
                "feature_computed_at": _now_iso(), "error": None}
    except Exception as e:  # noqa
        return {"ok": False, "feature_snapshot_id": None, "feature_computed_at": None,
                "error": "%s: %s" % (type(e).__name__, str(e)[:300]), "error_at": _now_iso()}


def _create_local_evidence(symbol, dsid, fields, fetched_at):
    """为某 Data Snapshot 创建并校验本地采集证据（local_capture）。返回 (evidence_id, verified, reasons)。"""
    try:
        ch = fields.get("content_hash")
        rec = {
            "evidence_type": "local_capture",
            "provider": fields.get("source"),
            "dataset": "ohlcv",
            "symbol": str(symbol),
            "data_snapshot_id": dsid,
            "data_vintage_id": "local_%s" % dsid,
            "content_hash": ch,
            "source_version": fields.get("source_version"),
            "adjust_method": fields.get("adjust_method"),
            "adjust_factor_version": fields.get("adjust_factor_version"),
            "schema_version": fields.get("schema_version"),
            "captured_at": fetched_at,
            "fetched_at": fetched_at,
            "evidence_uri": "sqlite://data_snapshot_metadata/%s" % dsid,
            "verification_status": "pending",
        }
        eid = phase1_store.save_local_capture_evidence(rec)
        vr = phase1_store.verify_local_capture_evidence(eid)
        return eid, bool(vr.get("ok")), vr.get("reasons", [])
    except Exception as e:  # noqa
        return None, False, ["local_evidence_create_failed:%s" % type(e).__name__]


def observe_and_snapshot(symbol, df, trade_date, first_observed_at=None, vendor_published_at=None, prediction_cutoff=None):
    """保存不可变 Data Snapshot（幂等）+ 本地采集证据 + 绑定源快照的 Feature Snapshot。

    返回 {data:{...}, feature:{...}, pit_class, pit_rule_version,
          local_capture_evidence_id, evidence_verified, prediction_at}。
    """
    first_observed_at = first_observed_at or _now_iso()
    fetched_at = _now_iso()
    try:
        fields = dv.data_snapshot_fields(df)
        data_as_of = fields.get("data_asof")
        if not data_as_of and len(df):
            data_as_of = str(pd.Timestamp(df["date"].iloc[-1]).strftime("%Y-%m-%d"))
        dsid = phase1_store.save_data_snapshot_metadata(
            str(symbol), fields["source"], fields["adjust"], data_as_of, fields["content_hash"],
            content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
            date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at=fetched_at,
            content_json=fields.get("content_json"), source_version=fields.get("source_version"),
            adjust_method=fields.get("adjust_method"), adjust_factor_version=fields.get("adjust_factor_version"))
        # 本地采集证据（P0-02）
        lce_id, ev_ok, ev_reasons = _create_local_evidence(symbol, dsid, fields, fetched_at)
        data = {"ok": True, "data_snapshot_id": dsid, "content_hash": fields["content_hash"],
                "data_as_of": data_as_of, "first_observed_at": first_observed_at,
                "vendor_published_at": vendor_published_at, "fetched_at": fetched_at,
                "schema_version": fields["schema_version"],
                "local_capture_evidence_id": lce_id, "evidence_verified": ev_ok,
                "evidence_reasons": ev_reasons, "error": None}
    except Exception as e:  # noqa  Data Snapshot 失败 → 整体失败
        return {"data": {"ok": False, "data_snapshot_id": None, "content_hash": None,
                         "data_as_of": None, "first_observed_at": first_observed_at,
                         "vendor_published_at": vendor_published_at, "fetched_at": fetched_at,
                         "local_capture_evidence_id": None, "evidence_verified": False,
                         "error": "%s: %s" % (type(e).__name__, str(e)[:300])},
                "feature": {"ok": False, "feature_snapshot_id": None, "feature_computed_at": None,
                            "error": "skipped_due_to_data_failure", "error_at": _now_iso()},
                "pit_class": "unknown", "pit_rule_version": PIT_RULE_VERSION,
                "local_capture_evidence_id": None, "evidence_verified": False, "prediction_at": None}

    feat = _build_feature(symbol, df, trade_date, data["data_snapshot_id"], first_observed_at)
    # P0-01：真实预测时点 = max(fetched_at, feature_computed_at)（特征可用之后）
    prediction_at = None
    if feat.get("ok") and feat.get("feature_computed_at"):
        a = timeutil.to_aware(fetched_at)
        b = timeutil.to_aware(feat.get("feature_computed_at"))
        prediction_at = (max(a, b).isoformat() if (a is not None and b is not None) else feat.get("feature_computed_at"))
    pit_class = classify_pit(data_as_of,
                             first_observed_at,
                             vendor_published_at=vendor_published_at,
                             fetched_at=fetched_at,
                             prediction_cutoff=prediction_cutoff,
                             feature_available_at=feat.get("feature_computed_at"),
                             local_evidence_verified=ev_ok)
    return {"data": data, "feature": feat, "pit_class": pit_class, "pit_rule_version": PIT_RULE_VERSION,
            "local_capture_evidence_id": lce_id, "evidence_verified": ev_ok, "prediction_at": prediction_at}


def rebuild_feature_only(symbol, df, trade_date, data_snapshot_id, source_data_available_at=None):
    return _build_feature(symbol, df, trade_date, data_snapshot_id, source_data_available_at or _now_iso())


def reclassify_states():
    """P0-01 安全迁移：仅依据已存证据列重算 pit_class，不改写原始证据。"""
    from . import collection_repository as crepo
    states = crepo.list_states()
    updated = 0
    changes = []
    for st in states:
        old = st.get("pit_class")
        new = classify_pit(st.get("data_as_of"), st.get("first_observed_at"),
                           vendor_published_at=st.get("vendor_published_at"),
                           fetched_at=st.get("fetched_at"),
                           prediction_cutoff=st.get("prediction_cutoff"),
                           feature_available_at=st.get("feature_computed_at"))
        if new != old:
            crepo.upsert_state(st["symbol"], st["trade_date"], pit_class=new,
                               pit_rule_version=PIT_RULE_VERSION)
            updated += 1
            changes.append({"symbol": st["symbol"], "trade_date": st["trade_date"], "old": old, "new": new})
    return {"updated": updated, "scanned": len(states), "changes": changes}
