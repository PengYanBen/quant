"""Increment 24.2 — FORWARD_CAPTURE 资格真实性加固版 validator（与严格 STRICT OOS 完全隔离）。

在 24.1 之上修复：
- P0-01：F8 只读取**持久化可信验证证据**并做全字段校验：verify_status==VERIFIED、raw/corp/adjust 全 True、
  rule_version==当前认可版本、data_version==快照版本、symbol/snapshot_id/content_hash 完全匹配。
  记录必须由可信执行入口（run_and_record_forward_verification，verification_source=trusted_verifier_run）写入；
  仅调用存储函数传 True（无 trusted 来源）会被存为 UNVERIFIED，永远不过门禁。
- P1-01：prediction_completed_at / 标签证据 captured_at 必须存在且可解析；captured_at>=prediction_completed_at；
  label_matured_at>=captured_at；label_matured_at>=prediction_completed_at；不再用 label_available_at。
- P1-02：唯一资格声明 + 审计写入在同一 SQLite 事务内完成（claim_and_audit_forward_oos）；异常整体回滚，不伪装 DUPLICATE。
- 绝不调用 _db_strict_pit、绝不产生 EVIDENCE_STRICT；FIXTURE 一律拒绝。
"""
from __future__ import annotations

import pandas as pd

from .. import phase1_store as ps
from .. import prediction_events as pe
from .. import timeutil

FORWARD_OOS_ELIGIBLE = "FORWARD_OOS_ELIGIBLE"
BLOCKED = "BLOCKED"
REJECTED = "REJECTED"
EVIDENCE_FORWARD = "FORWARD_CAPTURE"
OOS_TRACK = "FORWARD"
RULE_VERSION = ps.FORWARD_VERIFY_RULE_VERSION  # 当前认可验证规则版本

_REJECT_CODES = {
    "SYMBOL_MISMATCH", "HORIZON_MISMATCH", "LABEL_SYMBOL_MISMATCH", "LABEL_HORIZON_MISMATCH",
    "PREDICTION_EVENT_MISSING", "LABEL_MISSING",
    "FIXTURE_NOT_ALLOWED", "CAPTURE_BEFORE_ACTIVATION", "CAPTURE_AFTER_CUTOFF", "FEATURE_AFTER_CUTOFF",
    "ADJUST_FACTOR_VERSION_MISSING",
    "VERIFICATION_BINDING_MISMATCH", "VERIFICATION_RULE_VERSION_MISMATCH", "VERIFICATION_DATA_VERSION_MISMATCH",
    "LABEL_EVIDENCE_SYMBOL_MISMATCH", "LABEL_EVIDENCE_SNAPSHOT_MISMATCH", "LABEL_EVIDENCE_DATASET_INVALID",
    "LABEL_TARGET_NOT_FROM_SNAPSHOT", "LABEL_TARGET_NOT_AFTER_PREDICTION", "LABEL_EVENT_BIND_MISMATCH",
    "LABEL_NOT_FUTURE", "LABEL_SOURCE_MISSING",
    "LABEL_CAPTURED_BEFORE_PREDICTION", "LABEL_MATURED_BEFORE_CAPTURE", "LABEL_MATURED_BEFORE_PREDICTION",
    "BINDING_MISMATCH",
}


def _aware(x):
    try:
        return timeutil.to_aware(x)
    except Exception:
        return None


def _day(x):
    a = _aware(x)
    return a.strftime("%Y-%m-%d") if a is not None else None


def _input_evidence(ds, event):
    e = None
    if event.get("source_record_id"):
        e = ps.get_local_capture_evidence(evidence_id=event.get("source_record_id"))
    if e is None and ds:
        e = ps.get_local_capture_evidence(symbol=ds.get("symbol"), data_snapshot_id=ds.get("snapshot_id"))
    return e


def _label_target_from_snapshot(label):
    """核验标签目标价来自其引用快照（label.snapshot_id 在 target_date 的 close）。返回 (ok, code, detail)。"""
    snap_id = label.get("snapshot_id")
    tgt = label.get("target_date")
    tclose = label.get("target_close")
    if not snap_id:
        return False, "LABEL_EVIDENCE_SNAPSHOT_MISMATCH", "label.snapshot_id missing"
    df = ps.reconstruct_snapshot_df(snap_id)
    if df is None or len(df) == 0:
        return False, "LABEL_SNAPSHOT_UNRECONSTRUCTABLE", "cannot reconstruct %s" % snap_id
    try:
        d = df.copy()
        d["_d"] = pd.to_datetime(d["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        row = d[d["_d"] == str(tgt)]
    except Exception as e:  # noqa
        return False, "LABEL_SNAPSHOT_UNRECONSTRUCTABLE", type(e).__name__
    if len(row) == 0:
        return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "target %s not in snapshot %s" % (tgt, snap_id)
    # A genuine target-day bar must contain usable OHLC, not merely a matching close.
    import math
    for col in ("open", "high", "low", "close"):
        if col not in row.columns:
            return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "target %s missing %s" % (tgt, col)
        try:
            value = float(row[col].iloc[-1])
        except Exception:
            return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "target %s invalid %s" % (tgt, col)
        if not math.isfinite(value) or value <= 0:
            return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "target %s invalid %s" % (tgt, col)
    if tclose is None:
        return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "label.target_close is None"
    try:
        snap_close = float(row["close"].iloc[-1])
        if abs(snap_close - float(tclose)) > 1e-6 * max(1.0, abs(snap_close)):
            return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "%s!=%s" % (snap_close, tclose)
    except Exception:
        return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "compare_failed"
    return True, None, {"snapshot_close": snap_close}


def validate_forward_oos(prediction_event_id, label_id, *, expected_symbol=None, expected_horizon=None,
                         model_info=None, fixture_mode=False, persist_audit=True) -> dict:
    model_info = model_info or {}
    checks, reasons = {}, []

    def chk(name, ok, detail=None):
        checks[name] = {"ok": bool(ok), "detail": detail}
        return bool(ok)

    def fail(code, detail=None):
        reasons.append({"code": code, "detail": detail})

    event = pe.get_prediction_event(prediction_event_id)
    if not event:
        fail("PREDICTION_EVENT_MISSING")
        return _finish(prediction_event_id, label_id, checks, reasons, event, None, persist_audit)
    label = ps.get_multitarget_label(label_id)
    if not label:
        fail("LABEL_MISSING")
        return _finish(prediction_event_id, label_id, checks, reasons, event, None, persist_audit)

    sym = str(event.get("symbol") or "")
    hor = str(event.get("horizon") or "")
    ds = ps.get_data_snapshot(event.get("input_data_snapshot_id"))
    fs = ps.get_feature_snapshot(event.get("feature_snapshot_id"))
    ev = _input_evidence(ds, event)
    cutoff = _aware(event.get("prediction_cutoff"))
    pred_completed = _aware(event.get("prediction_completed_at"))

    # P1-01：prediction_completed_at 必须存在且可解析
    chk("P1_prediction_completed_present", pred_completed is not None)
    if pred_completed is None:
        fail("PREDICTION_COMPLETED_MISSING")

    if expected_symbol is not None and str(expected_symbol) != sym:
        fail("SYMBOL_MISMATCH")
    if expected_horizon is not None and str(expected_horizon) != hor:
        fail("HORIZON_MISMATCH")
    if str(label.get("symbol") or "") != sym:
        fail("LABEL_SYMBOL_MISMATCH")
    if str(label.get("horizon") or "") != hor:
        fail("LABEL_HORIZON_MISMATCH")

    is_fixture = bool(fixture_mode or event.get("is_test_fixture") or model_info.get("is_test_fixture")
                      or label.get("is_test_fixture"))
    chk("F1_not_fixture", not is_fixture)
    if is_fixture:
        fail("FIXTURE_NOT_ALLOWED")

    act = ps.get_collector_activation()
    act_at = _aware(act.get("activation_at_utc")) if act else None
    cap_at = _aware(ev.get("captured_at")) if ev else None
    data_as_of = ds.get("data_asof") if ds else None
    chk("F2_collector_activation", bool(act_at))
    if not act_at:
        fail("NO_COLLECTOR_ACTIVATION")
    else:
        after_act = bool(cap_at and cap_at >= act_at)
        not_backfill = bool(not (data_as_of and _day(data_as_of) and _day(data_as_of) < _day(act.get("activation_at_utc"))))
        chk("F2_capture_after_activation", after_act)
        chk("F2_not_backfill", not_backfill)
        if not after_act or not not_backfill:
            fail("CAPTURE_BEFORE_ACTIVATION")

    ok3 = bool(cap_at and cutoff and cap_at <= cutoff)
    chk("F3_capture_le_cutoff", ok3)
    if not ok3:
        fail("CAPTURE_AFTER_CUTOFF")

    feat_at = _aware((fs or {}).get("computed_at")) or _aware((fs or {}).get("available_at"))
    ok4 = bool(feat_at and cutoff and feat_at <= cutoff)
    chk("F4_feature_le_cutoff", ok4)
    if not ok4:
        fail("FEATURE_AFTER_CUTOFF")

    ok5 = bool(ds and fs and str((fs or {}).get("source_data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
               and str((ds or {}).get("symbol")) == sym)
    chk("F5_snapshot_bound", ok5)
    if not ok5:
        fail("SNAPSHOT_MISSING" if not (ds and fs) else "SNAPSHOT_BIND_MISMATCH")

    ok6 = bool(ev)
    chk("F6_capture_evidence_present", ok6)
    if not ok6:
        fail("CAPTURE_EVIDENCE_MISSING")

    if ev and ev.get("evidence_id"):
        vr = ps.verify_local_capture_evidence(ev["evidence_id"])
        chk("F7_content_hash_verified", bool(vr.get("ok")), vr.get("reasons"))
        if not vr.get("ok"):
            rs = [str(x) for x in (vr.get("reasons") or [])]
            if any("adjust_factor_version" in x for x in rs):
                fail("ADJUST_FACTOR_VERSION_MISSING", rs)
            elif any("hash" in x for x in rs):
                fail("CONTENT_HASH_MISMATCH", rs)
            else:
                fail("CAPTURE_EVIDENCE_MISSING", rs)
    else:
        chk("F7_content_hash_verified", False, "no_input_evidence")

    # P1-01 输入链三方绑定
    bind_ok = bool(
        ds and fs and ev
        and str(event.get("input_data_snapshot_id")) == str(ds.get("snapshot_id"))
        and str((fs or {}).get("source_data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
        and str((ev or {}).get("data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
        and str((ev or {}).get("symbol")) == sym)
    chk("P1_input_binding", bind_ok)
    if not bind_ok:
        fail("BINDING_MISMATCH")

    # F8 数据真实性+公司行为+复权：只读持久化可信验证证据，全字段校验（P0-01）
    ds_hash = (ds or {}).get("content_hash")
    ds_ver = (ds or {}).get("source_version")
    vf = ps.get_forward_verification_evidence(data_snapshot_id=event.get("input_data_snapshot_id"), content_hash=ds_hash)
    chk("F8_verification_record", bool(vf))
    if not vf:
        fail("VERIFICATION_EVIDENCE_MISSING")
    else:
        bind = (str(vf.get("symbol")) == sym
                and str(vf.get("data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
                and str(vf.get("content_hash")) == str(ds_hash))
        chk("F8_verification_binding", bind)
        if not bind:
            fail("VERIFICATION_BINDING_MISMATCH", {"vf": {k: vf.get(k) for k in ("symbol", "data_snapshot_id", "content_hash")}})
        elif str(vf.get("rule_version")) != RULE_VERSION:
            fail("VERIFICATION_RULE_VERSION_MISMATCH", {"vf": vf.get("rule_version"), "expected": RULE_VERSION})
        elif str(vf.get("data_version")) != str(ds_ver):
            fail("VERIFICATION_DATA_VERSION_MISMATCH", {"vf": vf.get("data_version"), "snapshot": ds_ver})
        elif str(vf.get("verification_source")) != ps.TRUSTED_VERIFICATION_SOURCE:
            fail("VERIFICATION_NOT_TRUSTED", vf.get("verification_source"))
        elif str(vf.get("verify_status")) != "VERIFIED":
            fail("VERIFICATION_STATUS_NOT_VERIFIED", vf.get("verify_status"))
        elif not vf.get("raw_verified"):
            fail("RAW_NOT_VERIFIED")
        elif not vf.get("corp_verified"):
            fail("CORP_NOT_VERIFIED")
        elif not vf.get("adjust_verified"):
            fail("ADJUST_NOT_VERIFIED")

    # F9 标签来自预测之后（target_date > cutoff 日）
    tgt = label.get("target_date")
    ok9 = bool(tgt and cutoff and _day(tgt) and _day(tgt) > cutoff.strftime("%Y-%m-%d"))
    chk("F9_label_future", ok9)
    if not ok9:
        fail("LABEL_NOT_FUTURE")

    # F10 标签采集证据实际核验 + 时间完整性（P0-02 / P1-01）
    lcap = label.get("local_capture_evidence_id")
    lev = ps.get_local_capture_evidence(evidence_id=lcap) if lcap else None
    lev_cap = _aware(lev.get("captured_at")) if lev else None
    if not lcap:
        chk("F10_label_evidence", False, "no local_capture_evidence_id")
        fail("LABEL_NOT_CAPTURED")
    elif not lev:
        chk("F10_label_evidence", False, "evidence not found: %s" % lcap)
        fail("LABEL_EVIDENCE_MISSING")
    else:
        f10_ok = True
        if str(lev.get("symbol")) != sym:
            f10_ok = False; fail("LABEL_EVIDENCE_SYMBOL_MISMATCH", lev.get("symbol"))
        if not label.get("snapshot_id") or str(lev.get("data_snapshot_id")) != str(label.get("snapshot_id")):
            f10_ok = False; fail("LABEL_EVIDENCE_SNAPSHOT_MISMATCH",
                                 {"evidence": lev.get("data_snapshot_id"), "label_snapshot": label.get("snapshot_id")})
        if str(lev.get("dataset") or "") != "ohlcv" or not str(lev.get("provider") or "").strip() \
                or not str(lev.get("schema_version") or "").strip():
            f10_ok = False; fail("LABEL_EVIDENCE_DATASET_INVALID",
                                 {"dataset": lev.get("dataset"), "provider": lev.get("provider")})
        lvr = ps.verify_local_capture_evidence(lcap)
        if not lvr.get("ok"):
            f10_ok = False
            rs = [str(x) for x in (lvr.get("reasons") or [])]
            if any("adjust_factor_version" in x for x in rs):
                fail("ADJUST_FACTOR_VERSION_MISSING", rs)
            elif any("hash" in x for x in rs):
                fail("CONTENT_HASH_MISMATCH", rs)
            else:
                fail("LABEL_EVIDENCE_MISSING", rs)
        # 目标价必须来自标签引用的快照
        tok, tcode, tdetail = _label_target_from_snapshot(label)
        if not tok:
            f10_ok = False; fail(tcode, tdetail)
        # 采集时间必须存在；且目标为预测之后采集
        if lev_cap is None:
            f10_ok = False; fail("LABEL_CAPTURED_AT_MISSING")
        elif pred_completed is not None and lev_cap < pred_completed:
            f10_ok = False; fail("LABEL_CAPTURED_BEFORE_PREDICTION",
                                 {"captured_at": lev.get("captured_at"), "prediction_completed_at": event.get("prediction_completed_at")})
        chk("F10_label_evidence", f10_ok)

    ok_mature = str(label.get("label_status")) == "mature" and label.get("target_close") is not None
    chk("F10b_label_mature", ok_mature)
    if not ok_mature:
        fail("LABEL_NOT_MATURED")

    pev = label.get("prediction_event_id")
    # Missing binding is not acceptable: the mature label must point to its original event.
    ok11 = (bool(pev) and str(pev) == str(prediction_event_id)
            and str(label.get("symbol")) == sym and str(label.get("horizon")) == hor)
    chk("F11_label_event_bound", ok11)
    if not ok11:
        fail("LABEL_EVENT_BIND_MISMATCH")

    mv = event.get("model_version"); fv = event.get("feature_version")
    algo = (model_info.get("algorithm_version") or (pe.get_event_algo_meta(event) or {}).get("algorithm_version")
            or event.get("model_version"))
    ok12 = bool(mv and fv and algo)
    chk("F12_versions_complete", ok12, {"model_version": mv, "feature_version": fv, "algorithm_version": algo})
    if not ok12:
        fail("MODEL_VERSION_MISSING" if not (mv and fv) else "ALGO_VERSION_MISSING")

    # F13 真实成熟时间（P0-03 / P1-01）
    matured = _aware(label.get("label_matured_at"))
    if matured is None:
        chk("F13_matured_at", False, "label_matured_at missing（不得用 label_available_at 代替）")
        fail("LABEL_MATURED_AT_MISSING")
    else:
        f13_ok = True
        if pred_completed is not None and matured < pred_completed:
            f13_ok = False; fail("LABEL_MATURED_BEFORE_PREDICTION")
        if lev_cap is not None and matured < lev_cap:
            f13_ok = False; fail("LABEL_MATURED_BEFORE_CAPTURE")
        chk("F13_matured_at", f13_ok)
    fa = _aware(event.get("feature_available_at"))
    if cutoff is not None and fa is not None and fa > cutoff:
        fail("FUTURE_LEAK")

    return _finish(prediction_event_id, label_id, checks, reasons, event, label, persist_audit)


def _finish(prediction_event_id, label_id, checks, reasons, event, label, persist_audit):
    codes = {r.get("code") for r in reasons}
    if codes & _REJECT_CODES:
        status = REJECTED
        if persist_audit:
            _safe_audit(prediction_event_id, label_id, status, reasons, checks)
    elif reasons:
        status = BLOCKED
        if persist_audit:
            _safe_audit(prediction_event_id, label_id, status, reasons, checks)
    else:
        # 候选通过：同一事务内声明唯一资格 + 写审计（P1-02）
        status = BLOCKED
        if persist_audit:
            try:
                res = ps.claim_and_audit_forward_oos(prediction_event_id, label_id,
                                                     verdict_json={"checks": checks}, checks=checks)
                if res.get("claimed"):
                    status = FORWARD_OOS_ELIGIBLE
                    checks["F14_no_duplicate"] = {"ok": True, "detail": "claimed"}
                else:
                    status = BLOCKED
                    reasons.extend(res.get("reasons") or [{"code": "DUPLICATE_SAMPLE"}])
                    checks["F14_no_duplicate"] = {"ok": False, "detail": "duplicate"}
            except Exception as e:  # 事务已回滚：无有效资格；DB 异常不得伪装为 DUPLICATE
                status = BLOCKED
                reasons.append({"code": "ELIGIBILITY_PERSIST_FAILED",
                                "detail": "%s: %s" % (type(e).__name__, str(e)[:160])})
                checks["F14_no_duplicate"] = {"ok": False, "detail": "persist_failed_rollback"}
        else:
            try:
                if ps.claim_forward_oos_eligible(prediction_event_id, label_id):
                    status = FORWARD_OOS_ELIGIBLE
                else:
                    status = BLOCKED
                    reasons.append({"code": "DUPLICATE_SAMPLE"})
            except Exception as e:  # noqa
                status = BLOCKED
                reasons.append({"code": "ELIGIBILITY_PERSIST_FAILED", "detail": type(e).__name__})

    return {
        "status": status, "reasons": reasons, "checks": checks,
        "evidence_mode": EVIDENCE_FORWARD, "oos_track": OOS_TRACK,
        "prediction_event_id": prediction_event_id, "label_id": label_id,
        "symbol": (event or {}).get("symbol"), "horizon": (event or {}).get("horizon"),
    }


def _safe_audit(prediction_event_id, label_id, status, reasons, checks):
    try:
        ps.save_forward_oos_audit({"prediction_event_id": prediction_event_id, "label_id": label_id,
                                   "status": status, "reasons": reasons, "checks": checks,
                                   "evidence_mode": EVIDENCE_FORWARD})
    except Exception:
        pass


def forward_oos_overview() -> dict:
    try:
        claimed = ps.get_forward_oos_eligible()
    except Exception:
        claimed = []
    elig_pairs = {(c.get("prediction_event_id"), c.get("label_id")) for c in claimed}
    try:
        rows = ps.list_forward_oos_audit(limit=100000)
    except Exception:
        rows = []
    latest = {}
    for r in rows:
        k = (r.get("prediction_event_id"), r.get("label_id"))
        latest.setdefault(k, r)
    blocked = rejected = 0
    for k, r in latest.items():
        if k in elig_pairs:
            continue
        if str(r.get("status")) == BLOCKED:
            blocked += 1
        elif str(r.get("status")) == REJECTED:
            rejected += 1
    return {
        "oos_track": OOS_TRACK, "evidence_mode": EVIDENCE_FORWARD,
        "FORWARD_OOS_ELIGIBLE": len(elig_pairs), "BLOCKED": blocked, "REJECTED": rejected,
        "total_audited": len(latest),
        "note": "FORWARD 独立轨道：绝不计入 STRICT_PRODUCTION / 正式 OOS / 生产决策。真实样本需采集器启动后真实累积。",
    }
