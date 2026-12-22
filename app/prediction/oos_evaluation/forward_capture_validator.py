"""Increment 24 — FORWARD_CAPTURE 独立评估通道 validator（与严格 STRICT OOS 完全隔离）。

设计依据：docs/increment23/forward_capture_policy.md。

原则：
- 只读复用现有证据/快照/标签（phase1_store / prediction_events），**绝不**调用 _db_strict_pit、
  绝不产生 STRICT_PIT / EVIDENCE_STRICT；本通道资格 = FORWARD_OOS_ELIGIBLE，独立审计（forward_oos_audit）。
- local_capture_observed 证据永不冒充 vendor_published_at。
- 任一必要条件失败 → REJECTED（明确不合法）或 BLOCKED（无法核验），返回稳定 reason code。
- FIXTURE 一律拒绝（FIXTURE_NOT_ALLOWED）。
"""
from __future__ import annotations

from .. import phase1_store as ps
from .. import prediction_events as pe
from .. import timeutil

FORWARD_OOS_ELIGIBLE = "FORWARD_OOS_ELIGIBLE"
BLOCKED = "BLOCKED"
REJECTED = "REJECTED"
EVIDENCE_FORWARD = "FORWARD_CAPTURE"
OOS_TRACK = "FORWARD"

# reason code -> 归类（REJECTED 明确不合法；其余 BLOCKED 无法核验）
_REJECT_CODES = {
    "FIXTURE_NOT_ALLOWED", "CAPTURE_BEFORE_ACTIVATION", "CAPTURE_AFTER_CUTOFF",
    "FEATURE_AFTER_CUTOFF", "ADJUST_FACTOR_VERSION_MISSING", "LABEL_SOURCE_MISSING",
    "LABEL_NOT_FUTURE", "LABEL_EVENT_BIND_MISMATCH", "SYMBOL_MISMATCH", "HORIZON_MISMATCH",
    "LABEL_SYMBOL_MISMATCH", "LABEL_HORIZON_MISMATCH", "PREDICTION_EVENT_MISSING", "LABEL_MISSING",
}


def _aware(x):
    try:
        return timeutil.to_aware(x)
    except Exception:
        return None


def _day(x):
    a = _aware(x)
    return a.strftime("%Y-%m-%d") if a is not None else None


def _evidence_for(ds, event):
    e = None
    if event.get("source_record_id"):
        e = ps.get_local_capture_evidence(evidence_id=event.get("source_record_id"))
    if e is None and ds:
        e = ps.get_local_capture_evidence(symbol=ds.get("symbol"), data_snapshot_id=ds.get("snapshot_id"))
    return e


def _is_duplicate(prediction_event_id, label_id):
    """已有 ELIGIBLE 审计的同一 (event,label) → 视为重复评估样本。"""
    try:
        rows = ps.list_forward_oos_audit(prediction_event_id=prediction_event_id, label_id=label_id)
    except Exception:
        return False
    return any(str(r.get("status")) == FORWARD_OOS_ELIGIBLE for r in rows)


def _status_of(reasons):
    codes = {r.get("code") for r in reasons}
    if codes & _REJECT_CODES:
        return REJECTED
    if reasons:
        return BLOCKED
    return FORWARD_OOS_ELIGIBLE


def validate_forward_oos(prediction_event_id, label_id, *, expected_symbol=None, expected_horizon=None,
                         model_info=None, raw_verified=None, corp_verified=None, fixture_mode=False,
                         persist_audit=True) -> dict:
    """FORWARD_CAPTURE 资格判定（14 项）。返回 {status, reasons, checks, evidence_mode, oos_track}。"""
    model_info = model_info or {}
    checks = {}
    reasons = []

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
    ev = _evidence_for(ds, event)
    cutoff = _aware(event.get("prediction_cutoff"))

    # ---- 身份匹配（REJECT）----
    if expected_symbol is not None and str(expected_symbol) != sym:
        fail("SYMBOL_MISMATCH")
    if expected_horizon is not None and str(expected_horizon) != hor:
        fail("HORIZON_MISMATCH")
    if str(label.get("symbol") or "") != sym:
        fail("LABEL_SYMBOL_MISMATCH")
    if str(label.get("horizon") or "") != hor:
        fail("LABEL_HORIZON_MISMATCH")

    # F1 非 FIXTURE
    is_fixture = bool(fixture_mode or event.get("is_test_fixture") or model_info.get("is_test_fixture")
                      or label.get("is_test_fixture"))
    chk("F1_not_fixture", not is_fixture)
    if is_fixture:
        fail("FIXTURE_NOT_ALLOWED")

    # F2 Collector 激活 + 非历史回填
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

    # F3 采集时间 <= cutoff
    ok3 = bool(cap_at and cutoff and cap_at <= cutoff)
    chk("F3_capture_le_cutoff", ok3)
    if not ok3:
        fail("CAPTURE_AFTER_CUTOFF")

    # F4 feature 计算 <= cutoff
    feat_at = _aware((fs or {}).get("computed_at")) or _aware((fs or {}).get("available_at"))
    ok4 = bool(feat_at and cutoff and feat_at <= cutoff)
    chk("F4_feature_le_cutoff", ok4)
    if not ok4:
        fail("FEATURE_AFTER_CUTOFF")

    # F5 快照存在且绑定
    ok5 = bool(ds and fs and str((fs or {}).get("source_data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
               and str((ds or {}).get("symbol")) == sym)
    chk("F5_snapshot_bound", ok5)
    if not ok5:
        fail("SNAPSHOT_MISSING" if not (ds and fs) else "SNAPSHOT_BIND_MISMATCH")

    # F6 采集证据存在
    ok6 = bool(ev)
    chk("F6_capture_evidence_present", ok6)
    if not ok6:
        fail("CAPTURE_EVIDENCE_MISSING")

    # F7 内容哈希复核
    ok7 = False
    if ev and ev.get("evidence_id"):
        vr = ps.verify_local_capture_evidence(ev["evidence_id"])
        ok7 = bool(vr.get("ok"))
        chk("F7_content_hash_verified", ok7, vr.get("reasons"))
        if not ok7:
            rs = [str(x) for x in (vr.get("reasons") or [])]
            if any("adjust_factor_version" in x for x in rs):
                fail("ADJUST_FACTOR_VERSION_MISSING", rs)
            elif any("hash" in x for x in rs):
                fail("CONTENT_HASH_MISMATCH", rs)
            else:
                fail("CAPTURE_EVIDENCE_MISSING", rs)
    else:
        chk("F7_content_hash_verified", False, "no_evidence")

    # F8 数据真实性 + 公司行为门禁（由采集侧附带的核验结论；None=未通过）
    ok8 = bool(raw_verified) and bool(corp_verified)
    chk("F8_raw_corp_verified", ok8, {"raw_verified": raw_verified, "corp_verified": corp_verified})
    if not ok8:
        fail("RAW_NOT_VERIFIED" if not raw_verified else "CORP_NOT_VERIFIED")

    # F9 标签来自预测之后（target_date > cutoff 日）
    tgt = label.get("target_date")
    ok9 = bool(tgt and cutoff and _day(tgt) and _day(tgt) > cutoff.strftime("%Y-%m-%d"))
    chk("F9_label_future", ok9)
    if not ok9:
        fail("LABEL_NOT_FUTURE")

    # F10 标签已实采：label_availability_source + label_matured_at + capture evidence id
    src = label.get("label_availability_source")
    matured = label.get("label_matured_at")
    lcap = label.get("local_capture_evidence_id")
    ok10 = bool(src == "local_capture_observed" and matured and lcap)
    chk("F10_label_captured", ok10)
    if not ok10:
        if src != "local_capture_observed":
            fail("LABEL_SOURCE_MISSING")
        else:
            fail("LABEL_NOT_CAPTURED")

    # F10b 标签成熟（mature + 目标价实采）
    ok_mature = str(label.get("label_status")) == "mature" and label.get("target_close") is not None
    chk("F10b_label_mature", ok_mature)
    if not ok_mature:
        fail("LABEL_NOT_MATURED")

    # F11 标签↔事件绑定
    pev = label.get("prediction_event_id")
    ok11 = (pev is None or str(pev) == str(prediction_event_id)) and str(label.get("symbol")) == sym and str(label.get("horizon")) == hor
    chk("F11_label_event_bound", ok11)
    if not ok11:
        fail("LABEL_EVENT_BIND_MISMATCH")

    # F12 模型/算法/特征版本
    mv = event.get("model_version")
    fv = event.get("feature_version")
    algo = (model_info.get("algorithm_version") or (pe.get_event_algo_meta(event) or {}).get("algorithm_version")
            or event.get("model_version"))
    ok12 = bool(mv and fv and algo)
    chk("F12_versions_complete", ok12, {"model_version": mv, "feature_version": fv, "algorithm_version": algo})
    if not ok12:
        fail("MODEL_VERSION_MISSING" if not (mv and fv) else "ALGO_VERSION_MISSING")

    # F13 无未来泄漏
    fa = _aware(event.get("feature_available_at"))
    pred_created = _aware(event.get("prediction_completed_at")) or _aware(event.get("created_at"))
    lab_avail = _aware(label.get("label_available_at")) or _aware(matured)
    ok13 = bool((fa is None or cutoff is None or fa <= cutoff)
                and (pred_created is None or lab_avail is None or lab_avail >= pred_created))
    chk("F13_no_future_leak", ok13)
    if not ok13:
        fail("FUTURE_LEAK")

    # F14 无重复评估样本
    dup = _is_duplicate(prediction_event_id, label_id)
    chk("F14_no_duplicate", not dup)
    if dup:
        fail("DUPLICATE_SAMPLE")

    return _finish(prediction_event_id, label_id, checks, reasons, event, label, persist_audit)


def _finish(prediction_event_id, label_id, checks, reasons, event, label, persist_audit):
    status = _status_of(reasons)
    verdict = {
        "status": status,
        "reasons": reasons,
        "checks": checks,
        "evidence_mode": EVIDENCE_FORWARD,
        "oos_track": OOS_TRACK,
        "prediction_event_id": prediction_event_id,
        "label_id": label_id,
        "symbol": (event or {}).get("symbol"),
        "horizon": (event or {}).get("horizon"),
    }
    if persist_audit:
        try:
            ps.save_forward_oos_audit({
                "prediction_event_id": prediction_event_id, "label_id": label_id,
                "status": status, "reasons": reasons, "checks": checks, "evidence_mode": EVIDENCE_FORWARD})
        except Exception:
            pass
    return verdict


def forward_oos_overview() -> dict:
    """FORWARD 轨道审计概览（只读，诚实计数）。"""
    rows = []
    try:
        rows = ps.list_forward_oos_audit(limit=100000)
    except Exception:
        rows = []
    latest = {}
    for r in rows:  # rows desc by created; keep latest per (event,label)
        k = (r.get("prediction_event_id"), r.get("label_id"))
        if k not in latest:
            latest[k] = r
    counts = {FORWARD_OOS_ELIGIBLE: 0, BLOCKED: 0, REJECTED: 0}
    for r in latest.values():
        counts[str(r.get("status"))] = counts.get(str(r.get("status")), 0) + 1
    return {
        "oos_track": OOS_TRACK,
        "evidence_mode": EVIDENCE_FORWARD,
        "FORWARD_OOS_ELIGIBLE": counts.get(FORWARD_OOS_ELIGIBLE, 0),
        "BLOCKED": counts.get(BLOCKED, 0),
        "REJECTED": counts.get(REJECTED, 0),
        "total_audited": len(latest),
        "note": "FORWARD 独立轨道：绝不计入 STRICT_PRODUCTION / 正式 OOS / 生产决策。真实样本需采集器启动后真实累积。",
    }
