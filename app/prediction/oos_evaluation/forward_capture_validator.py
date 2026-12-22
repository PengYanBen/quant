"""Increment 24.1 — FORWARD_CAPTURE 资格真实性加固版 validator（与严格 STRICT OOS 完全隔离）。

基于 3319e5c 的缺口修复（不做无关重构）：
- P0-01：**不再信任客户端 raw_verified / corp_verified**；F8 只读取持久化不可变
          `forward_verification_evidence`（绑定 symbol/data_snapshot_id/content_hash/data_version/rule_version）。
          缺失→BLOCKED；绑定不一致→REJECTED。
- P0-02：F10 对标签采集证据做**实际核验**（存在→verify_local_capture_evidence→snapshot/symbol/provider/dataset
          一致→目标价来自该快照→目标为预测之后采集）。缺证据→BLOCKED；身份不符→REJECTED。
- P0-03：F13 必须用 `label_matured_at`（不得用派生的 label_available_at），且 >= prediction_completed_at。
- P1-01：event/feature/input-evidence/label/label-evidence 三方绑定一致性。
- P1-02：用 `forward_oos_eligible` 主键唯一约束原子声明唯一有效资格（append-only 审计保留）。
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
RULE_VERSION = "forward_capture_verify_v1"

# REJECTED：明确不合法/身份不符；其余为 BLOCKED（无法核验）
_REJECT_CODES = {
    "FIXTURE_NOT_ALLOWED", "CAPTURE_BEFORE_ACTIVATION", "CAPTURE_AFTER_CUTOFF",
    "FEATURE_AFTER_CUTOFF", "ADJUST_FACTOR_VERSION_MISSING", "LABEL_SOURCE_MISSING",
    "LABEL_NOT_FUTURE", "LABEL_EVENT_BIND_MISMATCH", "SYMBOL_MISMATCH", "HORIZON_MISMATCH",
    "LABEL_SYMBOL_MISMATCH", "LABEL_HORIZON_MISMATCH", "PREDICTION_EVENT_MISSING", "LABEL_MISSING",
    # 24.1 新增
    "VERIFICATION_BINDING_MISMATCH", "LABEL_EVIDENCE_SYMBOL_MISMATCH",
    "LABEL_EVIDENCE_SNAPSHOT_MISMATCH", "LABEL_TARGET_NOT_FROM_SNAPSHOT",
    "LABEL_MATURED_BEFORE_PREDICTION", "BINDING_MISMATCH", "LABEL_EVIDENCE_DATASET_INVALID",
    "LABEL_TARGET_NOT_AFTER_PREDICTION",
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
    """核验标签目标价来自其引用快照（label.snapshot_id 在 target_date 的 close）。
    返回 (ok, code, detail)。"""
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
        return False, "LABEL_SNAPSHOT_UNRECONSTRUCTABLE", "%s" % type(e).__name__
    if len(row) == 0:
        return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "target %s not in snapshot %s" % (tgt, snap_id)
    if tclose is None:
        return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "label.target_close is None"
    try:
        snap_close = float(row["close"].iloc[-1])
        if abs(snap_close - float(tclose)) > 1e-6 * max(1.0, abs(snap_close)):
            return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "close %s != target_close %s" % (snap_close, tclose)
    except Exception:
        return False, "LABEL_TARGET_NOT_FROM_SNAPSHOT", "compare failed"
    return True, None, {"snapshot_close": snap_close, "target_close": tclose}


def validate_forward_oos(prediction_event_id, label_id, *, expected_symbol=None, expected_horizon=None,
                         model_info=None, fixture_mode=False, persist_audit=True) -> dict:
    """FORWARD_CAPTURE 资格判定。返回 {status, reasons, checks, evidence_mode, oos_track}。
    注意：不接受 raw_verified / corp_verified 等客户端真实性声明（P0-01）。"""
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

    # 身份匹配（REJECT）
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

    # F5 快照存在且 event↔feature↔data 绑定
    ok5 = bool(ds and fs and str((fs or {}).get("source_data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
               and str((ds or {}).get("symbol")) == sym)
    chk("F5_snapshot_bound", ok5)
    if not ok5:
        fail("SNAPSHOT_MISSING" if not (ds and fs) else "SNAPSHOT_BIND_MISMATCH")

    # F6 输入采集证据存在
    ok6 = bool(ev)
    chk("F6_capture_evidence_present", ok6)
    if not ok6:
        fail("CAPTURE_EVIDENCE_MISSING")

    # F7 输入证据内容哈希复核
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

    # P1-01 输入链三方绑定：event.input == feature.source == input_evidence.data_snapshot == ds.snapshot
    bind_ok = bool(
        ds and fs and ev
        and str(event.get("input_data_snapshot_id")) == str(ds.get("snapshot_id"))
        and str((fs or {}).get("source_data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
        and str((ev or {}).get("data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
        and str((ev or {}).get("symbol")) == sym
    )
    chk("P1_input_binding", bind_ok)
    if not bind_ok:
        fail("BINDING_MISMATCH")

    # F8 数据真实性+公司行为：只读取持久化可信验证证据（P0-01），不信任任何请求参数
    ds_hash = (ds or {}).get("content_hash")
    vf = ps.get_forward_verification_evidence(data_snapshot_id=event.get("input_data_snapshot_id"), content_hash=ds_hash)
    chk("F8_verification_record", bool(vf))
    if not vf:
        fail("VERIFICATION_EVIDENCE_MISSING")
    else:
        vbind_ok = (str(vf.get("symbol")) == sym
                    and str(vf.get("data_snapshot_id")) == str(event.get("input_data_snapshot_id"))
                    and str(vf.get("content_hash")) == str(ds_hash))
        chk("F8_verification_binding", vbind_ok)
        if not vbind_ok:
            fail("VERIFICATION_BINDING_MISMATCH")
        elif not (vf.get("raw_verified") and vf.get("corp_verified")):
            fail("RAW_NOT_VERIFIED" if not vf.get("raw_verified") else "CORP_NOT_VERIFIED")

    # F9 标签来自预测之后（target_date > cutoff 日）
    tgt = label.get("target_date")
    ok9 = bool(tgt and cutoff and _day(tgt) and _day(tgt) > cutoff.strftime("%Y-%m-%d"))
    chk("F9_label_future", ok9)
    if not ok9:
        fail("LABEL_NOT_FUTURE")

    # F10 标签采集证据**实际核验**（P0-02）
    lcap = label.get("local_capture_evidence_id")
    lev = ps.get_local_capture_evidence(evidence_id=lcap) if lcap else None
    if not lcap:
        chk("F10_label_evidence", False, "no local_capture_evidence_id")
        fail("LABEL_NOT_CAPTURED")
    elif not lev:
        chk("F10_label_evidence", False, "evidence_id not found: %s" % lcap)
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
        # 目标行情必须来自预测之后的真实采集
        lev_cap = _aware(lev.get("captured_at"))
        if pred_completed is not None and lev_cap is not None and lev_cap < pred_completed:
            f10_ok = False; fail("LABEL_TARGET_NOT_AFTER_PREDICTION",
                                 {"captured_at": lev.get("captured_at"), "prediction_completed_at": event.get("prediction_completed_at")})
        chk("F10_label_evidence", f10_ok)

    # F10b 标签成熟标记 + 目标价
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
    mv = event.get("model_version"); fv = event.get("feature_version")
    algo = (model_info.get("algorithm_version") or (pe.get_event_algo_meta(event) or {}).get("algorithm_version")
            or event.get("model_version"))
    ok12 = bool(mv and fv and algo)
    chk("F12_versions_complete", ok12, {"model_version": mv, "feature_version": fv, "algorithm_version": algo})
    if not ok12:
        fail("MODEL_VERSION_MISSING" if not (mv and fv) else "ALGO_VERSION_MISSING")

    # F13 真实标签成熟时间（P0-03）：必须用 label_matured_at，且 >= prediction_completed_at
    matured = _aware(label.get("label_matured_at"))
    if not matured:
        chk("F13_matured_at", False, "label_matured_at missing（不得用 label_available_at 代替）")
        fail("LABEL_MATURED_AT_MISSING")
    elif pred_completed is not None and matured < pred_completed:
        chk("F13_matured_at", False, {"matured": label.get("label_matured_at"), "pred_completed": event.get("prediction_completed_at")})
        fail("LABEL_MATURED_BEFORE_PREDICTION")
    else:
        chk("F13_matured_at", True)
    # 附带：无未来泄漏（feature_available_at <= cutoff）
    fa = _aware(event.get("feature_available_at"))
    if cutoff is not None and fa is not None and fa > cutoff:
        fail("FUTURE_LEAK")

    return _finish(prediction_event_id, label_id, checks, reasons, event, label, persist_audit)


def _finish(prediction_event_id, label_id, checks, reasons, event, label, persist_audit):
    codes = {r.get("code") for r in reasons}
    if codes & _REJECT_CODES:
        status = REJECTED
    elif reasons:
        status = BLOCKED
    else:
        # 无失败 → 原子声明唯一有效资格（P1-02）；冲突=重复
        claimed = False
        try:
            claimed = ps.claim_forward_oos_eligible(prediction_event_id, label_id)
        except Exception:
            claimed = False
        if claimed:
            status = FORWARD_OOS_ELIGIBLE
            checks["F14_no_duplicate"] = {"ok": True, "detail": "claimed"}
        else:
            status = BLOCKED
            checks["F14_no_duplicate"] = {"ok": False, "detail": "already_claimed(duplicate)"}
            reasons.append({"code": "DUPLICATE_SAMPLE", "detail": "another valid eligibility already claimed"})

    verdict = {
        "status": status, "reasons": reasons, "checks": checks,
        "evidence_mode": EVIDENCE_FORWARD, "oos_track": OOS_TRACK,
        "prediction_event_id": prediction_event_id, "label_id": label_id,
        "symbol": (event or {}).get("symbol"), "horizon": (event or {}).get("horizon"),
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
    """FORWARD 轨道审计概览（只读，诚实计数；ELIGIBLE 以唯一声明表为准）。"""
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
    for r in rows:  # desc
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
