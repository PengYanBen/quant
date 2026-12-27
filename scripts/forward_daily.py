#!/usr/bin/env python3
"""Increment 25 — 每日真实前向采集 → 可信验证 → 预测事件(T+1/2/3) → 标签 → FORWARD OOS 资格 → 状态报告。

复用现有模块（不重写 Collector/Snapshot/Label）：
- research.baostock_source: 采集 raw/qfq/hfq/adjust_factor/dividend/calendar
- collector.snapshot_service.observe_and_snapshot: 不可变 Data Snapshot + local_capture_evidence + Feature Snapshot
- phase1_store.run_and_record_forward_verification: 真跑 raw/corp/adjust 验证 + content_hash 一致才写 VERIFIED
- prediction_events.create_prediction_event: 生成 T+1/T+2/T+3 预测事件
- label_engine.compute_multitarget_labels + phase1_store: 目标日未到 → pending（不提前成熟）
- oos_evaluation.forward_capture_validator: FORWARD 资格（STRICT 不变，FORWARD 独立）

用法：
  PREDICTION_DB_PATH=data/forward_daily/prediction.db python scripts/forward_daily.py --symbols 600000,600036 [--end YYYY-MM-DD]
退出码 0；不伪造 VERIFIED/成熟标签；真实不可用如实记录 reason。
"""
import os, sys, json, argparse, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from app.prediction import timeutil, phase1_store as ps, prediction_events as pe
from app.prediction import trading_calendar as tcal
from app.prediction.collector import snapshot_service as SS
from app.prediction.research import baostock_source as B
from app.prediction import label_engine as LE
from app.prediction.oos_evaluation import forward_capture_validator as fcv

CLOSE_HOUR = int(os.getenv("FORWARD_DATA_CLOSE_HOUR", "15"))
PUBLISH_BUFFER_MIN = int(os.getenv("FORWARD_DATA_PUBLISH_BUFFER_MIN", "30"))

class _CalendarUnavailable(RuntimeError):
    """交易日历不可用（P0-04：禁止静默回退 weekday）。"""


def _pick_end_trading_day(now, is_trading_day, close_hour=15, publish_buffer_min=30):
    """纯函数：返回 (最新已完成交易日 'YYYY-MM-DD', 选择依据)。
    当日为交易日且已过 收盘+数据发布缓冲 → 今日；否则回退到上一已完成交易日（不做历史回填）。"""
    today = now.strftime("%Y-%m-%d")
    cutoff = now.replace(hour=close_hour, minute=publish_buffer_min, second=0, microsecond=0)
    try:
        td_today = bool(is_trading_day(today))
    except Exception as e:  # P0-04：日历异常禁止静默回退 weekday，fail-closed
        raise _CalendarUnavailable("is_trading_day(%s) failed: %s" % (today, type(e).__name__))
    if td_today and now >= cutoff:
        return today, "today_trading_day_after_close_plus_publish_buffer(%02d:%02d)" % (close_hour, publish_buffer_min)
    d = now
    for _ in range(40):
        d = d - datetime.timedelta(days=1)
        ds = d.strftime("%Y-%m-%d")
        try:
            ok = bool(is_trading_day(ds))
        except Exception as e:  # P0-04：日历异常禁止静默回退 weekday，fail-closed
            raise _CalendarUnavailable("is_trading_day(%s) failed: %s" % (ds, type(e).__name__))
        if ok:
            return ds, "previous_completed_trading_day(before_close_or_non_trading_day)"
    return today, "fallback_today_no_calendar"


def _latest_completed_trading_day(now=None):
    """默认结束日 = 最新已完成交易日（使用项目交易日历 + 时间工具，非 datetime.today() 直接判断）。"""
    if now is None:
        now = timeutil.now()
    return _pick_end_trading_day(now, tcal.is_trading_day, CLOSE_HOUR, PUBLISH_BUFFER_MIN)


def _resolve_end(arg_end):
    """显式 --end 优先；否则用最新已完成交易日（动态推进，非固定日期）。"""
    if arg_end:
        return arg_end, "explicit_arg"
    return _latest_completed_trading_day()


START = "2015-01-01"


def _afv(af):
    return ("af:" + hashlib.sha256(af.to_csv(index=False).encode()).hexdigest()[:16]) if len(af) else "af:empty"


def _validate_dist_targets(tgt):
    """P0-01：校验预测分布——high/low/close 三键各含有限且单调递增的 p10..p90，且 high.p50>=close.p50>=low.p50。无效返回 None。"""
    import math
    if not isinstance(tgt, dict):
        return None
    out = {}
    for k in ("high", "low", "close"):
        q = tgt.get(k)
        if not isinstance(q, dict):
            return None
        vals = [q.get(x) for x in ("p10", "p25", "p50", "p75", "p90")]
        if any(v is None for v in vals):
            return None
        try:
            vals = [float(v) for v in vals]
        except Exception:
            return None
        if any(not math.isfinite(v) for v in vals):
            return None
        if any(vals[i] > vals[i + 1] for i in range(len(vals) - 1)):
            return None
        out[k] = q
    try:
        if not (float(out["high"]["p50"]) >= float(out["close"]["p50"]) >= float(out["low"]["p50"])):
            return None
    except Exception:
        return None
    return out


def _dist(qfq, code):
    try:
        from app.prediction.models.statistical.baseline import predict_statistical
        from app.prediction.models import runner as RUN
        rule, _ = RUN.build_rule(code, float(qfq["close"].iloc[-1]))
        mc = predict_statistical(qfq, code, mc_sims=300, rule=rule)
        # P0-01：真实分布位于 mc["targets"]；旧实现误取 mc["high"/"low"/"close"（不存在）→ 恒返回 {} 空分布。
        return _validate_dist_targets(mc.get("targets") if isinstance(mc, dict) else None)
    except Exception:
        return None


def _warmup_pre_activation(data_as_of, activation):
    """P0-03：判断本次采集数据是否早于系统激活日（激活前历史仅作模型预热，不产生有效前向样本）。"""
    act_day = str((activation or {}).get("activation_at_utc") or "")[:10]
    return bool(act_day) and str(data_as_of) < act_day


def _mature_pending(code, qfq, end, today, label_snapshot_id=None, label_capture_evidence_id=None,
                    snapshot_id=None, local_capture_evidence_id=None, data_snapshot_id=None):
    """Mature historical pending labels without rewriting the prediction event.

    The label snapshot/evidence must come from the current real capture and must contain
    the target trading day's OHLC.  The original label row and prediction_event_id are kept;
    its original calendar_version_id is mandatory and recoverable.  No in-memory label is
    ever validated as persisted evidence.
    """
    sid = label_snapshot_id or snapshot_id or data_snapshot_id
    eid = label_capture_evidence_id or local_capture_evidence_id
    out = []
    stats = {"matured": 0, "already_eligible": 0, "failed": 0,
             "eligible": 0, "BLOCKED": 0, "REJECTED": 0}

    def record(lb, status, **extra):
        row = {"anchor": lb.get("anchor_date"), "horizon": lb.get("horizon"),
               "target_date": lb.get("target_date"), "status": status}
        row.update(extra)
        out.append(row)
        return row

    try:
        labels = ps.list_multitarget_labels(symbol=code, limit=1000)
    except Exception as e:
        return {"error": "list_labels:%s" % type(e).__name__, "attempts": [], **stats}

    pending = []
    for lb in labels or []:
        st = str(lb.get("label_status") or "")
        if st == "pending":
            pending.append(lb)
        elif (st == "mature" and
              str(lb.get("label_availability_source") or "") == "forward_daily_target_snapshot_v1"):
            # A previous attempt may have committed maturity but failed verification/readback.
            pending.append(lb)

    try:
        events = pe.list_prediction_events(symbol=code, limit=2000)
    except Exception:
        events = []
    ev_by = {}
    for ev in events or []:
        if str(ev.get("prediction_status")) != "produced":
            continue
        key = (str(ev.get("data_as_of") or "")[:10], str(ev.get("horizon") or ""))
        ev_by.setdefault(key, []).append(ev)

    qfq_dates = set()
    try:
        qfq_dates = {str(pd.Timestamp(x).date()) for x in qfq["date"]}
    except Exception:
        pass
    snap_cache = {}

    for lb in pending:
        lid = lb.get("label_id")
        anchor = str(lb.get("anchor_date") or "")
        h = str(lb.get("horizon") or "")
        tgt = str(lb.get("target_date") or "")
        was_mature = str(lb.get("label_status")) == "mature"
        if not tgt or tgt > str(end):
            continue
        if not sid:
            if tgt not in qfq_dates:
                record(lb, "pending_missing_target_bar")
            else:
                record(lb, "label_snapshot_missing")
            stats["failed"] += 1
            continue

        event_id = str(lb.get("prediction_event_id") or "")
        ev = None
        try:
            if event_id:
                ev = pe.get_prediction_event(event_id)
            else:
                candidates = ev_by.get((anchor, h), [])
                if len(candidates) == 1:
                    ev = candidates[0]
                    event_id = str(ev.get("prediction_event_id") or "")
                elif len(candidates) > 1:
                    record(lb, "pending_event_ambiguous", candidates=len(candidates))
                    stats["failed"] += 1
                    continue
        except Exception as e:
            record(lb, "event_resolve_error", error=type(e).__name__)
            stats["failed"] += 1
            continue
        if not ev or not event_id:
            record(lb, "pending_no_bound_event")
            stats["failed"] += 1
            continue
        if (str(ev.get("symbol") or "") != str(code) or str(ev.get("horizon") or "") != h
                or str(ev.get("data_as_of") or "")[:10] != anchor
                or str(ev.get("prediction_status") or "") != "produced"):
            record(lb, "prediction_event_identity_mismatch", prediction_event_id=event_id)
            stats["failed"] += 1
            continue

        try:
            claimed = ps.get_forward_oos_eligible(prediction_event_id=event_id, label_id=lid)
        except Exception:
            claimed = []
        if claimed:
            record(lb, "already_eligible", verify=fcv.FORWARD_OOS_ELIGIBLE,
                   prediction_event_id=event_id, label_id=lid)
            stats["already_eligible"] += 1
            stats["eligible"] += 1
            continue

        cvid = str(lb.get("calendar_version_id") or "")
        if not cvid:
            record(lb, "calendar_version_missing")
            stats["failed"] += 1
            continue
        try:
            days = ps.reconstruct_calendar_days(cvid)
        except Exception:
            days = None
        if not days:
            record(lb, "calendar_version_unrecoverable", calendar_version_id=cvid)
            stats["failed"] += 1
            continue

        if sid not in snap_cache:
            try:
                snap = ps.reconstruct_snapshot_df(sid)
                meta = ps.get_data_snapshot_content(sid) or {}
                if snap is not None and len(snap):
                    snap = snap.copy()
                    attrs = dict(getattr(snap, "attrs", {}) or {})
                    if meta.get("adjust_factor_version"):
                        attrs["adjust_factor_version"] = meta.get("adjust_factor_version")
                    if meta.get("source"):
                        attrs["source"] = meta.get("source")
                    snap.attrs = attrs
                snap_cache[sid] = (snap, meta, None)
            except Exception as e:
                snap_cache[sid] = (None, {}, "%s:%s" % (type(e).__name__, str(e)[:160]))
        snap, meta, snap_error = snap_cache[sid]
        if snap_error:
            record(lb, "label_snapshot_unreconstructable", error=snap_error, snapshot_id=sid)
            stats["failed"] += 1
            continue
        if snap is None or len(snap) == 0 or "date" not in snap.columns:
            record(lb, "label_snapshot_unreconstructable", snapshot_id=sid)
            stats["failed"] += 1
            continue
        try:
            dates = pd.to_datetime(snap["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            rows = snap[dates == tgt]
        except Exception:
            rows = snap.iloc[0:0]
        if len(rows) == 0:
            record(lb, "label_target_not_in_snapshot", snapshot_id=sid, target_date=tgt)
            stats["failed"] += 1
            continue
        target_row = rows.iloc[-1]
        ohlc_ok = True
        for col in ("open", "high", "low", "close"):
            try:
                value = float(target_row[col])
                if pd.isna(value) or value <= 0:
                    ohlc_ok = False
            except Exception:
                ohlc_ok = False
        if not ohlc_ok:
            record(lb, "label_target_ohlc_incomplete", snapshot_id=sid, target_date=tgt)
            stats["failed"] += 1
            continue

        if not eid:
            record(lb, "label_capture_evidence_missing", snapshot_id=sid)
            stats["failed"] += 1
            continue
        try:
            lev = ps.get_local_capture_evidence(evidence_id=eid)
        except Exception:
            lev = None
        if not lev:
            record(lb, "label_capture_evidence_missing", evidence_id=eid)
            stats["failed"] += 1
            continue
        if str(lev.get("data_snapshot_id") or "") != str(sid) or str(lev.get("symbol") or "") != str(code):
            record(lb, "label_capture_evidence_binding_mismatch",
                   evidence_id=eid, snapshot_id=sid)
            stats["failed"] += 1
            continue
        pred_completed = timeutil.to_aware(ev.get("prediction_completed_at"))
        lev_captured = timeutil.to_aware(lev.get("captured_at"))
        if pred_completed is None or lev_captured is None:
            record(lb, "label_capture_or_prediction_time_missing", evidence_id=eid)
            stats["failed"] += 1
            continue
        if lev_captured < pred_completed:
            record(lb, "label_captured_before_prediction", evidence_id=eid,
                   prediction_event_id=event_id)
            stats["failed"] += 1
            continue

        try:
            labs = LE.compute_multitarget_labels(
                code, snap, [anchor], horizon_ids=[h], today=str(today),
                snapshot_id=sid, calendar_version=cvid,
                provider=str(meta.get("source") or lev.get("provider") or "baostock"),
                dataset="ohlcv", data_vintage_id=lev.get("data_vintage_id"),
                local_capture_evidence_id=eid)
        except Exception as e:
            record(lb, "compute_error", error="%s:%s" % (type(e).__name__, str(e)[:160]),
                   calendar_version_id=cvid)
            stats["failed"] += 1
            continue
        lab = labs[0] if labs else None
        if not lab or str(lab.get("label_status")) != "mature":
            record(lb, "compute_not_mature",
                   reason=(lab or {}).get("label_reason") or "no_label")
            stats["failed"] += 1
            continue
        if str(lab.get("target_date") or "") != tgt:
            record(lb, "computed_target_mismatch", computed_target=lab.get("target_date"),
                   expected_target=tgt)
            stats["failed"] += 1
            continue
        if str(lab.get("calendar_version_id") or "") != cvid:
            record(lb, "computed_calendar_mismatch", calendar_version_id=cvid)
            stats["failed"] += 1
            continue

        # Keep the original pending-label identity, not a newly generated content-addressed row.
        lab["label_id"] = lid
        lab["prediction_event_id"] = event_id
        lab["snapshot_id"] = sid
        lab["local_capture_evidence_id"] = eid
        try:
            counts = ps.save_multitarget_labels([lab])
            if not isinstance(counts, dict) or int(counts.get("rejected_count") or 0) > 0:
                errors = (counts or {}).get("errors") or []
                detail = errors[0].get("error") if errors else counts
                raise RuntimeError("label_save_rejected:%s" % detail)
        except Exception as e:
            record(lb, "label_save_failed", error="%s:%s" % (type(e).__name__, str(e)[:160]))
            stats["failed"] += 1
            continue

        matured_at = ((lb.get("label_matured_at") if was_mature else None)
                     or timeutil.now_iso())
        try:
            evidence_updated = ps.set_label_forward_evidence(
                lid,
                label_availability_source="forward_daily_target_snapshot_v1",
                label_matured_at=matured_at,
                local_capture_evidence_id=eid,
                prediction_event_id=event_id,
                snapshot_id=sid)
        except Exception as e:
            record(lb, "label_evidence_bind_failed",
                   error="%s:%s" % (type(e).__name__, str(e)[:160]))
            stats["failed"] += 1
            continue
        if evidence_updated is not True:
            record(lb, "label_evidence_bind_failed", reason="set_label_forward_evidence_false")
            stats["failed"] += 1
            continue

        try:
            persisted = ps.get_multitarget_label(lid)
        except Exception as e:
            record(lb, "persisted_label_readback_failed",
                   error="%s:%s" % (type(e).__name__, str(e)[:160]), label_id=lid)
            stats["failed"] += 1
            continue
        if not persisted:
            record(lb, "persisted_label_missing", label_id=lid)
            stats["failed"] += 1
            continue
        binding_ok = (
            str(persisted.get("label_id") or "") == str(lid)
            and str(persisted.get("label_status") or "") == "mature"
            and persisted.get("target_close") is not None
            and str(persisted.get("snapshot_id") or "") == str(sid)
            and str(persisted.get("local_capture_evidence_id") or "") == str(eid)
            and str(persisted.get("prediction_event_id") or "") == str(event_id)
            and str(persisted.get("calendar_version_id") or "") == str(cvid)
            and timeutil.to_aware(persisted.get("label_matured_at")) is not None
        )
        if not binding_ok:
            record(lb, "persisted_label_binding_mismatch", label_id=lid,
                    prediction_event_id=event_id, snapshot_id=sid,
                    capture_evidence_id=eid, calendar_version_id=cvid)
            stats["failed"] += 1
            continue

        try:
            v = fcv.validate_forward_oos(event_id, lid)
        except Exception as e:
            record(lb, "matured_verify_error", label_id=lid,
                   prediction_event_id=event_id, error=type(e).__name__)
            stats["failed"] += 1
            continue
        vstatus = str(v.get("status") or "")
        if vstatus == fcv.FORWARD_OOS_ELIGIBLE:
            stats["eligible"] += 1
        elif vstatus == fcv.REJECTED:
            stats["REJECTED"] += 1
        else:
            stats["BLOCKED"] += 1
        if not was_mature:
            stats["matured"] += 1
        record(lb, "matured" if not was_mature else "retry_validated",
               verify=vstatus, label_id=lid, prediction_event_id=event_id,
               snapshot_id=sid, capture_evidence_id=eid, calendar_version_id=cvid,
               codes=sorted({x.get("code") for x in (v.get("reasons") or []) if x.get("code")}))

    return {"attempts": out, "count": stats["matured"], "attempt_count": len(out), **stats}


def run_symbol(code, end):
    r = {"code": code}
    try:
        with B.BaostockSession(timeout=25.0) as sess:
            raw = B.fetch_kline(code, START, end, "raw", session=sess)
            qfq = B.fetch_kline(code, START, end, "qfq", session=sess)
            hfq = B.fetch_kline(code, START, end, "hfq", session=sess)
            af = B.fetch_adjust_factor(code, "2000-01-01", end, session=sess)
            div = B.fetch_dividends_range(code, int(START[:4]) - 1, int(end[:4]), session=sess)
            cal = B.fetch_trade_dates(START, end, session=sess)
        afv = _afv(af)
        qfq = qfq.copy(); qfq.attrs = dict(qfq.attrs or {}); qfq.attrs["adjust_factor_version"] = afv
        data_as_of = str(pd.Timestamp(qfq["date"].iloc[-1]).date())
        r["data_as_of"] = data_as_of
        obs = SS.observe_and_snapshot(code, qfq, data_as_of, first_observed_at=timeutil.now_iso())
        d = obs["data"]; f = obs["feature"]
        r["data_snapshot_id"] = d.get("data_snapshot_id"); r["content_hash"] = (d.get("content_hash") or "")[:16]
        r["pit_class"] = obs.get("pit_class"); r["evidence_verified"] = obs.get("evidence_verified")
        if not (d.get("ok") and f.get("ok")):
            r["error"] = "snapshot_failed"; return r
        vres = ps.run_and_record_forward_verification(code, d["data_snapshot_id"], raw_df=raw, qfq_df=qfq,
                                                      hfq_df=hfq, af_df=af, div_df=div, cal_df=cal,
                                                      start=START, end=end)
        r["verify_status"] = vres.get("verify_status")
        # P0-03：冷启动区分——激活前历史仅作模型预热，不产生有效前向预测事件
        if _warmup_pre_activation(data_as_of, ps.get_collector_activation()):
            r["predict_status"] = "WARMUP_PRE_ACTIVATION"
            r["predict_reason"] = "data_as_of(%s) < 激活日：激活前历史仅作模型预热，不产生有效前向样本" % data_as_of
            r["events"] = []
            return r
        dist = _dist(qfq, code)
        if not dist:
            # P0-01：预测分布无效 → NO_PREDICTION，绝不创建空分布的正常事件
            r["predict_status"] = "NO_PREDICTION"
            r["predict_reason"] = "distribution_invalid(missing/non-finite/non-monotonic/ill-ordered)"
            r["events"] = []
            return r
        events = []
        for hid in ("T+1", "T+2", "T+3"):
            try:
                ev = pe.create_prediction_event(
                    symbol=code, horizon=hid, prediction_started_at=f.get("feature_computed_at"),
                    prediction_completed_at=timeutil.now_iso(), feature_available_at=f.get("feature_computed_at"),
                    input_data_snapshot_id=d["data_snapshot_id"], feature_snapshot_id=f["feature_snapshot_id"],
                    model_name="statistical_mc", model_version="v1", feature_version="v2",
                    prediction_cutoff=timeutil.now_iso(), prediction_status="produced",
                    data_fetched_at=d.get("fetched_at"), first_observed_at=d.get("first_observed_at"),
                    data_as_of=data_as_of, vendor_published_at=None,
                    source_record_id=obs.get("local_capture_evidence_id"),
                    local_hash_verified=bool(obs.get("evidence_verified")), pred_distribution=dist or {},
                    algo_metadata={"algorithm_version": "mc_v1"})
                events.append((hid, ev["prediction_event_id"]))
            except Exception as e:
                events.append((hid, {"error": "%s:%s" % (type(e).__name__, str(e)[:120])}))
        r["events"] = events
        # 标签（T+1/2/3 目标日未到 → pending；复用 Label Engine）
        try:
            cal_info = tcal.calendar_info()
            cvid = ps.save_calendar_version(cal_info)
            labs = LE.compute_multitarget_labels(code, qfq, [data_as_of],
                                                 horizon_ids=["T+1", "T+2", "T+3"], today=timeutil.today_str(),
                                                 calendar_version=cvid)
            event_by_horizon = {hid: eid for hid, eid in events if isinstance(eid, str)}
            for lab in labs:
                # Bind the exact event produced in this run from the outset. Historical
                # unbound pending rows still use the unique-match fallback in _mature_pending.
                lab["prediction_event_id"] = event_by_horizon.get(lab.get("horizon"))
            ps.save_multitarget_labels(labs)
            r["labels"] = [{"horizon": l["horizon"], "target_date": l.get("target_date"),
                            "label_status": l["label_status"]} for l in labs]
        except Exception as e:
            r["labels_error"] = "%s:%s" % (type(e).__name__, str(e)[:140])
        # FORWARD OOS 资格判定（每个真实事件 vs 对应标签）
        verdicts = []
        try:
            ls = ps.list_multitarget_labels(symbol=code, limit=50)
            lab_by_h = {}
            for lb in ls:
                if str(lb.get("anchor_date")) == data_as_of:
                    lab_by_h[lb["horizon"]] = lb["label_id"]
            for hid, ev_id in events:
                if not isinstance(ev_id, str):
                    continue
                lid = lab_by_h.get(hid)
                if not lid:
                    verdicts.append({"horizon": hid, "status": "NO_LABEL"}); continue
                v = fcv.validate_forward_oos(ev_id, lid)
                verdicts.append({"horizon": hid, "status": v["status"],
                                 "codes": sorted({x.get("code") for x in (v.get("reasons") or [])})})
        except Exception as e:
            verdicts.append({"error": "%s:%s" % (type(e).__name__, str(e)[:140])})
        r["verdicts"] = verdicts
        # P0-02：持续成熟——回填此前 pending 且目标日已到达的历史标签
        try:
            r["matured_pending"] = _mature_pending(code, qfq, end, timeutil.today_str(),
                                             label_snapshot_id=d.get("data_snapshot_id"),
                                             label_capture_evidence_id=obs.get("local_capture_evidence_id"))
        except Exception as e:
            r["matured_pending"] = {"error": "%s:%s" % (type(e).__name__, str(e)[:140])}
    except Exception as e:
        r["error"] = "%s:%s" % (type(e).__name__, str(e)[:220])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="600000,600036")
    ap.add_argument("--end", default=None,
                    help="结束交易日 YYYY-MM-DD；缺省=最新已完成交易日（当日需过收盘+数据发布缓冲，否则取上一交易日）")
    a = ap.parse_args()
    try:
        end, end_basis = _resolve_end(a.end)
    except _CalendarUnavailable as e:  # P0-04：日历不可用 → BLOCKED，不静默回退、不创建事件
        print(json.dumps({"status": "CALENDAR_UNAVAILABLE", "reason": str(e)}, ensure_ascii=False))
        sys.exit(2)
    ps.init_phase1_tables(); pe.init_prediction_event_tables()
    act = ps.record_collector_activation(host="forward_daily")
    symbols = [x.strip() for x in a.symbols.split(",") if x.strip()]
    results = [run_symbol(s, end) for s in symbols]
    print(json.dumps({"activation_at": act.get("activation_at_utc"), "today": timeutil.today_str(),
                      "end": end, "end_selection": end_basis, "results": results,
                      "forward_oos_overview": fcv.forward_oos_overview()},
                     ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
