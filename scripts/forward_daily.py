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


def _mature_pending(code, qfq, end, today):
    """P0-02：对历史 pending 标签，若目标交易日已到达(<=end)且当前真实行情覆盖目标日，
    用【原始预测事件绑定的快照/证据】+ 已实现目标日行情 重算标签→幂等保存→回查→Forward Validator。
    绝不修改历史预测输入、绝不伪造采集时间、绝不把当前快照冒充历史快照。"""
    out = []
    try:
        pend = ps.list_multitarget_labels(symbol=code, status="pending", limit=1000)
    except Exception as e:
        return {"error": "list_labels:%s" % type(e).__name__, "attempts": []}
    qfq_dates = set(str(pd.Timestamp(x).date()) for x in qfq["date"])
    ev_by = {}
    try:
        for ev in pe.list_prediction_events(symbol=code, limit=2000):
            if str(ev.get("prediction_status")) != "produced":
                continue
            ev_by[(str(ev.get("data_as_of")), str(ev.get("horizon")))] = ev
    except Exception:
        pass
    for lb in pend:
        anchor = str(lb.get("anchor_date")); h = str(lb.get("horizon")); tgt = str(lb.get("target_date") or "")
        if not tgt or tgt > str(end):
            continue  # 目标日尚未到达（正常前向等待，不成熟）
        if tgt not in qfq_dates:
            out.append({"anchor": anchor, "horizon": h, "status": "pending_missing_target_bar", "target_date": tgt})
            continue
        ev = ev_by.get((anchor, h))
        if not ev:
            out.append({"anchor": anchor, "horizon": h, "status": "pending_no_bound_event", "target_date": tgt})
            continue
        try:
            labs = LE.compute_multitarget_labels(
                code, qfq, [anchor], horizon_ids=[h], today=str(today),
                snapshot_id=ev.get("input_data_snapshot_id"),
                local_capture_evidence_id=ev.get("source_record_id"))
        except Exception as e:
            out.append({"anchor": anchor, "horizon": h, "status": "compute_error", "error": type(e).__name__})
            continue
        lab = labs[0] if labs else None
        if not lab or str(lab.get("label_status")) != "mature":
            continue  # 仍未成熟
        try:
            ps.save_multitarget_labels([lab])
        except Exception:
            pass
        persisted = ps.get_multitarget_label(lab.get("label_id")) or lab
        try:
            v = fcv.validate_forward_oos(ev.get("prediction_event_id"), persisted.get("label_id"))
            out.append({"anchor": anchor, "horizon": h, "status": "matured",
                        "verify": v.get("status"),
                        "codes": sorted({x.get("code") for x in (v.get("reasons") or [])})})
        except Exception as e:
            out.append({"anchor": anchor, "horizon": h, "status": "matured_verify_error", "error": type(e).__name__})
    return {"attempts": out, "count": len(out)}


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
            labs = LE.compute_multitarget_labels(code, qfq, [data_as_of],
                                                 horizon_ids=["T+1", "T+2", "T+3"], today=timeutil.today_str())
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
            r["matured_pending"] = _mature_pending(code, qfq, end, timeutil.today_str())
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
