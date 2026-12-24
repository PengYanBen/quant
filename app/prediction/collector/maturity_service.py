"""增量12 Task B：标签成熟管理（逐周期 + 持久化一致性校验；成熟 ≠ PIT 合格）。

P1-01：检查 save counts（rejected_count>0 / 回查不到 → 记 error，绝不标记成熟）。
P1-02：按 symbol+anchor_date+horizon 分别记录成熟状态，互不覆盖。
"""
from __future__ import annotations

import datetime as _dt

from . import collection_repository as crepo
from .. import phase1_store
from .. import label_engine
from .. import timeutil


def _now_iso():
    return timeutil.now_iso()


def process_maturity(symbols=None, today=None, horizon_ids=None):
    today = str(today or timeutil.today_str())
    horizon_ids = horizon_ids or ["T+1", "T+3", "T+5"]
    states = crepo.list_states(status="complete")
    if symbols is not None:
        sy = {str(s) for s in symbols}
        states = [s for s in states if s["symbol"] in sy]
    matured = pending = failed = 0
    results = []
    for st in states:
        sym = st["symbol"]; anchor = st["trade_date"]; dsid = st.get("data_snapshot_id")
        if not dsid:
            failed += 1
            results.append({"symbol": sym, "anchor_date": anchor, "status": "no_data_snapshot"})
            continue
        try:
            df = phase1_store.reconstruct_snapshot_df(dsid)
            if df is None or len(df) == 0:
                for h in horizon_ids:
                    crepo.upsert_label_maturity(sym, anchor, h, "unavailable", "data_snapshot_unreconstructable")
                failed += 1
                results.append({"symbol": sym, "anchor_date": anchor, "status": "no_snapshot"})
                continue
            attrs = dict(getattr(df, "attrs", {}) or {})
            # 增量12.2 P0-02/P0-03：取该 Data Snapshot 的本地采集证据，绑定到标签
            _lce = phase1_store.get_local_capture_evidence(symbol=sym, data_snapshot_id=dsid)
            _lce_id = (_lce or {}).get("evidence_id")
            _dv_id = (_lce or {}).get("data_vintage_id")
            for h in horizon_ids:
                try:
                    labels = label_engine.compute_multitarget_labels(
                        sym, df, [anchor], horizon_ids=[h], today=today,
                        snapshot_id=dsid, provider=attrs.get("source"), dataset="ohlcv",
                        data_vintage_id=_dv_id, local_capture_evidence_id=_lce_id)
                    lab = labels[0] if labels else None
                    if lab is None:
                        crepo.upsert_label_maturity(sym, anchor, h, "error", "no_label")
                        failed += 1
                        continue
                    counts = phase1_store.save_multitarget_labels([lab])
                    rej = int(counts.get("rejected_count", 0) or 0)
                    persisted = phase1_store.get_multitarget_label(lab.get("label_id"))
                    if rej > 0 or persisted is None:
                        crepo.upsert_label_maturity(
                            sym, anchor, h, "error",
                            "save_failed(rejected=%d,persisted=%s)" % (rej, persisted is not None))
                        failed += 1
                        results.append({"symbol": sym, "anchor_date": anchor, "horizon": h,
                                        "status": "error", "counts": counts})
                        continue
                    stt = persisted.get("label_status") or lab.get("label_status")
                    crepo.upsert_label_maturity(sym, anchor, h, stt, lab.get("label_reason"))
                    if stt == "mature":
                        matured += 1
                    elif stt == "pending":
                        pending += 1
                    results.append({"symbol": sym, "anchor_date": anchor, "horizon": h,
                                    "status": stt, "counts": counts})
                except Exception as e:  # noqa  单周期失败不影响其他周期
                    crepo.upsert_label_maturity(sym, anchor, h, "error", "%s: %s" % (type(e).__name__, str(e)[:200]))
                    failed += 1
                    results.append({"symbol": sym, "anchor_date": anchor, "horizon": h,
                                    "status": "error", "reason": "%s: %s" % (type(e).__name__, str(e)[:200])})
        except Exception as e:  # noqa
            failed += 1
            for h in horizon_ids:
                try:
                    crepo.upsert_label_maturity(sym, anchor, h, "error", "%s: %s" % (type(e).__name__, str(e)[:200]))
                except Exception:
                    pass
            results.append({"symbol": sym, "anchor_date": anchor, "status": "error",
                            "reason": "%s: %s" % (type(e).__name__, str(e)[:200])})
    failed_reasons = []
    for r in results:
        if r.get("status") in ("error", "no_snapshot", "no_data_snapshot"):
            tag = "%s%s" % (r.get("symbol", ""),
                            ("/" + str(r.get("horizon"))) if r.get("horizon") else "")
            failed_reasons.append("%s:%s" % (tag, r.get("reason") or r.get("status")))
    return {"matured": matured, "pending": pending, "failed": failed,
            "failed_reasons": failed_reasons[:50],
            "per_horizon": crepo.maturity_by_horizon(), "results": results}
