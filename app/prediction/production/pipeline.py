"""Increment 14 · 标签成熟 + OOS 自动评价（P0/P1）。

复用既有真实链路：
- 标签：label_engine.compute_multitarget_labels（交易日历 T+N + 多目标 OHLC + 持有期路径）。
- OOS：oos_evaluation.pipeline.run_oos_evaluation（逐事件、逐模型独立评价，validator fail-closed）。
- 校准：oos_evaluation.pipeline.build_calibration（时间隔离 split-conformal）。

标签成熟关键语义：
- anchor（预测基准日）取自真实 prediction_event 的 data_as_of；
- 计算标签需要「当前真实行情」覆盖到目标交易日，因此用**当前最新历史**（非预测当日快照）计算目标日 OHLC；
- 目标日尚未到达 → pending（不造假）；行情缺失 → unavailable（不生成成熟标签）；
- 标签幂等（label_id 由 symbol/anchor/horizon/price_data_version/calc_version 决定），不覆盖历史。
"""
from __future__ import annotations

from ..oos_evaluation import pipeline as _oos_pipeline


def _default_load(symbol, days):
    from .producer import _default_data_provider
    return _default_data_provider(symbol, days)


def mature_events(symbols=None, horizon_ids=None, today=None, data_provider=None, days=None) -> dict:
    """为已产生的真实预测事件生成 OOS 标签（行情成熟后）。幂等、不造假。"""
    from .. import prediction_events as pe
    from .. import phase1_store as ps
    from .. import label_engine
    from ..collector import collection_repository as crepo

    data_provider = data_provider or (lambda s: _default_load(s, days))
    events = pe.list_prediction_events(limit=200000)
    if symbols:
        sy = {str(s) for s in symbols}
        events = [e for e in events if e.get("symbol") in sy]
    # 按 symbol -> anchor -> [horizons]
    groups = {}
    for e in events:
        sym = e.get("symbol"); anchor = str(e.get("data_as_of") or "")[:10]
        if not sym or not anchor:
            continue
        g = groups.setdefault(sym, {}).setdefault(anchor, {"horizons": set(), "dsid": None, "lce": None})
        g["horizons"].add(str(e.get("horizon")))
        if g["dsid"] is None:
            g["dsid"] = e.get("input_data_snapshot_id")
            g["lce"] = e.get("source_record_id")

    matured = pending = failed = 0
    results = []
    for sym, anchor_map in groups.items():
        try:
            df, meta = data_provider(sym)
        except Exception as e:  # noqa
            df, meta = None, {"ok": False, "reason": "%s: %s" % (type(e).__name__, e)}
        if df is None or not (meta or {}).get("ok"):
            for anchor in anchor_map:
                results.append({"symbol": sym, "anchor_date": anchor, "status": "no_current_data",
                                "reason": (meta or {}).get("reason")})
                failed += 1
            continue
        for anchor, info in anchor_map.items():
            hids = list(horizon_ids) if horizon_ids else sorted(h for h in info["horizons"] if h)
            if not hids:
                continue
            try:
                labels = label_engine.compute_multitarget_labels(
                    sym, df, [anchor], horizon_ids=hids, today=today,
                    snapshot_id=info.get("dsid"), local_capture_evidence_id=info.get("lce"))
            except Exception as e:  # noqa
                for h in hids:
                    try:
                        crepo.upsert_label_maturity(sym, anchor, h, "error", "%s: %s" % (type(e).__name__, e))
                    except Exception:
                        pass
                failed += 1
                results.append({"symbol": sym, "anchor_date": anchor, "status": "error",
                                "reason": "%s: %s" % (type(e).__name__, str(e)[:160])})
                continue
            if labels:
                for lab in labels:
                    _h = lab.get("horizon")
                    try:
                        _counts = ps.save_multitarget_labels([lab]) or {}
                    except Exception as e:  # noqa
                        try:
                            crepo.upsert_label_maturity(sym, anchor, _h, "error", "save_error:%s" % str(e)[:120])
                        except Exception:
                            pass
                        failed += 1
                        results.append({"symbol": sym, "anchor_date": anchor, "horizon": _h,
                                        "status": "error", "reason": "save_error:%s" % str(e)[:140]})
                        continue
                    _rej = int(_counts.get("rejected_count", 0) or 0)
                    # P1-01/§二：数据库回查——被拒绝或回查不到 → 绝不标记 matured（每标签独立判定）
                    try:
                        _persisted = ps.get_multitarget_label(lab.get("label_id"))
                    except Exception:
                        _persisted = None
                    if _rej > 0 or _persisted is None:
                        try:
                            crepo.upsert_label_maturity(sym, anchor, _h, "error",
                                "save_failed(rejected=%d,persisted=%s)" % (_rej, _persisted is not None))
                        except Exception:
                            pass
                        failed += 1
                        results.append({"symbol": sym, "anchor_date": anchor, "horizon": _h,
                                        "status": "error",
                                        "reason": "save_failed(rejected=%d,persisted=%s)" % (_rej, _persisted is not None),
                                        "target_date": lab.get("target_date")})
                        continue
                    stt = _persisted.get("label_status") or lab.get("label_status")
                    try:
                        crepo.upsert_label_maturity(sym, anchor, _h, stt, lab.get("label_reason"))
                    except Exception:
                        pass
                    if stt == "mature":
                        matured += 1
                    elif stt == "pending":
                        pending += 1
                    else:
                        failed += 1
                    results.append({"symbol": sym, "anchor_date": anchor, "horizon": _h,
                                    "status": stt, "reason": lab.get("label_reason"),
                                    "target_date": lab.get("target_date")})
    failed_reasons = []
    for _r in results:
        if _r.get("status") in ("error", "save_error", "no_current_data", "save_failed"):
            _tag = "%s%s" % (_r.get("symbol", ""),
                             ("/" + str(_r.get("horizon"))) if _r.get("horizon") else "")
            failed_reasons.append("%s:%s" % (_tag, _r.get("reason") or _r.get("status")))
    return {"matured": matured, "pending": pending, "failed": failed,
            "failed_reasons": failed_reasons[:50], "results": results}


def mature_labels(symbols=None, today=None, horizon_ids=None) -> dict:
    """[兼容] 走既有 maturity_service（基于 collection_state）。生产主路径请用 mature_events。"""
    from ..collector import maturity_service
    return maturity_service.process_maturity(symbols=symbols, today=today, horizon_ids=horizon_ids)


def run_oos(symbol=None, horizon=None, limit=5000, include_fixtures=False) -> dict:
    """自动 OOS 评价闭环：只消费成熟真实标签 + 真实预测事件；样本不足返回 INSUFFICIENT 语义。"""
    return _oos_pipeline.run_oos_evaluation(symbol=symbol, horizon=horizon,
                                            limit=limit, include_fixtures=include_fixtures)


def build_calibration(symbol, horizon, model_name, model_version, feature_version=None,
                      calibration_version=None, alpha=None, min_samples=None,
                      include_fixtures=False) -> dict:
    """时间隔离共形校准；样本不足 → INSUFFICIENT（不标记 validated）。"""
    return _oos_pipeline.build_calibration(
        symbol, horizon, model_name, model_version, feature_version=feature_version,
        calibration_version=calibration_version, alpha=alpha, min_samples=min_samples,
        include_fixtures=include_fixtures)
