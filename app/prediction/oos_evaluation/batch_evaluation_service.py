"""增量15.1 · OOS 自动批量评估服务加固版（P0-09）。

闭环不变：Prediction Event → 标签成熟 → 配对 → 校验证据 → 评估 → 不可变记录。

P0-09 修复（不重建模块）：
1. model_info_resolver 纳入**单任务异常隔离**（resolver 抛错只计 resolver_errors，不中断整批）。
2. 同 symbol+horizon+anchor_date 多标签版本：按权威规则确定性选择
   （label_observed_at → label_available_at → calculation_version → label_id），**禁止 setdefault 静默保留第一条**；
   并记录 selected_label_versions 供修订追溯。
3. 数据库**分页**（offset 分页遍历，避免 limit 上限静默遗漏）。
4. 批次**断点恢复**（checkpoint：跳过已处理 pair；幂等由 evaluation evidence fingerprint 保证）。
5. 单对失败不影响其它；已成功记录为不可变（INSERT OR IGNORE），失败不破坏。
6. 生产入口固定 fixture_mode=False；fixture 仅隔离测试入口。
7. 人工触发 / 调度入口：trigger_batch_evaluation(...)。

诚实边界：无真实 vendor 证据/产物溯源时 validator 会 BLOCKED，本服务照实记录（非失败）。
"""
from __future__ import annotations

import json
import time
import uuid
import datetime

from .. import prediction_events as pe
from .. import phase1_store as ps
from . import evaluation_service, repository, schemas


def _date10(x):
    s = str(x or "").strip()
    return s[:10] if len(s) >= 10 else s


def _model_info_from_event(event):
    return {
        "model_name": event.get("model_name"),
        "model_version": event.get("model_version"),
        "feature_version": event.get("feature_version"),
        "calibration_version": event.get("calibration_version"),
        "artifact_purpose": None,
        "training_cutoff": None,
        "training_dataset_fingerprint": None,
    }


def _authoritative_label(existing, cand):
    """多标签版本权威选择：取 (label_observed_at, label_available_at, calculation_version, label_id) 最大者。"""
    def _k(lb):
        return (str(lb.get("label_observed_at") or ""), str(lb.get("label_available_at") or ""),
                str(lb.get("calculation_version") or ""), str(lb.get("label_id") or ""))
    if existing is None:
        return cand
    return cand if _k(cand) > _k(existing) else existing


def _paginate(fetch, page_size, hard_cap):
    """offset 分页遍历，避免 limit 上限静默遗漏。带无进展保护（防桩函数忽略 offset 死循环）。"""
    out = []
    offset = 0
    max_iters = max(1, (int(hard_cap) // max(1, int(page_size))) + 3)
    for _ in range(max_iters):
        page = fetch(offset, page_size)
        if not page:
            break
        out.extend(page)
        if len(page) < page_size or len(out) >= hard_cap:
            break
        offset += page_size
    return out[:int(hard_cap)]


def discover_pairs(symbols=None, horizons=None, max_pairs=200000, page_size=5000):
    """按 symbol+horizon+anchor_date 精确配对成熟标签与预测事件（分页 + 权威标签版本）。"""
    symbols = set(str(s) for s in symbols) if symbols else None
    horizons = set(str(h) for h in horizons) if horizons else None
    labels = _paginate(lambda off, lim: ps.list_multitarget_labels(status="mature", limit=lim, offset=off),
                       page_size, max_pairs * 4 + page_size)
    labels_by_key = {}
    for lb in labels:
        if str(lb.get("label_status")) != "mature":
            continue
        sym = str(lb.get("symbol") or "")
        if symbols is not None and sym not in symbols:
            continue
        hz = str(lb.get("horizon") or "")
        if horizons is not None and hz not in horizons:
            continue
        key = (sym, hz, _date10(lb.get("anchor_date")))
        labels_by_key[key] = _authoritative_label(labels_by_key.get(key), lb)  # 权威选择，非 setdefault
    events = _paginate(lambda off, lim: pe.list_prediction_events(limit=lim, offset=off),
                       page_size, max_pairs * 2 + page_size)
    pairs = []
    for ev in events:
        sym = str(ev.get("symbol") or "")
        hz = str(ev.get("horizon") or "")
        key = (sym, hz, _date10(ev.get("data_as_of")))
        lb = labels_by_key.get(key)
        if lb is not None:
            pairs.append((ev, lb))
            if len(pairs) >= max_pairs:
                break
    return pairs


def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _cfg_fp(symbols, horizons, evaluator_version, calculation_version, fixture_mode):
    import hashlib
    blob = json.dumps({"symbols": sorted([str(x) for x in (symbols or [])]),
                       "horizons": sorted([str(x) for x in (horizons or [])]),
                       "evaluator": evaluator_version, "calc": calculation_version,
                       "fixture": bool(fixture_mode)}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def _pair_fp(eid, lid, model_info_resolver, calculation_version):
    try:
        event = pe.get_prediction_event(eid)
        label = ps.get_multitarget_label(lid)
        if event is None or label is None:
            return None
        mi = model_info_resolver(event, label) if model_info_resolver else _model_info_from_event(event)
        return evaluation_service._evidence_fingerprint(eid, event, label, mi, calculation_version)
    except Exception:
        return None


def _empty_result(batch_id, status, error=None, processed_pairs=None):
    return {"batch_id": batch_id, "status": status, "error": error,
            "discovered": 0, "processed": 0, "eligible": 0, "blocked": 0, "rejected": 0,
            "failed": 0, "resolver_errors": 0, "skipped_resumed": 0, "results": [],
            "checkpoint": {"processed_pairs": processed_pairs or []}, "selected_label_versions": {}}


def _run_batch_evaluation_impl(symbols=None, horizons=None,
                               evaluator_version=schemas.EVALUATOR_VERSION,
                               calculation_version=schemas.CALCULATION_VERSION,
                               fixture_mode=None, model_info_resolver=None,
                               max_pairs=200000, page_size=5000, checkpoint=None,
                               batch_id=None, resume=False):
    started_real = time.time()
    started_iso = _now_iso()
    new_batch = not (batch_id and resume)
    _lease_owner = None
    if new_batch:
        batch_id = batch_id or ("batch-" + uuid.uuid4().hex[:16])
        prior_cp, prior_next_cursor = {}, None
    else:
        prog = repository.get_batch_progress(batch_id)
        if prog is None:
            return _empty_result(batch_id, "not_found", "batch_not_found",
                                 sorted((checkpoint or {}).get("processed_pairs") or []))
        if str(prog.get("evaluator_version") or "") != str(evaluator_version):
            return _empty_result(batch_id, "version_mismatch",
                                 "evaluator_version_mismatch(%s!=%s)" % (prog.get("evaluator_version"), evaluator_version),
                                 sorted((checkpoint or {}).get("processed_pairs") or []))
        if str(prog.get("calculation_version") or "") != str(calculation_version):
            return _empty_result(batch_id, "version_mismatch",
                                 "calculation_version_mismatch(%s!=%s)" % (prog.get("calculation_version"), calculation_version),
                                 sorted((checkpoint or {}).get("processed_pairs") or []))
        # P0-06：恢复前核对 configuration_fingerprint 覆盖的关键配置（symbols/horizons/fixture_mode）。
        #   若显式提供了与原批次不同的配置 → version_mismatch（不得覆盖原配置、不得继续执行）；
        #   未显式提供的项则继承原批次配置（保证按原策略续跑）。原 config_json 始终保留不覆盖。
        _stored_cfg = None
        try:
            _raw_cfg = repository.get_batch_config(batch_id)
            _stored_cfg = json.loads(_raw_cfg) if _raw_cfg else None
        except Exception:
            _stored_cfg = None
        if _stored_cfg is not None:
            _st_symbols = sorted([str(x) for x in (_stored_cfg.get("symbols") or [])])
            _st_horizons = sorted([str(x) for x in (_stored_cfg.get("horizons") or [])])
            _st_fixture = bool(_stored_cfg.get("fixture_mode"))
            if symbols is not None and sorted([str(x) for x in symbols]) != _st_symbols:
                return _empty_result(batch_id, "version_mismatch", "symbols_mismatch",
                                     sorted((checkpoint or {}).get("processed_pairs") or []))
            if horizons is not None and sorted([str(x) for x in horizons]) != _st_horizons:
                return _empty_result(batch_id, "version_mismatch", "horizons_mismatch",
                                     sorted((checkpoint or {}).get("processed_pairs") or []))
            if fixture_mode is not None and bool(fixture_mode) != _st_fixture:
                return _empty_result(batch_id, "version_mismatch", "fixture_mode_mismatch",
                                     sorted((checkpoint or {}).get("processed_pairs") or []))
            if symbols is None:
                symbols = _st_symbols or None
            if horizons is None:
                horizons = _st_horizons or None
            fixture_mode = _st_fixture
            # P0-06：恢复时沿用原批次分页策略（max_pairs/page_size），保证按页续跑
            try:
                if _stored_cfg.get("max_pairs"):
                    max_pairs = int(_stored_cfg.get("max_pairs"))
                if _stored_cfg.get("page_size"):
                    page_size = int(_stored_cfg.get("page_size"))
            except Exception:
                pass
        # P0-06：并发恢复原子领取批次租约（同一 batch_id 不能被两个 Worker 无保护执行；过期可回收）
        _lease_owner = "w-" + uuid.uuid4().hex[:12]
        try:
            _acquired = repository.acquire_batch_lease(batch_id, _lease_owner, ttl_seconds=300)
        except Exception:
            _acquired = False
        if not _acquired:
            return _empty_result(batch_id, "batch_locked",
                                 "batch_lease_held_by_another_worker",
                                 sorted((checkpoint or {}).get("processed_pairs") or []))
        prior_cp = repository.get_checkpoints(batch_id)
        prior_next_cursor = prog.get("next_cursor")

    if fixture_mode is None:
        fixture_mode = False
    counts = {"discovered": 0, "processed": 0, "eligible": 0, "blocked": 0,
              "rejected": 0, "failed": 0, "resolver_errors": 0, "skipped_resumed": 0}
    cfg_fp = _cfg_fp(symbols, horizons, evaluator_version, calculation_version, fixture_mode)

    repository.upsert_batch_progress({
        "batch_id": batch_id, "started_at": started_real, "finished_at": None,
        "status": "PROCESSING", "counts_json": json.dumps(counts), "note": "start",
        "evaluator_version": evaluator_version, "calculation_version": calculation_version,
        "configuration_fingerprint": cfg_fp, "source_evidence_fingerprint": None,
        "updated_at": started_iso, "total_count": None, "processed_count": 0,
        "failed_count": 0, "blocked_count": 0,
        "next_cursor": prior_next_cursor if not new_batch else None, "last_error": None, "is_partial": 0})

    if new_batch:
        try:
            repository.set_batch_config(batch_id, json.dumps({
                "symbols": sorted([str(x) for x in (symbols or [])]),
                "horizons": sorted([str(x) for x in (horizons or [])]),
                "fixture_mode": bool(fixture_mode),
                "max_pairs": int(max_pairs), "page_size": int(page_size),
                "sort_version": "v1"}, sort_keys=True))
        except Exception:
            pass

    try:
        pairs_all = discover_pairs(symbols=symbols, horizons=horizons,
                                   max_pairs=max(200000, int(max_pairs) + 1), page_size=page_size)
    except Exception as e:  # noqa
        counts["failed"] += 1
        repository.upsert_batch_progress({
            "batch_id": batch_id, "started_at": started_real, "finished_at": time.time(),
            "status": "discovery_error", "counts_json": json.dumps(counts),
            "note": "%s: %s" % (type(e).__name__, e), "evaluator_version": evaluator_version,
            "calculation_version": calculation_version, "configuration_fingerprint": cfg_fp,
            "source_evidence_fingerprint": None, "updated_at": _now_iso(), "total_count": 0,
            "processed_count": 0, "failed_count": counts["failed"], "blocked_count": 0,
            "next_cursor": None, "last_error": str(e)[:200], "is_partial": 0})
        if _lease_owner:
            try:
                repository.release_batch_lease(batch_id, _lease_owner)
            except Exception:
                pass
        return {"batch_id": batch_id, "status": "discovery_error", "error": str(e), **counts,
                "results": [], "checkpoint": {"processed_pairs": sorted((checkpoint or {}).get("processed_pairs") or [])},
                "selected_label_versions": {}}

    # P0-06：确定性排序 + 真实游标分页。恢复时从已保存 next_cursor 的偏移继续，
    #   不再每次都从第一条重新处理；每页处理完持久化 next_cursor，直到末尾返回 COMPLETED。
    try:
        pairs_all = sorted(pairs_all, key=lambda pl: (
            str((pl[0] or {}).get("symbol") or ""), str((pl[0] or {}).get("horizon") or ""),
            _date10((pl[0] or {}).get("data_as_of")), str((pl[0] or {}).get("prediction_event_id") or ""),
            str((pl[1] or {}).get("label_id") or "")))
    except Exception:
        pass
    _start = 0
    if not new_batch and prior_next_cursor not in (None, ""):
        try:
            _start = max(0, int(prior_next_cursor))
        except Exception:
            _start = 0
    _end = _start + int(max_pairs)
    pairs = pairs_all[_start:_end]
    counts["discovered"] = len(pairs_all)
    truncated = _end < len(pairs_all)
    next_cursor = str(_end) if truncated else None

    processed_legacy = set((checkpoint or {}).get("processed_pairs") or [])
    selected = {}
    results = []
    completed_pkeys = set()
    for ev, lb in pairs:
        eid = ev.get("prediction_event_id")
        lid = lb.get("label_id")
        pkey = "%s|%s" % (eid, lid)
        if pkey in processed_legacy:
            counts["skipped_resumed"] += 1
            completed_pkeys.add(pkey)
            continue
        cp = prior_cp.get((str(eid), str(lid)))
        if cp is not None and str(cp.get("task_status")) == "COMPLETED":
            cur_fp = _pair_fp(eid, lid, model_info_resolver, calculation_version)
            if cur_fp is not None and str(cur_fp) == str(cp.get("evidence_fingerprint")):
                counts["skipped_resumed"] += 1
                completed_pkeys.add(pkey)
                continue
        try:
            mi = model_info_resolver(ev, lb) if model_info_resolver else _model_info_from_event(ev)
        except Exception as e:  # noqa
            counts["resolver_errors"] += 1
            counts["failed"] += 1
            results.append({"prediction_event_id": eid, "label_id": lid,
                            "error": "resolver_error: %s: %s" % (type(e).__name__, str(e)[:140])})
            repository.upsert_checkpoint({
                "batch_id": batch_id, "prediction_event_id": str(eid), "label_id": str(lid),
                "evaluation_id": None, "task_status": "FAILED", "evidence_fingerprint": None,
                "evaluator_version": evaluator_version, "calculation_version": calculation_version,
                "retry_count": int((cp or {}).get("retry_count") or 0) + 1,
                "last_error": "resolver_error", "started_at": _now_iso(), "updated_at": _now_iso()})
            continue
        try:
            rec = evaluation_service.evaluate(
                eid, lid, expected_symbol=ev.get("symbol"), expected_horizon=ev.get("horizon"),
                model_info=mi, evaluator_version=evaluator_version,
                calculation_version=calculation_version, fixture_mode=fixture_mode)
            st = rec.get("eligibility_status")
            counts["processed"] += 1
            if st == schemas.ELIGIBLE:
                counts["eligible"] += 1; task_status = "COMPLETED"
            elif st == schemas.REJECTED:
                counts["rejected"] += 1; task_status = "REJECTED"
            elif st == schemas.BLOCKED:
                counts["blocked"] += 1; task_status = "BLOCKED"
            else:
                task_status = "BLOCKED"
            results.append({"prediction_event_id": eid, "label_id": lid, "status": st,
                            "evaluation_id": rec.get("evaluation_id"),
                            "reasons": json.loads(rec.get("eligibility_reasons_json") or "[]")})
            completed_pkeys.add(pkey)
            selected[str((ev.get("symbol"), ev.get("horizon"), _date10(ev.get("data_as_of"))))] = lid
            repository.upsert_checkpoint({
                "batch_id": batch_id, "prediction_event_id": str(eid), "label_id": str(lid),
                "evaluation_id": rec.get("evaluation_id"), "task_status": task_status,
                "evidence_fingerprint": rec.get("evidence_fingerprint"),
                "evaluator_version": evaluator_version, "calculation_version": calculation_version,
                "retry_count": int((cp or {}).get("retry_count") or 0),
                "last_error": None, "started_at": _now_iso(), "updated_at": _now_iso()})
        except Exception as e:  # noqa
            counts["failed"] += 1
            results.append({"prediction_event_id": eid, "label_id": lid,
                            "error": "%s: %s" % (type(e).__name__, str(e)[:160])})
            repository.upsert_checkpoint({
                "batch_id": batch_id, "prediction_event_id": str(eid), "label_id": str(lid),
                "evaluation_id": None, "task_status": "FAILED", "evidence_fingerprint": None,
                "evaluator_version": evaluator_version, "calculation_version": calculation_version,
                "retry_count": int((cp or {}).get("retry_count") or 0) + 1,
                "last_error": "%s: %s" % (type(e).__name__, str(e)[:160]),
                "started_at": _now_iso(), "updated_at": _now_iso()})
        repository.upsert_batch_progress({
            "batch_id": batch_id, "started_at": started_real, "finished_at": None,
            "status": "PROCESSING", "counts_json": json.dumps(counts), "note": "progress",
            "evaluator_version": evaluator_version, "calculation_version": calculation_version,
            "configuration_fingerprint": cfg_fp, "source_evidence_fingerprint": None,
            "updated_at": _now_iso(), "total_count": len(pairs_all),
            "processed_count": counts["processed"] + counts["skipped_resumed"],
            "failed_count": counts["failed"], "blocked_count": counts["blocked"],
            "next_cursor": next_cursor, "last_error": None, "is_partial": 1 if truncated else 0})

    finished = time.time()
    if truncated:
        status, db_status = "partial", "PROCESSING"
    elif counts["failed"] == 0:
        status, db_status = "completed", "COMPLETED"
    else:
        status, db_status = "completed_with_failures", "FAILED"
    repository.upsert_batch_progress({
        "batch_id": batch_id, "started_at": started_real, "finished_at": finished,
        "status": db_status, "counts_json": json.dumps(counts),
        "note": "evaluator=%s calc=%s resumed_skip=%d truncated=%s" % (
            evaluator_version, calculation_version, counts["skipped_resumed"], truncated),
        "evaluator_version": evaluator_version, "calculation_version": calculation_version,
        "configuration_fingerprint": cfg_fp, "source_evidence_fingerprint": None,
        "updated_at": _now_iso(), "total_count": len(pairs_all),
        "processed_count": counts["processed"] + counts["skipped_resumed"],
        "failed_count": counts["failed"], "blocked_count": counts["blocked"],
        "next_cursor": next_cursor, "last_error": None, "is_partial": 1 if truncated else 0})
    if _lease_owner:
        try:
            repository.release_batch_lease(batch_id, _lease_owner)
        except Exception:
            pass
    return {"batch_id": batch_id, "status": status, "started_at": started_real, "finished_at": finished,
            "evaluator_version": evaluator_version, "calculation_version": calculation_version,
            "truncated": truncated, "partial": truncated, "next_cursor": next_cursor,
            **counts, "results": results,
            "checkpoint": {"processed_pairs": sorted(completed_pkeys | processed_legacy)},
            "selected_label_versions": selected}


def run_batch_evaluation(symbols=None, horizons=None,
                         evaluator_version=schemas.EVALUATOR_VERSION,
                         calculation_version=schemas.CALCULATION_VERSION,
                         model_info_resolver=None, max_pairs=200000, page_size=5000, checkpoint=None,
                         batch_id=None, resume=False):
    """生产批量评估入口：固定 fixture_mode=False。"""
    return _run_batch_evaluation_impl(
        symbols=symbols, horizons=horizons, evaluator_version=evaluator_version,
        calculation_version=calculation_version, fixture_mode=False,
        model_info_resolver=model_info_resolver, max_pairs=max_pairs, page_size=page_size,
        checkpoint=checkpoint, batch_id=batch_id, resume=resume)


def run_batch_evaluation_isolated_for_tests(symbols=None, horizons=None,
                                            evaluator_version=schemas.EVALUATOR_VERSION,
                                            calculation_version=schemas.CALCULATION_VERSION,
                                            model_info_resolver=None, max_pairs=200000, page_size=5000,
                                            checkpoint=None, batch_id=None, resume=False):
    """**仅测试隔离入口**：fixture_mode=True。生产代码不得调用。"""
    return _run_batch_evaluation_impl(
        symbols=symbols, horizons=horizons, evaluator_version=evaluator_version,
        calculation_version=calculation_version, fixture_mode=True,
        model_info_resolver=model_info_resolver, max_pairs=max_pairs, page_size=page_size,
        checkpoint=checkpoint, batch_id=batch_id, resume=resume)


def trigger_batch_evaluation(symbols=None, horizons=None, **kwargs):
    return run_batch_evaluation(symbols=symbols, horizons=horizons, **kwargs)


def resume_batch_evaluation(batch_id, **kwargs):
    """按 batch_id 从数据库断点恢复（须与原始 evaluator/calculation 版本一致）。"""
    return _run_batch_evaluation_impl(batch_id=batch_id, resume=True, **kwargs)
