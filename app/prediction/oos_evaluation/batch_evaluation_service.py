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


def _run_batch_evaluation_impl(symbols=None, horizons=None,
                               evaluator_version=schemas.EVALUATOR_VERSION,
                               calculation_version=schemas.CALCULATION_VERSION,
                               fixture_mode=False, model_info_resolver=None,
                               max_pairs=200000, page_size=5000, checkpoint=None):
    batch_id = "batch-" + uuid.uuid4().hex[:16]
    started = time.time()
    counts = {"discovered": 0, "processed": 0, "eligible": 0, "blocked": 0,
              "rejected": 0, "failed": 0, "resolver_errors": 0, "skipped_resumed": 0}
    processed = set((checkpoint or {}).get("processed_pairs") or [])
    results = []
    try:
        pairs = discover_pairs(symbols=symbols, horizons=horizons, max_pairs=max_pairs, page_size=page_size)
    except Exception as e:  # noqa
        counts["failed"] += 1
        repository.save_batch_run({"batch_id": batch_id, "started_at": started,
                                   "finished_at": time.time(), "status": "discovery_error",
                                   "counts_json": json.dumps(counts), "note": "%s: %s" % (type(e).__name__, e)})
        return {"batch_id": batch_id, "status": "discovery_error", "error": str(e), **counts,
                "results": [], "checkpoint": {"processed_pairs": sorted(processed)},
                "selected_label_versions": {}}

    counts["discovered"] = len(pairs)
    selected = {}
    for ev, lb in pairs:
        eid = ev.get("prediction_event_id")
        lid = lb.get("label_id")
        pkey = "%s|%s" % (eid, lid)
        if pkey in processed:
            counts["skipped_resumed"] += 1
            continue
        # P0-09 #1：resolver 单独隔离，抛错不影响本批其它任务
        try:
            mi = model_info_resolver(ev, lb) if model_info_resolver else _model_info_from_event(ev)
        except Exception as e:  # noqa
            counts["resolver_errors"] += 1
            counts["failed"] += 1
            results.append({"prediction_event_id": eid, "label_id": lid,
                            "error": "resolver_error: %s: %s" % (type(e).__name__, str(e)[:140])})
            continue
        try:
            rec = evaluation_service.evaluate(
                eid, lid, expected_symbol=ev.get("symbol"), expected_horizon=ev.get("horizon"),
                model_info=mi, evaluator_version=evaluator_version,
                calculation_version=calculation_version, fixture_mode=fixture_mode)
            st = rec.get("eligibility_status")
            counts["processed"] += 1
            if st == schemas.ELIGIBLE:
                counts["eligible"] += 1
            elif st == schemas.REJECTED:
                counts["rejected"] += 1
            elif st == schemas.BLOCKED:
                counts["blocked"] += 1
            results.append({"prediction_event_id": eid, "label_id": lid, "status": st,
                            "evaluation_id": rec.get("evaluation_id"),
                            "reasons": json.loads(rec.get("eligibility_reasons_json") or "[]")})
            processed.add(pkey)
            selected[str((ev.get("symbol"), ev.get("horizon"), _date10(ev.get("data_as_of"))))] = lid
        except Exception as e:  # noqa  单对失败不影响其它（可重试）
            counts["failed"] += 1
            results.append({"prediction_event_id": eid, "label_id": lid,
                            "error": "%s: %s" % (type(e).__name__, str(e)[:160])})

    finished = time.time()
    status = "completed" if counts["failed"] == 0 else "completed_with_failures"
    repository.save_batch_run({"batch_id": batch_id, "started_at": started, "finished_at": finished,
                               "status": status, "counts_json": json.dumps(counts),
                               "note": "evaluator=%s calc=%s resumed_skip=%d" % (
                                   evaluator_version, calculation_version, counts["skipped_resumed"])})
    return {"batch_id": batch_id, "status": status, "started_at": started, "finished_at": finished,
            "evaluator_version": evaluator_version, "calculation_version": calculation_version,
            **counts, "results": results, "checkpoint": {"processed_pairs": sorted(processed)},
            "selected_label_versions": selected}


# ==================== 生产 / 测试入口隔离（P0-06 沿用）====================
def run_batch_evaluation(symbols=None, horizons=None,
                         evaluator_version=schemas.EVALUATOR_VERSION,
                         calculation_version=schemas.CALCULATION_VERSION,
                         model_info_resolver=None, max_pairs=200000, page_size=5000, checkpoint=None):
    """生产批量评估入口：固定 fixture_mode=False；调用方无法切换成 fixture。"""
    return _run_batch_evaluation_impl(
        symbols=symbols, horizons=horizons, evaluator_version=evaluator_version,
        calculation_version=calculation_version, fixture_mode=False,
        model_info_resolver=model_info_resolver, max_pairs=max_pairs, page_size=page_size,
        checkpoint=checkpoint)


def run_batch_evaluation_isolated_for_tests(symbols=None, horizons=None,
                                            evaluator_version=schemas.EVALUATOR_VERSION,
                                            calculation_version=schemas.CALCULATION_VERSION,
                                            model_info_resolver=None, max_pairs=200000, page_size=5000,
                                            checkpoint=None):
    """**仅测试隔离入口**：fixture_mode=True。生产代码不得调用。"""
    return _run_batch_evaluation_impl(
        symbols=symbols, horizons=horizons, evaluator_version=evaluator_version,
        calculation_version=calculation_version, fixture_mode=True,
        model_info_resolver=model_info_resolver, max_pairs=max_pairs, page_size=page_size,
        checkpoint=checkpoint)


def trigger_batch_evaluation(symbols=None, horizons=None, **kwargs):
    """人工触发 / 调度触发入口（生产路径，固定 fixture_mode=False）。供 scheduler 或 API 调用。"""
    return run_batch_evaluation(symbols=symbols, horizons=horizons, **kwargs)
