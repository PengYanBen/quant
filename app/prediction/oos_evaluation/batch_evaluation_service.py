"""增量13.9 · OOS 自动批量评估服务（P1-01）。

把「已产生的真实 Prediction Event」与「已成熟的真实 multitarget_labels」按
symbol+horizon+anchor_date 精确配对，逐对调用 evaluation_service.evaluate，
生成不可变 OOS 评估记录（P1-02 幂等/可重试），并持久化批次运行记录。

闭环：Prediction Event → 标签成熟 → 配对 → 校验证据 → 评估 → 不可变记录 → 供决策读取风险。

诚实边界：
- 无真实 vendor 证据 / 无模型产物溯源（P0-02 未做）时，validator 会 BLOCKED；
  本服务照实记录 BLOCKED 原因（不是失败），且 BLOCKED 不阻止后续证据修复后重评（fingerprint 变→新记录）。
- 实时事件不得冒充历史回测；fixture 测试数据 is_test_fixture=1，排除出正式统计。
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
    """从事件读取模型身份；无 artifact registry（P0-02 未做）→ 训练溯源缺失，将被 validator BLOCKED。"""
    return {
        "model_name": event.get("model_name"),
        "model_version": event.get("model_version"),
        "feature_version": event.get("feature_version"),
        "calibration_version": event.get("calibration_version"),
        "artifact_purpose": None,           # 服务端无产物溯源 → 明确未知，不臆造
        "training_cutoff": None,
        "training_dataset_fingerprint": None,
    }


def discover_pairs(symbols=None, horizons=None, max_pairs=2000):
    """按 symbol+horizon+anchor_date 精确配对成熟标签与预测事件。返回 [(event, label), ...]。"""
    symbols = set(str(s) for s in symbols) if symbols else None
    horizons = set(str(h) for h in horizons) if horizons else None
    labels = ps.list_multitarget_labels(status="mature", limit=200000)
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
        labels_by_key.setdefault(key, lb)
    events = pe.list_prediction_events(limit=100000)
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
                               fixture_mode=False, model_info_resolver=None, max_pairs=2000):
    """内部实现：可携带 fixture_mode。生产入口见 run_batch_evaluation（强制 False）。"""
    batch_id = "batch-" + uuid.uuid4().hex[:16]
    started = time.time()
    counts = {"discovered": 0, "processed": 0, "eligible": 0, "blocked": 0,
              "rejected": 0, "failed": 0}
    results = []
    try:
        pairs = discover_pairs(symbols=symbols, horizons=horizons, max_pairs=max_pairs)
    except Exception as e:  # noqa
        counts["failed"] += 1
        repository.save_batch_run({"batch_id": batch_id, "started_at": started,
                                   "finished_at": time.time(), "status": "discovery_error",
                                   "counts_json": json.dumps(counts), "note": "%s: %s" % (type(e).__name__, e)})
        return {"batch_id": batch_id, "status": "discovery_error", "error": str(e), **counts, "results": []}

    counts["discovered"] = len(pairs)
    for ev, lb in pairs:
        eid = ev.get("prediction_event_id")
        lid = lb.get("label_id")
        mi = model_info_resolver(ev, lb) if model_info_resolver else _model_info_from_event(ev)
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
            results.append({"prediction_event_id": eid, "label_id": lid,
                            "status": st, "evaluation_id": rec.get("evaluation_id"),
                            "reasons": json.loads(rec.get("eligibility_reasons_json") or "[]")})
        except Exception as e:  # noqa  单对失败不影响其它（可重试）
            counts["failed"] += 1
            results.append({"prediction_event_id": eid, "label_id": lid,
                            "error": "%s: %s" % (type(e).__name__, str(e)[:160])})

    finished = time.time()
    status = "completed" if counts["failed"] == 0 else "completed_with_failures"
    repository.save_batch_run({"batch_id": batch_id, "started_at": started, "finished_at": finished,
                               "status": status, "counts_json": json.dumps(counts),
                               "note": "evaluator=%s calc=%s" % (evaluator_version, calculation_version)})
    return {"batch_id": batch_id, "status": status, "started_at": started, "finished_at": finished,
            "evaluator_version": evaluator_version, "calculation_version": calculation_version,
            **counts, "results": results}


# ==================== P0-06：生产 / 测试入口隔离 ====================
def run_batch_evaluation(symbols=None, horizons=None,
                         evaluator_version=schemas.EVALUATOR_VERSION,
                         calculation_version=schemas.CALCULATION_VERSION,
                         model_info_resolver=None, max_pairs=2000):
    """生产批量评估入口（P0-06）：**固定 fixture_mode=False**。

    调用方无法通过任何参数把正式评估切换成 fixture 模式；fixture 只能经明确隔离的
    测试入口 run_batch_evaluation_isolated_for_tests 启用。
    """
    return _run_batch_evaluation_impl(
        symbols=symbols, horizons=horizons, evaluator_version=evaluator_version,
        calculation_version=calculation_version, fixture_mode=False,
        model_info_resolver=model_info_resolver, max_pairs=max_pairs)


def run_batch_evaluation_isolated_for_tests(symbols=None, horizons=None,
                                            evaluator_version=schemas.EVALUATOR_VERSION,
                                            calculation_version=schemas.CALCULATION_VERSION,
                                            model_info_resolver=None, max_pairs=2000):
    """**仅测试隔离入口**：fixture_mode=True（产出 is_test_fixture=1）。生产代码不得调用。"""
    return _run_batch_evaluation_impl(
        symbols=symbols, horizons=horizons, evaluator_version=evaluator_version,
        calculation_version=calculation_version, fixture_mode=True,
        model_info_resolver=model_info_resolver, max_pairs=max_pairs)
