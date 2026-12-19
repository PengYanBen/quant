#!/usr/bin/env python3
"""增量13.9 · 校准证据库 + 真实 OOS 生产闭环 —— 端到端可跑演示。

演示链路：
  预测事件 + 成熟标签 → OOS 评估(run_oos_evaluation) → ELIGIBLE 样本
    → 共形校准证据(build_calibration, validated) → 决策读取校准(_resolve_calibration / _calib_ok=True)

重要：
  * 本脚本在**隔离的临时 SQLite 库**中运行，**不写入真实 data/prediction.db**。
  * 使用**明确标注的合成夹具**仅用于演示“链路可跑通”，**不用于冒充真实模型预测**。
  * 真实运行请调用 POST /api/prediction/oos/run 与 /api/prediction/oos/calibrate（基于真实数据）。
"""
import json
import os
import sys
import tempfile

# 必须在导入 config 之前设置隔离临时库，避免污染真实数据
_TMP = tempfile.mkdtemp(prefix="oos_chain_demo_")
os.environ["PREDICTION_DB_PATH"] = os.path.join(_TMP, "demo.db")
os.environ["PREDICTION_ENABLED"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app.prediction.config as pconfig
from app.prediction.oos_evaluation import repository as oosrepo, pipeline, schemas
from app.prediction.calibration import store as cal_store
from app.prediction.decision import decision_service as dsvc
from app.prediction.models import artifact_registry as ar
import app.prediction.prediction_events as pe
import app.prediction.phase1_store as ps


def _dist(base=100.0):
    return {t: {"p10": base - 2, "p25": base - 1, "p50": base, "p75": base + 1, "p90": base + 2}
            for t in ("high", "low", "close")}


def main():
    print("=" * 78)
    print("增量13.9 · 校准证据库 + 真实 OOS 生产闭环 —— 端到端演示")
    print("隔离临时库:", pconfig.PREDICTION_DB_PATH)
    print("（合成夹具仅演示机制，不代表真实预测；真实数据请走 /api/prediction/oos/*）")
    print("=" * 78)
    oosrepo.reset_for_tests()
    cal_store.reset_for_tests()
    ar.reset_for_tests()

    # 注册可信模型制品（P0-05 注册表；OOS validator 按 artifact_id 重读）
    ar.register_artifact({"artifact_id": "A1", "model_name": "lightgbm", "model_version": "v1",
                          "algorithm_version": "reg:quantileerror",
                          "training_cutoff": "2026-05-30T15:00:00+08:00",
                          "training_dataset_fingerprint": "fp1", "feature_schema_version": "v1",
                          "artifact_purpose": "production", "training_sample_count": 300})

    # ---- 步骤1：预测事件 + 成熟标签 → OOS 评估 ----
    ev = {"prediction_event_id": "peX", "symbol": "600000", "horizon": "T+1",
          "prediction_status": "ok", "prediction_cutoff": "2026-06-01T15:00:00+08:00",
          "data_as_of": "2026-06-01", "input_data_snapshot_id": "ds1", "feature_snapshot_id": "fs1",
          "prediction_started_at": "2026-06-01T15:01:00+08:00",
          "prediction_completed_at": "2026-06-01T15:02:00+08:00",
          "feature_version": "fv1", "calibration_version": "cv1",
          "model_name": "lightgbm", "model_version": "v1",
          "pred_distribution_json": json.dumps(_dist())}
    lb = {"label_id": "lbX", "symbol": "600000", "horizon": "T+1",
          "anchor_date": "2026-06-01", "target_date": "2026-06-02", "label_status": "mature",
          "calculation_version": "calc1", "calculation_rule_version": "rule1",
          "target_high": 101.0, "target_low": 99.0, "target_close": 100.0,
          "path_min_return_from_entry": -0.08, "path_max_return_from_entry": 0.05, "target_return": 0.03,
          "reference_return_from_anchor_close": 0.03, "executable_return_from_next_open": 0.028,
          "vendor_evidence_id": "vv1", "snapshot_id": "ds1", "price_data_version": "pdv1",
          "provider": "eastmoney", "label_available_at": "2026-06-02T15:00:00+08:00",
          "label_availability_source": "vendor_published_at"}
    pe.list_prediction_events = lambda **k: [ev]
    ps.list_multitarget_labels = lambda **k: [lb]
    pe.get_prediction_event = lambda eid: ev if eid == ev["prediction_event_id"] else None
    ps.get_multitarget_label = lambda lid: lb if lid == lb["label_id"] else None
    pe.classify_evidence_mode = lambda e: {"mode": "STRICT_PIT", "issues": []}
    pe.get_event_distribution = lambda e: json.loads(e["pred_distribution_json"])

    print("\n[步骤1] run_oos_evaluation：预测事件 + 成熟标签 → OOS 评估")
    s = pipeline.run_oos_evaluation(symbol="600000", horizon="T+1")
    print("  labels=%(labels_considered)d events=%(events_considered)d matched=%(matched)d "
          "evaluated=%(evaluated)d eligible=%(eligible)d blocked=%(blocked)d rejected=%(rejected)d" % s)
    assert s["eligible"] >= 1, "闭环未产出 ELIGIBLE（演示夹具应通过准入）"

    # ---- 步骤2：ELIGIBLE OOS 样本 → 共形校准证据 ----
    print("\n[步骤2] build_calibration：25 条 ELIGIBLE OOS 残差 → split-conformal 校准证据")
    for i in range(25):
        rec = schemas.empty_record()
        rec.update({
            "prediction_event_id": "pe%d" % i, "label_id": "lb%d" % i,
            "symbol": "600000", "horizon": "T+1", "model_name": "lightgbm", "model_version": "v1",
            "feature_version": "fv1", "calibration_version": "cv1",
            "prediction_distribution_json": json.dumps(_dist()),
            "actual_ohlc_json": json.dumps({"high": 100.5, "low": 99.5, "close": 100.0}),
            "eligibility_status": schemas.ELIGIBLE, "evaluation_status": schemas.EVAL_EVALUATED,
            "oos_status": schemas.OOS_VALID, "sample_date": "2026-05-%02d" % ((i % 28) + 1),
            "calculation_version": "oos_calculation_v1", "is_test_fixture": 0,
        })
        oosrepo.save_evaluation(rec)
    c = pipeline.build_calibration("600000", "T+1", "lightgbm", "v1", calibration_version="cv1")
    print("  status=%s sample_count=%s calibrated_coverage=%s nominal_coverage=%s period=%s"
          % (c["status"], c.get("sample_count"), c.get("calibrated_coverage"),
             c.get("nominal_coverage"), c.get("period")))
    assert c["status"] == "OK", "校准证据未生成"

    # ---- 步骤3：决策读取校准证据 ----
    print("\n[步骤3] _resolve_calibration / _calib_ok：决策层真实读取校准证据")
    evd = {"model_name": "lightgbm", "model_version": "v1", "calibration_version": "cv1"}
    cal = dsvc._resolve_calibration(evd, "T+1")
    ok = dsvc._calib_ok({"calibration_status": cal["calibration_status"],
                         "calibration_expired": cal["calibration_expired"]})
    print("  calibration_version=%s status=%s expired=%s sample_count=%s evidence_id=%s _calib_ok=%s"
          % (cal["calibration_version"], cal["calibration_status"], cal["calibration_expired"],
             cal["calibration_sample_count"], cal["calibration_evidence_id"], ok))
    assert cal["calibration_status"] == "split_conformal_oos_validated" and ok

    print("\n" + "=" * 78)
    print("结论：链路已打通 ——")
    print("  预测事件 + 成熟标签 → OOS ELIGIBLE → split-conformal 校准证据(validated) → 决策 _calib_ok=True")
    print("说明：以上为隔离临时库中的合成夹具演示；真实运行请调 /api/prediction/oos/run 与 /api/prediction/oos/calibrate。")
    print("=" * 78)


if __name__ == "__main__":
    main()
