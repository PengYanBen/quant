"""Increment 24 — FORWARD_CAPTURE 独立评估通道 单元测试（hermetic，无网络）。

覆盖 §六 测试重点 / §12 矩阵。构造"内部一致的前向时间线"作为逻辑单测输入（不是真实样本），
并明确 STRICT 通道未放宽：本地采集事件在严格 validator 下仍 BLOCKED、证据模式非 STRICT_PIT。
真实 FORWARD_OOS_ELIGIBLE 需采集器启动后真实累积，本机今日=0（见报告）。
"""
import os
import uuid
import time
import json

import pandas as pd
import pytest

from app.prediction import config as pconfig
from app.prediction import phase1_store as ps
from app.prediction import prediction_events as pe
from app.prediction import data_versioning as dv
from app.prediction.oos_evaluation import forward_capture_validator as fcv
from app.prediction.oos_evaluation import validator as strict_v


@pytest.fixture()
def env(monkeypatch, tmp_path):
    db = str(tmp_path / "pred24.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    pe._inited.clear()
    ps.init_phase1_tables()
    pe.init_prediction_event_tables()
    yield db
    ps._inited[0] = False
    pe._inited.clear()


def _df(end="2026-12-15", n=40):
    dates = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    closes = [10.0 + i * 0.01 for i in range(n)]
    df = pd.DataFrame({
        "date": dates, "open": closes, "high": [c + 0.2 for c in closes],
        "low": [c - 0.2 for c in closes], "close": closes,
        "volume": [1_000_000] * n, "amount": [10_000_000.0] * n,
    })
    df.attrs = {"source": "baostock", "adjust": "qfq", "adjust_factor_version": "af:testhash"}
    return df


def build(*, activation="2026-12-01T00:00:00+08:00", data_asof="2026-12-15",
          captured="2026-12-15T15:06:00+08:00", feature_computed="2026-12-15T15:06:30+08:00",
          cutoff="2026-12-15T15:10:00+08:00", pred_completed="2026-12-15T15:10:00+08:00",
          target="2026-12-18", label_status="mature", label_source="local_capture_observed",
          label_matured="2026-12-18T15:06:00+08:00", label_available="2026-12-18T15:00:00+08:00",
          drop_adjust=False, tamper=False, bind_label=True, no_activation=False):
    df = _df(end=data_asof)
    fields = dv.data_snapshot_fields(df)
    ch = fields["content_hash"]
    cj = fields.get("content_json")
    assert cj is not None, "data_snapshot_fields 未返回 content_json"
    afv = None if drop_adjust else (fields.get("adjust_factor_version") or "af:testhash")
    dsid = "ds-" + uuid.uuid4().hex[:12]
    eid = "ev-" + uuid.uuid4().hex[:12]
    fid = "fs-" + uuid.uuid4().hex[:12]
    store_cj = cj
    if tamper:
        df2 = df.copy(); df2["close"] = df2["close"] + 5.0
        store_cj = dv.data_snapshot_fields(df2).get("content_json")
    with ps._lock, ps._conn() as c:
        if not no_activation:
            c.execute("INSERT INTO collector_activation(activation_id,activation_at_utc,source_tz,"
                      "activation_at_raw,process_token,host,created) VALUES(?,?,?,?,?,?,?)",
                      ("ca-" + uuid.uuid4().hex[:8], activation, "Asia/Shanghai", activation, None, "test", time.time()))
        c.execute("INSERT INTO data_snapshot_metadata(snapshot_id,symbol,source,adjust,data_asof,fingerprint,"
                  "created,content_hash,row_count,date_min,date_max,schema_version,fetched_at,content_json,"
                  "source_version,adjust_method,adjust_factor_version) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (dsid, "600000", "baostock", "qfq", data_asof, "fp", time.time(), ch, len(df),
                   str(df["date"].min().date()), str(df["date"].max().date()), fields.get("schema_version"),
                   captured, store_cj, fields.get("source_version"), "qfq", afv))
        c.execute("INSERT INTO local_capture_evidence(evidence_id,evidence_type,provider,dataset,symbol,"
                  "data_snapshot_id,data_vintage_id,content_hash,source_version,adjust_method,adjust_factor_version,"
                  "schema_version,captured_at,fetched_at,evidence_uri,verification_status,verified_at,created) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (eid, "local_capture", "baostock", "ohlcv", "600000", dsid, "lv", ch,
                   fields.get("source_version"), "qfq", afv, fields.get("schema_version"), captured, captured,
                   "sqlite://test", "pending", None, time.time()))
        c.execute("INSERT INTO feature_snapshots(snapshot_id,symbol,anchor_date,feature_version,"
                  "feature_schema_version,source_data_version,source_data_snapshot_id,source_timestamp,available_at,"
                  "feature_values,feature_quality,missing_feature_count,computed_at,created) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (fid, "600000", data_asof, "v2", "v2", fields.get("source_version"), dsid, captured,
                   feature_computed, "{}", "{}", 0, feature_computed, time.time()))
    dist = {"high": {"p10": 10.0, "p50": 10.4, "p90": 10.8},
            "low": {"p10": 9.0, "p50": 9.4, "p90": 9.8},
            "close": {"p10": 9.5, "p50": 9.9, "p90": 10.3}}
    ev = pe.create_prediction_event(
        symbol="600000", horizon="T+1", prediction_started_at=feature_computed,
        prediction_completed_at=pred_completed, feature_available_at=feature_computed,
        input_data_snapshot_id=dsid, feature_snapshot_id=fid, model_name="statistical_mc",
        model_version="v1", feature_version="v2", prediction_cutoff=cutoff, prediction_status="produced",
        data_fetched_at=captured, first_observed_at=captured, data_as_of=data_asof,
        vendor_published_at=None, source_record_id=eid, local_hash_verified=True,
        pred_distribution=dist, algo_metadata={"algorithm_version": "mc_v1"})
    event_id = ev["prediction_event_id"]
    lid = "lbl-" + uuid.uuid4().hex[:12]
    lab = {"label_id": lid, "symbol": "600000", "anchor_date": data_asof, "horizon": "T+1",
           "target_date": target, "label_status": label_status,
           "target_close": (10.5 if label_status == "mature" else None),
           "target_open": 10.2, "target_high": 10.8, "target_low": 9.8,
           "price_data_version": fields.get("source_version") or "pv", "calculation_version": "lv1",
           "label_available_at": label_available, "local_capture_evidence_id": eid, "snapshot_id": dsid}
    ps.save_multitarget_labels([lab])
    ps.set_label_forward_evidence(lid, label_availability_source=label_source,
                                  label_matured_at=label_matured, local_capture_evidence_id=eid,
                                  prediction_event_id=(event_id if bind_label else "WRONG-EVENT"))
    return {"event_id": event_id, "label_id": lid, "dsid": dsid, "eid": eid}


def _codes(verdict):
    return {r.get("code") for r in (verdict.get("reasons") or [])}


# ---------- 正向：全部满足 → FORWARD_OOS_ELIGIBLE ----------
def test_positive_forward_oos_eligible(env):
    s = build()
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.FORWARD_OOS_ELIGIBLE, (v["status"], v["reasons"])
    assert v["evidence_mode"] == "FORWARD_CAPTURE" and v["oos_track"] == "FORWARD"
    # 审计 append-only 落库
    audits = ps.list_forward_oos_audit(prediction_event_id=s["event_id"], label_id=s["label_id"])
    assert any(a["status"] == fcv.FORWARD_OOS_ELIGIBLE for a in audits)


# ---------- FIXTURE 隔离 ----------
def test_fixture_rejected(env):
    s = build()
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True, fixture_mode=True)
    assert v["status"] == fcv.REJECTED and "FIXTURE_NOT_ALLOWED" in _codes(v)


# ---------- 历史回填不能生成前向 OOS ----------
def test_historical_backfill_rejected(env):
    s = build(data_asof="2020-01-02", captured="2020-01-02T15:06:00+08:00",
              feature_computed="2020-01-02T15:06:30+08:00", cutoff="2020-01-02T15:10:00+08:00",
              pred_completed="2020-01-02T15:10:00+08:00", target="2020-01-07",
              label_matured="2020-01-07T15:06:00+08:00", label_available="2020-01-07T15:00:00+08:00",
              activation="2026-12-01T00:00:00+08:00")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.REJECTED and "CAPTURE_BEFORE_ACTIVATION" in _codes(v), v["reasons"]


# ---------- 采集时间晚于 cutoff ----------
def test_capture_after_cutoff_rejected(env):
    s = build(captured="2026-12-15T16:00:00+08:00")  # cutoff 15:10
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.REJECTED and "CAPTURE_AFTER_CUTOFF" in _codes(v), v["reasons"]


# ---------- Feature 晚于 cutoff ----------
def test_feature_after_cutoff_rejected(env):
    s = build(feature_computed="2026-12-15T16:00:00+08:00", pred_completed="2026-12-15T16:05:00+08:00")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.REJECTED and "FEATURE_AFTER_CUTOFF" in _codes(v), v["reasons"]


# ---------- Snapshot 篡改 ----------
def test_snapshot_tamper_blocked(env):
    s = build(tamper=True)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.BLOCKED and "CONTENT_HASH_MISMATCH" in _codes(v), v["reasons"]


# ---------- 缺 adjust_factor_version ----------
def test_missing_adjust_factor_version_rejected(env):
    s = build(drop_adjust=True)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.REJECTED and "ADJUST_FACTOR_VERSION_MISSING" in _codes(v), v["reasons"]


# ---------- 标签无真实采集证据（label_matured 缺失）----------
def test_label_not_captured_blocked(env):
    s = build(label_matured=None)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.BLOCKED and "LABEL_NOT_CAPTURED" in _codes(v), v["reasons"]


# ---------- 缺 label_availability_source ----------
def test_label_source_missing_rejected(env):
    s = build(label_source=None)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] == fcv.REJECTED and "LABEL_SOURCE_MISSING" in _codes(v), v["reasons"]


# ---------- 未成熟标签 ----------
def test_label_immature_blocked(env):
    s = build(label_status="pending", label_source="local_capture_observed", label_matured=None)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v["status"] in (fcv.BLOCKED,) and ("LABEL_NOT_MATURED" in _codes(v) or "LABEL_NOT_CAPTURED" in _codes(v)), v["reasons"]


# ---------- 重复样本隔离 ----------
def test_duplicate_blocked(env):
    s = build()
    v1 = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v1["status"] == fcv.FORWARD_OOS_ELIGIBLE
    v2 = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    assert v2["status"] == fcv.BLOCKED and "DUPLICATE_SAMPLE" in _codes(v2), v2["reasons"]


# ---------- STRICT 通道未放宽 + 结构性隔离 ----------
def test_strict_path_unchanged_and_isolated(env):
    s = build()
    ev = pe.get_prediction_event(s["event_id"])
    mode = pe.classify_evidence_mode(ev)
    assert (mode.get("mode") if isinstance(mode, dict) else mode) != "STRICT_PIT"
    # 严格 validator 仍拒绝（本地采集非 STRICT）
    vstrict = strict_v.validate(s["event_id"], s["label_id"], expected_symbol="600000",
                                expected_horizon="T+1",
                                model_info={"artifact_purpose": "production", "model_version": "v1",
                                            "is_statistical_baseline": True, "algorithm_version": "mc_v1"},
                                fixture_mode=True)
    assert vstrict.get("eligibility_status") != "ELIGIBLE", vstrict.get("eligibility_status")


# ---------- 无 collector 激活 → 拒绝 ----------
def test_no_activation_blocked(env):
    s = build(no_activation=True)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True, corp_verified=True)
    # 无 Collector 激活 = 无法核验前向来源 → BLOCKED（区别于历史回填的 REJECTED）
    assert v["status"] == fcv.BLOCKED and "NO_COLLECTOR_ACTIVATION" in _codes(v), v["reasons"]
