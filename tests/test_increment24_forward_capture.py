"""Increment 24.1 — FORWARD_CAPTURE 资格验证真实性与证据绑定 加固测试（hermetic，无网络）。

覆盖 §七 12 项回归要求 + 基础矩阵。构造"内部一致前向时间线"作为逻辑单测输入（非真实样本）：
- 预测输入快照(anchor) + 目标快照(target，预测之后采集) 两条链；
- 真实性验证只来自持久化 forward_verification_evidence；标签证据实际核验；label_matured_at >= prediction_completed_at。
STRICT validator 不放松、结构性隔离。
"""
import uuid
import time
import inspect
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from app.prediction import config as pconfig
from app.prediction import phase1_store as ps
from app.prediction import prediction_events as pe
from app.prediction import data_versioning as dv
from app.prediction.oos_evaluation import forward_capture_validator as fcv
from app.prediction.oos_evaluation import validator as strict_v

ACT = "2026-12-01T00:00:00+08:00"
ANCHOR = "2026-12-15"
PRED_CAP = "2026-12-15T15:06:00+08:00"
FEAT = "2026-12-15T15:06:30+08:00"
CUTOFF = "2026-12-15T15:10:00+08:00"
COMPLETED = "2026-12-15T15:10:00+08:00"
TARGET = "2026-12-18"
TGT_CAP = "2026-12-18T15:06:00+08:00"
MATURED = "2026-12-18T15:08:00+08:00"
AVAIL = "2026-12-18T15:00:00+08:00"


@pytest.fixture()
def env(monkeypatch, tmp_path):
    db = str(tmp_path / "pred241.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    pe._inited.clear()
    ps.init_phase1_tables()
    pe.init_prediction_event_tables()
    yield db
    ps._inited[0] = False
    pe._inited.clear()


def _df(end, n=40, base=10.0):
    dates = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    closes = [base + i * 0.01 for i in range(n)]
    df = pd.DataFrame({"date": dates, "open": closes, "high": [c + 0.2 for c in closes],
                       "low": [c - 0.2 for c in closes], "close": closes,
                       "volume": [1_000_000] * n, "amount": [10_000_000.0] * n})
    df.attrs = {"source": "baostock", "adjust": "qfq", "adjust_factor_version": "af:test"}
    return df


def _mk_snap(symbol, end, data_as_of, captured, adjust=True, evidence_symbol=None, dataset="ohlcv"):
    df = _df(end)
    f = dv.data_snapshot_fields(df)
    ch, cj = f["content_hash"], f["content_json"]
    afv = (f.get("adjust_factor_version") or "af:test") if adjust else None
    dsid = "ds-" + uuid.uuid4().hex[:12]
    eid = "ev-" + uuid.uuid4().hex[:12]
    with ps._lock, ps._conn() as c:
        c.execute("INSERT INTO data_snapshot_metadata(snapshot_id,symbol,source,adjust,data_asof,fingerprint,"
                  "created,content_hash,row_count,date_min,date_max,schema_version,fetched_at,content_json,"
                  "source_version,adjust_method,adjust_factor_version) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (dsid, symbol, "baostock", "qfq", data_as_of, "fp", time.time(), ch, len(df),
                   str(df["date"].min().date()), str(df["date"].max().date()), f.get("schema_version"),
                   captured, cj, f.get("source_version"), "qfq", afv))
        c.execute("INSERT INTO local_capture_evidence(evidence_id,evidence_type,provider,dataset,symbol,"
                  "data_snapshot_id,data_vintage_id,content_hash,source_version,adjust_method,adjust_factor_version,"
                  "schema_version,captured_at,fetched_at,evidence_uri,verification_status,verified_at,created) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (eid, "local_capture", "baostock", dataset, evidence_symbol or symbol, dsid, "lv", ch,
                   f.get("source_version"), "qfq", afv, f.get("schema_version"), captured, captured,
                   "sqlite://test", "pending", None, time.time()))
    return {"dsid": dsid, "eid": eid, "ch": ch, "df": df, "source_version": f.get("source_version")}


def _mk_feature(symbol, dsid, anchor, computed, source_version):
    fid = "fs-" + uuid.uuid4().hex[:12]
    with ps._lock, ps._conn() as c:
        c.execute("INSERT INTO feature_snapshots(snapshot_id,symbol,anchor_date,feature_version,"
                  "feature_schema_version,source_data_version,source_data_snapshot_id,source_timestamp,available_at,"
                  "feature_values,feature_quality,missing_feature_count,computed_at,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (fid, symbol, anchor, "v2", "v2", source_version, dsid, computed, computed, "{}", "{}", 0, computed, time.time()))
    return fid


def build(*, activation=ACT, anchor=ANCHOR, target=TARGET, pred_cap=PRED_CAP, feat=FEAT, cutoff=CUTOFF,
          completed=COMPLETED, tgt_cap=TGT_CAP, matured=MATURED, avail=AVAIL,
          persist_verification=True, verification_symbol=None, verification_snapshot=None, verification_hash=None,
          input_adjust=True, label_evidence_symbol=None, label_evidence_adjust=True, label_evidence_id=None,
          label_snapshot_override=None, label_snapshot_to_input=False, include_matured=True, label_source="local_capture_observed",
          label_status="mature", bind_label_event=True, event_symbol="600000"):
    sym = event_symbol
    if activation is not None:
        with ps._lock, ps._conn() as c:
            c.execute("INSERT INTO collector_activation(activation_id,activation_at_utc,source_tz,activation_at_raw,"
                      "process_token,host,created) VALUES(?,?,?,?,?,?,?)",
                      ("ca-" + uuid.uuid4().hex[:8], activation, "Asia/Shanghai", activation, None, "test", time.time()))
    pred = _mk_snap(sym, anchor, anchor, pred_cap, adjust=input_adjust)
    if persist_verification:
        ps.save_forward_verification_evidence({
            "symbol": verification_symbol or sym,
            "data_snapshot_id": verification_snapshot or pred["dsid"],
            "content_hash": verification_hash or pred["ch"],
            "data_version": "v1", "rule_version": fcv.RULE_VERSION,
            "raw_verified": True, "corp_verified": True, "adjust_verified": True, "verify_status": "VERIFIED"})
    fsid = _mk_feature(sym, pred["dsid"], anchor, feat, pred["source_version"])
    dist = {"high": {"p10": 10.0, "p50": 10.4, "p90": 10.8}, "low": {"p10": 9.0, "p50": 9.4, "p90": 9.8},
            "close": {"p10": 9.5, "p50": 9.9, "p90": 10.3}}
    ev = pe.create_prediction_event(
        symbol=sym, horizon="T+1", prediction_started_at=feat, prediction_completed_at=completed,
        feature_available_at=feat, input_data_snapshot_id=pred["dsid"], feature_snapshot_id=fsid,
        model_name="statistical_mc", model_version="v1", feature_version="v2", prediction_cutoff=cutoff,
        prediction_status="produced", data_fetched_at=pred_cap, first_observed_at=pred_cap, data_as_of=anchor,
        vendor_published_at=None, source_record_id=pred["eid"], local_hash_verified=True,
        pred_distribution=dist, algo_metadata={"algorithm_version": "mc_v1"})
    event_id = ev["prediction_event_id"]
    tgt = _mk_snap(sym, target, target, tgt_cap, adjust=label_evidence_adjust, evidence_symbol=label_evidence_symbol)
    tdf = tgt["df"]
    tclose = float(tdf[tdf["date"].dt.strftime("%Y-%m-%d") == str(target)]["close"].iloc[-1])
    lid = "lbl-" + uuid.uuid4().hex[:12]
    evid = label_evidence_id or tgt["eid"]
    lab = {"label_id": lid, "symbol": sym, "anchor_date": anchor, "horizon": "T+1", "target_date": target,
           "label_status": label_status, "target_close": (tclose if label_status == "mature" else None),
           "target_open": None, "target_high": None, "target_low": None, "price_data_version": "pv",
           "calculation_version": "lv1", "label_available_at": avail,
           "local_capture_evidence_id": evid,
           "snapshot_id": (pred["dsid"] if label_snapshot_to_input else (label_snapshot_override or tgt["dsid"]))}
    ps.save_multitarget_labels([lab])
    ps.set_label_forward_evidence(lid, label_availability_source=label_source,
                                  label_matured_at=(matured if include_matured else None),
                                  local_capture_evidence_id=evid,
                                  prediction_event_id=(event_id if bind_label_event else "WRONG-EVENT"))
    return {"event_id": event_id, "label_id": lid, "pred": pred, "tgt": tgt}


def _codes(v):
    return {r.get("code") for r in (v.get("reasons") or [])}


# ---------- 正向：全部满足 → FORWARD_OOS_ELIGIBLE ----------
def test_positive_forward_oos_eligible(env):
    s = build()
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.FORWARD_OOS_ELIGIBLE, (v["status"], v["reasons"])
    assert v["evidence_mode"] == "FORWARD_CAPTURE" and v["oos_track"] == "FORWARD"
    assert ps.count_forward_oos_eligible() == 1


# ---------- 1/2 P0-01：API/函数不接受 raw_verified/corp_verified 参数 ----------
def test_api_rejects_raw_verified_kwarg(env):
    s = build()
    assert "raw_verified" not in inspect.signature(fcv.validate_forward_oos).parameters
    with pytest.raises(TypeError):
        fcv.validate_forward_oos(s["event_id"], s["label_id"], raw_verified=True)


def test_api_rejects_corp_verified_kwarg(env):
    s = build()
    assert "corp_verified" not in inspect.signature(fcv.validate_forward_oos).parameters
    with pytest.raises(TypeError):
        fcv.validate_forward_oos(s["event_id"], s["label_id"], corp_verified=True)


# ---------- 3 缺可信验证记录 → BLOCKED ----------
def test_missing_verification_record_blocked(env):
    s = build(persist_verification=False)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "VERIFICATION_EVIDENCE_MISSING" in _codes(v), v["reasons"]


# ---------- 4 伪造 evidence ID → BLOCKED ----------
def test_fake_evidence_id_blocked(env):
    s = build(label_evidence_id="nonexistent-eid")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "LABEL_EVIDENCE_MISSING" in _codes(v), v["reasons"]


# ---------- 5 标签 evidence 对应错误股票 → REJECTED ----------
def test_label_evidence_wrong_symbol_rejected(env):
    s = build(label_evidence_symbol="000001")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "LABEL_EVIDENCE_SYMBOL_MISMATCH" in _codes(v), v["reasons"]


# ---------- 6 验证证据绑定错误股票 → REJECTED ----------
def test_verification_wrong_symbol_rejected(env):
    s = build(verification_symbol="000001")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "VERIFICATION_BINDING_MISMATCH" in _codes(v), v["reasons"]


# ---------- 7 缺 label_matured_at → BLOCKED ----------
def test_label_matured_at_missing_blocked(env):
    s = build(include_matured=False)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "LABEL_MATURED_AT_MISSING" in _codes(v), v["reasons"]


# ---------- 8 仅有 label_available_at 不得通过 ----------
def test_only_label_available_at_not_pass(env):
    s = build(include_matured=False)  # label_available_at 仍设置，但缺 matured
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] != fcv.FORWARD_OOS_ELIGIBLE
    assert "LABEL_MATURED_AT_MISSING" in _codes(v), v["reasons"]


# ---------- 9 label_matured_at 早于 prediction_completed_at → REJECTED ----------
def test_matured_before_prediction_rejected(env):
    s = build(matured="2026-12-15T15:05:00+08:00")  # < completed 15:10
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "LABEL_MATURED_BEFORE_PREDICTION" in _codes(v), v["reasons"]


# ---------- 10 标签快照与采集证据不匹配 → REJECTED ----------
def test_label_snapshot_evidence_mismatch_rejected(env):
    # label.snapshot_id 指向输入快照(而非标签证据的 target 快照) → 身份不一致
    s = build(label_snapshot_to_input=True)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "LABEL_EVIDENCE_SNAPSHOT_MISMATCH" in _codes(v), v["reasons"]


# ---------- 11 并发重复请求只产生一个有效资格 ----------
def test_concurrent_duplicate_single_eligible(env):
    s = build()
    eid, lid = s["event_id"], s["label_id"]

    def run():
        return fcv.validate_forward_oos(eid, lid)["status"]

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda _: run(), range(8)))
    assert results.count(fcv.FORWARD_OOS_ELIGIBLE) == 1, results
    assert ps.count_forward_oos_eligible() == 1


# ---------- 12 原 Strict PIT validator 保持不变 ----------
def test_strict_validator_unchanged(env):
    s = build()
    ev = pe.get_prediction_event(s["event_id"])
    mode = pe.classify_evidence_mode(ev)
    assert (mode.get("mode") if isinstance(mode, dict) else mode) != "STRICT_PIT"
    vstrict = strict_v.validate(s["event_id"], s["label_id"], expected_symbol="600000", expected_horizon="T+1",
                                model_info={"artifact_purpose": "production", "model_version": "v1",
                                            "is_statistical_baseline": True, "algorithm_version": "mc_v1"},
                                fixture_mode=True)
    assert vstrict.get("eligibility_status") != "ELIGIBLE"


# ---------- 基础矩阵（保留） ----------
def test_fixture_rejected(env):
    s = build()
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], fixture_mode=True)
    assert v["status"] == fcv.REJECTED and "FIXTURE_NOT_ALLOWED" in _codes(v)


def test_historical_backfill_rejected(env):
    s = build(anchor="2020-01-02", target="2020-01-07", pred_cap="2020-01-02T15:06:00+08:00",
              feat="2020-01-02T15:06:30+08:00", cutoff="2020-01-02T15:10:00+08:00",
              completed="2020-01-02T15:10:00+08:00", tgt_cap="2020-01-07T15:06:00+08:00",
              matured="2020-01-07T15:08:00+08:00", avail="2020-01-07T15:00:00+08:00", activation=ACT)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "CAPTURE_BEFORE_ACTIVATION" in _codes(v), v["reasons"]


def test_capture_after_cutoff_rejected(env):
    s = build(pred_cap="2026-12-15T16:00:00+08:00")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "CAPTURE_AFTER_CUTOFF" in _codes(v), v["reasons"]


def test_feature_after_cutoff_rejected(env):
    s = build(feat="2026-12-15T16:00:00+08:00", completed="2026-12-15T16:05:00+08:00")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "FEATURE_AFTER_CUTOFF" in _codes(v), v["reasons"]


def test_no_activation_blocked(env):
    s = build(activation=None)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "NO_COLLECTOR_ACTIVATION" in _codes(v), v["reasons"]
