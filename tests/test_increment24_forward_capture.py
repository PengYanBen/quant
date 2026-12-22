"""Increment 24.2 — FORWARD 验证证据可信写入与时间链完整性 加固测试（hermetic，无网络）。

覆盖 §四 14 项回归要求 + 基础矩阵：
- P0-01：仅调用存储函数传 True 不能产生可信资格；run_and_record_forward_verification 真跑 raw/公司行为/复权验证，
  全通过且数据版本一致才写 VERIFIED；F8 全字段校验（verify_status/raw/corp/adjust/rule_version/data_version/绑定）。
- P1-01：prediction_completed_at、标签 captured_at 必须存在可解析；captured>=completed；matured>=captured；matured>=completed。
- P1-02：资格声明 + 审计同一事务；审计失败回滚无有效资格；并发只一个有效。
- STRICT validator 不变、结构性隔离。合成数据仅作逻辑单测，不是真实样本。
"""
import uuid
import time
import inspect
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
START = "2026-01-02"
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
    db = str(tmp_path / "pred242.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    ps._inited[0] = False
    pe._inited.clear()
    ps.init_phase1_tables()
    pe.init_prediction_event_tables()
    yield db
    ps._inited[0] = False
    pe._inited.clear()


def _insert_snapshot(symbol, df, data_as_of, captured, adjust=True, evidence_symbol=None):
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
                   str(pd.Timestamp(df["date"].min()).date()), str(pd.Timestamp(df["date"].max()).date()),
                   f.get("schema_version"), captured, cj, f.get("source_version"), "qfq", afv))
        c.execute("INSERT INTO local_capture_evidence(evidence_id,evidence_type,provider,dataset,symbol,"
                  "data_snapshot_id,data_vintage_id,content_hash,source_version,adjust_method,adjust_factor_version,"
                  "schema_version,captured_at,fetched_at,evidence_uri,verification_status,verified_at,created) "
                  "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (eid, "local_capture", "baostock", "ohlcv", evidence_symbol or symbol, dsid, "lv", ch,
                   f.get("source_version"), "qfq", afv, f.get("schema_version"), captured, captured,
                   "sqlite://test", "pending", None, time.time()))
    return {"dsid": dsid, "eid": eid, "ch": ch, "source_version": f.get("source_version")}


def _mk_feature(symbol, dsid, anchor, computed, source_version):
    fid = "fs-" + uuid.uuid4().hex[:12]
    with ps._lock, ps._conn() as c:
        c.execute("INSERT INTO feature_snapshots(snapshot_id,symbol,anchor_date,feature_version,"
                  "feature_schema_version,source_data_version,source_data_snapshot_id,source_timestamp,available_at,"
                  "feature_values,feature_quality,missing_feature_count,computed_at,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (fid, symbol, anchor, "v2", "v2", source_version, dsid, computed, computed, "{}", "{}", 0, computed, time.time()))
    return fid


def _verified_series(start, end):
    """构造能通过 baostock_verify 三项验证的合成 raw/qfq/hfq/af/div/cal。"""
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    raw_close = [10.0 + (i % 40) * 0.01 for i in range(n)]
    raw_df = pd.DataFrame({"date": dates, "open": raw_close,
                           "high": [c + 0.05 for c in raw_close], "low": [c - 0.05 for c in raw_close],
                           "close": raw_close, "volume": [1_000_000] * n, "amount": [1e7] * n,
                           "tradestatus": [1] * n})
    af_df = pd.DataFrame([
        {"code": "sh.600000", "dividOperateDate": pd.Timestamp("2020-01-01"), "foreAdjustFactor": 1.0, "backAdjustFactor": 1.0, "adjustFactor": 1.0},
        {"code": "sh.600000", "dividOperateDate": pd.Timestamp("2026-03-02"), "foreAdjustFactor": 0.9, "backAdjustFactor": 1.1, "adjustFactor": 1.1},
        {"code": "sh.600000", "dividOperateDate": pd.Timestamp("2026-08-03"), "foreAdjustFactor": 0.8, "backAdjustFactor": 1.2, "adjustFactor": 1.2},
    ]).sort_values("dividOperateDate").reset_index(drop=True)

    def gov(d):
        sub = af_df[af_df["dividOperateDate"] <= pd.Timestamp(d)]
        r = sub.iloc[-1]
        return float(r["foreAdjustFactor"]), float(r["backAdjustFactor"])

    ff = [gov(d)[0] for d in dates]
    bf = [gov(d)[1] for d in dates]
    qclose = [c * f for c, f in zip(raw_close, ff)]
    hclose = [c * f for c, f in zip(raw_close, bf)]
    qfq_df = pd.DataFrame({"date": dates, "open": qclose,
                           "high": [c * 1.005 for c in qclose], "low": [c * 0.995 for c in qclose],
                           "close": qclose, "volume": [1_000_000] * n, "amount": [1e7] * n, "tradestatus": [1] * n})
    hfq_df = pd.DataFrame({"date": dates, "open": hclose,
                           "high": [c * 1.005 for c in hclose], "low": [c * 0.995 for c in hclose],
                           "close": hclose, "volume": [1_000_000] * n, "amount": [1e7] * n, "tradestatus": [1] * n})
    qfq_df.attrs = {"source": "baostock", "adjust": "qfq", "adjust_factor_version": "af:test"}
    hfq_df.attrs = {"source": "baostock", "adjust": "hfq", "adjust_factor_version": "af:test"}
    raw_df.attrs = {"source": "baostock", "adjust": "", "adjust_factor_version": "af:test"}
    div_df = pd.DataFrame({"code": ["sh.600000", "sh.600000"],
                           "dividOperateDate": [pd.Timestamp("2026-03-02"), pd.Timestamp("2026-08-03")]})
    cal_df = pd.DataFrame({"calendar_date": dates, "is_trading_day": [1] * n})
    return raw_df, qfq_df, hfq_df, af_df, div_df, cal_df


def _direct_insert_verification(symbol, dsid, content_hash, data_version, raw, corp, adjust,
                                verify_status, rule_version, source=None):
    """[测试夹具] 直接写 forward_verification_evidence，仅用于 F8 读取分支覆盖（模拟已存在记录/损坏记录）。
    不经过公开 save 路径；不改变生产可信写入逻辑（生产只能由 run_and_record 持私有 capability 写 VERIFIED）。"""
    import uuid as _u
    if source is None:
        source = ps.TRUSTED_VERIFICATION_SOURCE
    with ps._lock, ps._conn() as c:
        c.execute("INSERT OR IGNORE INTO forward_verification_evidence(verification_id,symbol,data_snapshot_id,"
                  "content_hash,data_version,rule_version,raw_verified,corp_verified,adjust_verified,verify_status,"
                  "verification_source,verification_at,detail_json,created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  ("fv-" + _u.uuid4().hex[:16], symbol, dsid, content_hash, data_version, rule_version,
                   int(bool(raw)), int(bool(corp)), int(bool(adjust)), verify_status, source, None, "{}", time.time()))


def build(*, activation=ACT, anchor=ANCHOR, target=TARGET, pred_cap=PRED_CAP, feat=FEAT, cutoff=CUTOFF,
          completed=COMPLETED, tgt_cap=TGT_CAP, matured=MATURED, avail=AVAIL, include_matured=True,
          verification="runner", ver_overrides=None, null_pred_completed=False,
          label_evidence_symbol=None, label_snapshot_to_input=False, event_symbol="600000"):
    sym = event_symbol
    if activation is not None:
        with ps._lock, ps._conn() as c:
            c.execute("INSERT INTO collector_activation(activation_id,activation_at_utc,source_tz,activation_at_raw,"
                      "process_token,host,created) VALUES(?,?,?,?,?,?,?)",
                      ("ca-" + uuid.uuid4().hex[:8], activation, "Asia/Shanghai", activation, None, "test", time.time()))
    raw_df, qfq_df, hfq_df, af_df, div_df, cal_df = _verified_series(START, anchor)
    pred = _insert_snapshot(sym, qfq_df, anchor, pred_cap)
    # 可信验证写入
    if verification == "runner":
        ps.run_and_record_forward_verification(sym, pred["dsid"], raw_df=raw_df, qfq_df=qfq_df, hfq_df=hfq_df,
                                               af_df=af_df, div_df=div_df, cal_df=cal_df, start=START, end=anchor)
    elif verification == "custom":
        # 直接写库夹具：仅用于既有记录的 F8 读取分支覆盖（不走公开 save，不改可信写入路径）
        o = ver_overrides or {}
        _direct_insert_verification(sym, pred["dsid"], pred["ch"],
                                    o.get("data_version", pred["source_version"]),
                                    o.get("raw_verified", True), o.get("corp_verified", True),
                                    o.get("adjust_verified", True), o.get("verify_status", "VERIFIED"),
                                    o.get("rule_version", ps.FORWARD_VERIFY_RULE_VERSION),
                                    o.get("verification_source", ps.TRUSTED_VERIFICATION_SOURCE))
    # feature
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
    if null_pred_completed:
        with ps._lock, ps._conn() as c:
            c.execute("UPDATE prediction_events SET prediction_completed_at=NULL WHERE prediction_event_id=?", (event_id,))
    # 目标快照（预测之后）
    tdates = pd.bdate_range(end=pd.Timestamp(target), periods=40)
    tclose = [20.0 + i * 0.01 for i in range(40)]
    tdf = pd.DataFrame({"date": tdates, "open": tclose, "high": [c + 0.1 for c in tclose],
                        "low": [c - 0.1 for c in tclose], "close": tclose, "volume": [1_000_000] * 40, "amount": [1e7] * 40})
    tdf.attrs = {"source": "baostock", "adjust": "qfq", "adjust_factor_version": "af:test"}
    tgt = _insert_snapshot(sym, tdf, target, tgt_cap, evidence_symbol=label_evidence_symbol)
    tgt_close = float(tdf[tdf["date"].dt.strftime("%Y-%m-%d") == str(target)]["close"].iloc[-1])
    lid = "lbl-" + uuid.uuid4().hex[:12]
    lab = {"label_id": lid, "symbol": sym, "anchor_date": anchor, "horizon": "T+1", "target_date": target,
           "label_status": "mature", "target_close": tgt_close, "target_open": None, "target_high": None,
           "target_low": None, "price_data_version": "pv", "calculation_version": "lv1",
           "label_available_at": avail, "local_capture_evidence_id": tgt["eid"],
           "snapshot_id": (pred["dsid"] if label_snapshot_to_input else tgt["dsid"])}
    ps.save_multitarget_labels([lab])
    ps.set_label_forward_evidence(lid, label_availability_source="local_capture_observed",
                                  label_matured_at=(matured if include_matured else None),
                                  local_capture_evidence_id=tgt["eid"],
                                  prediction_event_id=event_id)
    return {"event_id": event_id, "label_id": lid, "pred": pred, "sym": sym,
            "pred_source_version": pred["source_version"], "pred_ch": pred["ch"]}


def _codes(v):
    return {r.get("code") for r in (v.get("reasons") or [])}


# ===== 正向：真实验证通过 → FORWARD_OOS_ELIGIBLE =====
def test_positive_forward_oos_eligible(env):
    s = build(verification="runner")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.FORWARD_OOS_ELIGIBLE, (v["status"], v["reasons"])
    assert ps.count_forward_oos_eligible() == 1


# ===== 1 仅调用存储函数传 True（无 trusted 来源）→ 不能产生可信资格 =====
def test_storage_func_true_not_trusted(env):
    s = build(verification="none")
    ps.save_forward_verification_evidence({"symbol": s["sym"], "data_snapshot_id": s["pred"]["dsid"],
                                           "content_hash": s["pred_ch"], "data_version": s["pred_source_version"],
                                           "rule_version": ps.FORWARD_VERIFY_RULE_VERSION,
                                           "raw_verified": True, "corp_verified": True, "adjust_verified": True,
                                           "verify_status": "VERIFIED"})  # 无 verification_source
    vf = ps.get_forward_verification_evidence(data_snapshot_id=s["pred"]["dsid"], content_hash=s["pred_ch"])
    assert vf["verify_status"] == "UNVERIFIED" and vf["verification_source"] != ps.TRUSTED_VERIFICATION_SOURCE
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] != fcv.FORWARD_OOS_ELIGIBLE and "VERIFICATION_NOT_TRUSTED" in _codes(v), v["reasons"]


# ===== 2/3/4 raw/corp/adjust 未通过 → BLOCKED =====
def test_raw_not_verified_blocked(env):
    s = build(verification="custom", ver_overrides={"verification_source": ps.TRUSTED_VERIFICATION_SOURCE,
                                                     "verify_status": "VERIFIED", "raw_verified": False,
                                                     "corp_verified": True, "adjust_verified": True})
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "RAW_NOT_VERIFIED" in _codes(v), v["reasons"]


def test_corp_not_verified_blocked(env):
    s = build(verification="custom", ver_overrides={"verification_source": ps.TRUSTED_VERIFICATION_SOURCE,
                                                    "verify_status": "VERIFIED", "raw_verified": True,
                                                    "corp_verified": False, "adjust_verified": True})
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "CORP_NOT_VERIFIED" in _codes(v), v["reasons"]


def test_adjust_not_verified_blocked(env):
    s = build(verification="custom", ver_overrides={"verification_source": ps.TRUSTED_VERIFICATION_SOURCE,
                                                    "verify_status": "VERIFIED", "raw_verified": True,
                                                    "corp_verified": True, "adjust_verified": False})
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "ADJUST_NOT_VERIFIED" in _codes(v), v["reasons"]


# ===== 5 verify_status 不为 VERIFIED → BLOCKED =====
def test_verify_status_not_verified_blocked(env):
    s = build(verification="custom", ver_overrides={"verification_source": ps.TRUSTED_VERIFICATION_SOURCE,
                                                    "verify_status": "UNVERIFIED", "raw_verified": True,
                                                    "corp_verified": True, "adjust_verified": True})
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "VERIFICATION_STATUS_NOT_VERIFIED" in _codes(v), v["reasons"]


# ===== 6 rule_version 不匹配 → REJECTED =====
def test_rule_version_mismatch_rejected(env):
    s = build(verification="custom", ver_overrides={"verification_source": ps.TRUSTED_VERIFICATION_SOURCE,
                                                    "verify_status": "VERIFIED", "raw_verified": True,
                                                    "corp_verified": True, "adjust_verified": True,
                                                    "rule_version": "old_rule_v0"})
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "VERIFICATION_RULE_VERSION_MISMATCH" in _codes(v), v["reasons"]


# ===== 7 data_version 与快照不匹配 → REJECTED =====
def test_data_version_mismatch_rejected(env):
    s = build(verification="custom", ver_overrides={"verification_source": ps.TRUSTED_VERIFICATION_SOURCE,
                                                    "verify_status": "VERIFIED", "raw_verified": True,
                                                    "corp_verified": True, "adjust_verified": True,
                                                    "data_version": "WRONG_VERSION"})
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "VERIFICATION_DATA_VERSION_MISMATCH" in _codes(v), v["reasons"]


# ===== 8 prediction_completed_at 缺失 → BLOCKED =====
def test_prediction_completed_missing_blocked(env):
    s = build(verification="runner", null_pred_completed=True)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "PREDICTION_COMPLETED_MISSING" in _codes(v), v["reasons"]


# ===== 9 标签 captured_at 缺失 → BLOCKED =====
def test_label_captured_at_missing_blocked(env):
    s = build(verification="runner", tgt_cap=None)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "LABEL_CAPTURED_AT_MISSING" in _codes(v), v["reasons"]


# ===== 10 captured_at 早于 prediction_completed_at → REJECTED =====
def test_label_captured_before_prediction_rejected(env):
    s = build(verification="runner", tgt_cap="2026-12-15T09:00:00+08:00")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "LABEL_CAPTURED_BEFORE_PREDICTION" in _codes(v), v["reasons"]


# ===== 11 label_matured_at 早于 captured_at → REJECTED =====
def test_label_matured_before_capture_rejected(env):
    s = build(verification="runner", tgt_cap="2026-12-18T15:06:00+08:00", matured="2026-12-18T15:00:00+08:00")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "LABEL_MATURED_BEFORE_CAPTURE" in _codes(v), v["reasons"]


# ===== 12 审计写入失败 → 不留有效资格 =====
def test_audit_write_failure_no_eligible(env, monkeypatch):
    s = build(verification="runner")
    def _boom(c, rec):
        raise RuntimeError("audit insert failed")
    monkeypatch.setattr(ps, "_insert_audit_row", _boom)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "ELIGIBILITY_PERSIST_FAILED" in _codes(v), v["reasons"]
    assert ps.count_forward_oos_eligible() == 0


# ===== 13 并发 → 只一个有效资格 =====
def test_concurrent_single_eligible(env):
    s = build(verification="runner")
    eid, lid = s["event_id"], s["label_id"]

    def run():
        return fcv.validate_forward_oos(eid, lid)["status"]

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda _: run(), range(8)))
    assert results.count(fcv.FORWARD_OOS_ELIGIBLE) == 1, results
    assert ps.count_forward_oos_eligible() == 1


# ===== 14 Strict PIT validator 不变 =====
def test_strict_validator_unchanged(env):
    s = build(verification="runner")
    ev = pe.get_prediction_event(s["event_id"])
    mode = pe.classify_evidence_mode(ev)
    assert (mode.get("mode") if isinstance(mode, dict) else mode) != "STRICT_PIT"
    vstrict = strict_v.validate(s["event_id"], s["label_id"], expected_symbol=s["sym"], expected_horizon="T+1",
                                model_info={"artifact_purpose": "production", "model_version": "v1",
                                            "is_statistical_baseline": True, "algorithm_version": "mc_v1"},
                                fixture_mode=True)
    assert vstrict.get("eligibility_status") != "ELIGIBLE"


# ===== 基础矩阵 =====
def test_run_and_record_verified(env):
    s = build(verification="runner")
    vf = ps.get_forward_verification_evidence(data_snapshot_id=s["pred"]["dsid"], content_hash=s["pred_ch"])
    assert vf and vf["verify_status"] == "VERIFIED" and vf["verification_source"] == ps.TRUSTED_VERIFICATION_SOURCE
    assert vf["raw_verified"] and vf["corp_verified"] and vf["adjust_verified"]


def test_run_and_record_unverified_on_hash_mismatch(env):
    # 用一个内容不匹配的 qfq_df 走 runner → hash_match False → UNVERIFIED
    raw_df, qfq_df, hfq_df, af_df, div_df, cal_df = _verified_series(START, ANCHOR)
    s = build(verification="none")
    bad_qfq = qfq_df.copy(); bad_qfq["close"] = bad_qfq["close"] + 5.0
    bad_qfq.attrs = dict(qfq_df.attrs)
    res = ps.run_and_record_forward_verification(s["sym"], s["pred"]["dsid"], raw_df=raw_df, qfq_df=bad_qfq,
                                                  hfq_df=hfq_df, af_df=af_df, div_df=div_df, cal_df=cal_df,
                                                  start=START, end=ANCHOR)
    assert res["ok"] is False and res["hash_match"] is False


def test_fixture_rejected(env):
    s = build(verification="runner")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"], fixture_mode=True)
    assert v["status"] == fcv.REJECTED and "FIXTURE_NOT_ALLOWED" in _codes(v)


def test_historical_backfill_rejected(env):
    # 数据日期远早于 collector 激活 → 回填 → REJECTED
    s = build(verification="runner", anchor="2020-12-15", target="2020-12-18",
              pred_cap="2020-12-15T15:06:00+08:00", feat="2020-12-15T15:06:30+08:00",
              cutoff="2020-12-15T15:10:00+08:00", completed="2020-12-15T15:10:00+08:00",
              tgt_cap="2020-12-18T15:06:00+08:00", matured="2020-12-18T15:08:00+08:00",
              avail="2020-12-18T15:00:00+08:00", activation=ACT)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "CAPTURE_BEFORE_ACTIVATION" in _codes(v), v["reasons"]


def test_label_evidence_wrong_symbol_rejected(env):
    s = build(verification="runner", label_evidence_symbol="000001")
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "LABEL_EVIDENCE_SYMBOL_MISMATCH" in _codes(v), v["reasons"]


def test_label_snapshot_evidence_mismatch_rejected(env):
    s = build(verification="runner", label_snapshot_to_input=True)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.REJECTED and "LABEL_EVIDENCE_SNAPSHOT_MISMATCH" in _codes(v), v["reasons"]


def test_no_activation_blocked(env):
    s = build(verification="runner", activation=None)
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED and "NO_COLLECTOR_ACTIVATION" in _codes(v), v["reasons"]


# ================= Increment 24.3：可信来源不可伪造 回归 =================
def test_save_trusted_source_all_true_unverified(env):
    # 4-1 直接调公开 save，传 trusted_verifier_run + 全 True → 必须 UNVERIFIED（不能伪造可信资格）
    s = build(verification="none")
    ps.save_forward_verification_evidence({"symbol": s["sym"], "data_snapshot_id": s["pred"]["dsid"],
        "content_hash": s["pred_ch"], "data_version": s["pred_source_version"],
        "rule_version": ps.FORWARD_VERIFY_RULE_VERSION, "raw_verified": True, "corp_verified": True,
        "adjust_verified": True, "verify_status": "VERIFIED",
        "verification_source": ps.TRUSTED_VERIFICATION_SOURCE})
    vf = ps.get_forward_verification_evidence(data_snapshot_id=s["pred"]["dsid"], content_hash=s["pred_ch"])
    assert vf["verify_status"] == "UNVERIFIED"
    assert vf["verification_source"] != ps.TRUSTED_VERIFICATION_SOURCE
    assert not (vf["raw_verified"] or vf["corp_verified"] or vf["adjust_verified"])
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] != fcv.FORWARD_OOS_ELIGIBLE and "VERIFICATION_NOT_TRUSTED" in _codes(v), v["reasons"]


def test_save_other_source_value_unverified(env):
    # 4-2 伪造 verification_source 的其他值 → 必须 UNVERIFIED
    s = build(verification="none")
    ps.save_forward_verification_evidence({"symbol": s["sym"], "data_snapshot_id": s["pred"]["dsid"],
        "content_hash": s["pred_ch"], "data_version": s["pred_source_version"],
        "rule_version": ps.FORWARD_VERIFY_RULE_VERSION, "raw_verified": True, "corp_verified": True,
        "adjust_verified": True, "verify_status": "VERIFIED", "verification_source": "attacker_supplied"})
    vf = ps.get_forward_verification_evidence(data_snapshot_id=s["pred"]["dsid"], content_hash=s["pred_ch"])
    assert vf["verify_status"] == "UNVERIFIED"


def test_save_cannot_construct_verified(env):
    # 4-3 直接构造 VERIFIED 状态 → 无法绕过真实验证
    s = build(verification="none")
    ps.save_forward_verification_evidence({"symbol": s["sym"], "data_snapshot_id": s["pred"]["dsid"],
        "content_hash": s["pred_ch"], "data_version": s["pred_source_version"],
        "rule_version": ps.FORWARD_VERIFY_RULE_VERSION, "raw_verified": True, "corp_verified": True,
        "adjust_verified": True, "verify_status": "VERIFIED", "verification_source": ps.TRUSTED_VERIFICATION_SOURCE})
    vf = ps.get_forward_verification_evidence(data_snapshot_id=s["pred"]["dsid"], content_hash=s["pred_ch"])
    assert vf["verify_status"] != "VERIFIED"


def test_real_runner_produces_verified(env):
    # 4-4 真实 runner 全部验证通过 → VERIFIED
    s = build(verification="runner")
    vf = ps.get_forward_verification_evidence(data_snapshot_id=s["pred"]["dsid"], content_hash=s["pred_ch"])
    assert vf["verify_status"] == "VERIFIED" and vf["verification_source"] == ps.TRUSTED_VERIFICATION_SOURCE
    assert vf["raw_verified"] and vf["corp_verified"] and vf["adjust_verified"]


def test_runner_fail_unverified(env):
    # 4-5 真实 runner 任一验证失败（此处公司行为失败）→ UNVERIFIED
    raw_df, qfq_df, hfq_df, af_df, div_df, cal_df = _verified_series(START, ANCHOR)
    s = build(verification="none")
    empty_div = pd.DataFrame({"code": [], "dividOperateDate": []})
    res = ps.run_and_record_forward_verification(s["sym"], s["pred"]["dsid"], raw_df=raw_df, qfq_df=qfq_df,
        hfq_df=hfq_df, af_df=af_df, div_df=empty_div, cal_df=cal_df, start=START, end=ANCHOR)
    assert res["ok"] is False and res["verify_status"] == "UNVERIFIED" and res["corp_verified"] is False


def test_hash_mismatch_unverified(env):
    # 4-6 hash 不一致 → UNVERIFIED
    raw_df, qfq_df, hfq_df, af_df, div_df, cal_df = _verified_series(START, ANCHOR)
    s = build(verification="none")
    bad = qfq_df.copy(); bad["close"] = bad["close"] + 5.0; bad.attrs = dict(qfq_df.attrs)
    res = ps.run_and_record_forward_verification(s["sym"], s["pred"]["dsid"], raw_df=raw_df, qfq_df=bad,
        hfq_df=hfq_df, af_df=af_df, div_df=div_df, cal_df=cal_df, start=START, end=ANCHOR)
    assert res["ok"] is False and res["hash_match"] is False


def test_forged_record_f8_blocked(env):
    # 4-7 F8 对伪造记录必须 BLOCKED（伪造后 verify_status=UNVERIFIED）
    s = build(verification="none")
    ps.save_forward_verification_evidence({"symbol": s["sym"], "data_snapshot_id": s["pred"]["dsid"],
        "content_hash": s["pred_ch"], "data_version": s["pred_source_version"],
        "rule_version": ps.FORWARD_VERIFY_RULE_VERSION, "raw_verified": True, "corp_verified": True,
        "adjust_verified": True, "verify_status": "VERIFIED", "verification_source": ps.TRUSTED_VERIFICATION_SOURCE})
    v = fcv.validate_forward_oos(s["event_id"], s["label_id"])
    assert v["status"] == fcv.BLOCKED, v["reasons"]
    assert ps.count_forward_oos_eligible() == 0


def test_public_save_has_no_capability_param(env):
    # 凭据/能力不能经公开函数参数授予
    import inspect as _inspect
    assert "capability" not in _inspect.signature(ps.save_forward_verification_evidence).parameters


# ================= Increment 25.1：移除模块级 capability 写入入口 回归 =================
def test_no_module_level_capability_or_writer(env):
    # 25.1 P0：模块不再暴露 capability 或内部写入函数（下划线不构成访问控制）
    assert not hasattr(ps, "_TRUSTED_VERIFICATION_CAPABILITY")
    assert not hasattr(ps, "_write_forward_verification_evidence")


def test_module_public_attrs_cannot_forge_verified(env):
    # 通过公开模块属性/普通存储接口，无法把调用者声明写成 VERIFIED
    s = build(verification="none")
    # 1) 普通存储入口：trusted_verifier_run + 全 True → 只能 UNVERIFIED
    ps.save_forward_verification_evidence({"symbol": s["sym"], "data_snapshot_id": s["pred"]["dsid"],
        "content_hash": s["pred_ch"], "data_version": s["pred_source_version"],
        "rule_version": ps.FORWARD_VERIFY_RULE_VERSION, "raw_verified": True, "corp_verified": True,
        "adjust_verified": True, "verify_status": "VERIFIED",
        "verification_source": ps.TRUSTED_VERIFICATION_SOURCE})
    vf = ps.get_forward_verification_evidence(data_snapshot_id=s["pred"]["dsid"], content_hash=s["pred_ch"])
    assert vf["verify_status"] == "UNVERIFIED" and vf["verification_source"] != ps.TRUSTED_VERIFICATION_SOURCE
    # 2) 遍历模块属性，确认不存在可写 VERIFIED 的独立内部写入入口
    assert "capability" not in __import__("inspect").signature(ps.save_forward_verification_evidence).parameters
    for name in dir(ps):
        if "forward_verification" in name and name.startswith("_write"):
            raise AssertionError("unexpected internal verification writer exposed: %s" % name)
