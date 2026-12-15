"""第三轮 P0-01（PIT 强制）与 Item2（行情快照唯一匹配）回归测试。"""
import os
import sys
import hashlib

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.prediction import pit_validation as pv
from app.prediction import phase1_training as pt


# ---------------- P0-01：PIT 强制 ----------------

def _snap(avail="2024-03-13T15:00:00+08:00", vals=None, per="auto"):
    vals = vals if vals is not None else {"close": 10.0, "ma5": 9.5}
    if per == "auto":
        per = {k: avail for k in vals}
    return {"available_at": avail, "feature_values": vals,
            "feature_quality": {"per_feature_available_at": per}}


def test_cutoff_none_rejected_feature():
    r = pv.validate_feature_snapshot_pit(_snap(), None)
    assert r["ok"] is False and "prediction_cutoff_missing" in r["reasons"]


def test_cutoff_none_rejected_label():
    labels = [{"symbol": "600519", "anchor_date": "2024-03-13", "horizon": "T+1",
               "label_status": "mature", "label_available_at": "2024-03-14T15:00:00+08:00"}]
    r = pv.validate_label_availability(labels, None)
    assert r["ok"] is False and "prediction_cutoff_missing" in r["reasons"]


def test_strict_eligible_cutoff_none_rejected():
    r = pv.strict_pit_eligible("strict_point_in_time", snapshot=_snap(), prediction_cutoff=None)
    assert r["eligible"] is False and any("prediction_cutoff_missing" in x for x in r["reasons"])


def test_available_at_missing_rejected():
    s = _snap(); s["available_at"] = None
    r = pv.validate_feature_snapshot_pit(s, "2024-03-20")
    assert r["ok"] is False and any("snapshot_available_at_missing" in x for x in r["reasons"])


def test_feature_evidence_missing_rejected():
    s = _snap(vals={"close": 10.0}, per={})       # 无逐特征可用时间证据
    r = pv.validate_feature_snapshot_pit(s, "2024-03-20")
    assert r["ok"] is False and any("feature_available_evidence_missing(close)" in x for x in r["reasons"])


def test_feature_time_after_cutoff_rejected():
    s = _snap(avail="2024-03-25T15:00:00+08:00")
    r = pv.validate_feature_snapshot_pit(s, "2024-03-20")
    assert r["ok"] is False and any("> cutoff" in x for x in r["reasons"])


def test_timezone_same_instant_ok_and_before_rejected():
    s = _snap(avail="2024-03-13T15:00:00+08:00")   # == 07:00Z
    assert pv.validate_feature_snapshot_pit(s, "2024-03-13T07:00:00+00:00")["ok"] is True
    assert pv.validate_feature_snapshot_pit(s, "2024-03-13T06:59:00+00:00")["ok"] is False


def test_intraday_vs_eod():
    s = _snap(avail="2024-03-13T15:00:00+08:00")
    assert pv.validate_feature_snapshot_pit(s, "2024-03-13T09:30:00")["ok"] is False   # 盘中<收盘
    assert pv.validate_feature_snapshot_pit(s, "2024-03-13")["ok"] is True            # EOD date-only


def test_parse_fail_not_ignored():
    s = _snap(); s["available_at"] = "not-a-date"
    r = pv.validate_feature_snapshot_pit(s, "2024-03-20")
    assert r["ok"] is False and any("parse_fail" in x for x in r["reasons"])


def test_training_entry_rejects_empty_cutoff():
    with pytest.raises(ValueError):
        pt.build_training_samples_matched([], [], [], prediction_cutoff=None)
    with pytest.raises(ValueError):
        pt.build_training_samples_matched([], [], [], prediction_cutoff="  ")


def test_old_label_level_not_training_entry():
    with pytest.raises(RuntimeError):
        pt.build_training_samples([], prediction_cutoff="2026-12-31", mode=pv.STRICT_MODE)


def test_build_from_store_rejects_none_cutoff(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, phase1_store
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "x.db"))
    phase1_store._inited[0] = False
    phase1_store.init_phase1_tables()
    with pytest.raises(ValueError):
        pt.build_training_dataset_from_store("600519", prediction_cutoff=None)
    phase1_store._inited[0] = False


# ---------------- Item2：行情快照唯一匹配 ----------------

def _full(seed):
    return hashlib.sha256(seed.encode()).hexdigest()


def _pdv(full, source="test", adjust="qfq", truncate=False):
    tok = full[:32] if truncate else full
    return "2026-12-01|%s|%s|content=%s" % (source, adjust, tok)


def test_data_snapshot_single_exact():
    h = _full("a")
    label = {"symbol": "600519", "price_data_version": _pdv(h)}
    ds = [{"snapshot_id": "d1", "symbol": "600519", "content_hash": h, "source": "test", "adjust": "qfq"}]
    got, errs = pt.match_data_snapshot_for_label(label, ds)
    assert got and not errs and got["snapshot_id"] == "d1"


def test_data_snapshot_full_hash_disambiguates():
    base = "a" * 32; h1 = base + "1" * 32; h2 = base + "2" * 32
    label = {"symbol": "600519", "price_data_version": _pdv(h1)}     # 完整 64 token
    ds = [{"snapshot_id": "d1", "symbol": "600519", "content_hash": h1, "source": "test", "adjust": "qfq"},
          {"snapshot_id": "d2", "symbol": "600519", "content_hash": h2, "source": "test", "adjust": "qfq"}]
    got, errs = pt.match_data_snapshot_for_label(label, ds)
    assert got and got["snapshot_id"] == "d1" and not errs


def test_data_snapshot_prefix_collision_ambiguous_rejected():
    base = "a" * 32; h1 = base + "1" * 32; h2 = base + "2" * 32
    label = {"symbol": "600519", "price_data_version": _pdv(h1, truncate=True)}   # token=base(32)
    ds = [{"snapshot_id": "d1", "symbol": "600519", "content_hash": h1, "source": "test", "adjust": "qfq"},
          {"snapshot_id": "d2", "symbol": "600519", "content_hash": h2, "source": "test", "adjust": "qfq"}]
    got, errs = pt.match_data_snapshot_for_label(label, ds)
    # P0-03：短 hash 不再前缀匹配，直接证据不足拒绝（仍必须 got is None）
    assert got is None and any("legacy_short_hash" in e for e in errs)


def test_data_snapshot_explicit_binding():
    h = _full("b")
    label = {"symbol": "600519", "price_data_version": _pdv(h), "source_data_snapshot_id": "dX"}
    ds = [{"snapshot_id": "dX", "symbol": "600519", "content_hash": h, "source": "test", "adjust": "qfq"}]
    got, errs = pt.match_data_snapshot_for_label(label, ds)
    assert got and got["snapshot_id"] == "dX"


def test_data_snapshot_different_symbol_rejected():
    h = _full("c")
    label = {"symbol": "600519", "price_data_version": _pdv(h)}
    ds = [{"snapshot_id": "d1", "symbol": "000001", "content_hash": h, "source": "test", "adjust": "qfq"}]
    got, errs = pt.match_data_snapshot_for_label(label, ds)
    assert got is None and any("missing" in e for e in errs)


def test_data_snapshot_adjust_mismatch_rejected():
    h = _full("d")
    label = {"symbol": "600519", "price_data_version": _pdv(h, adjust="qfq")}
    ds = [{"snapshot_id": "d1", "symbol": "600519", "content_hash": h, "source": "test", "adjust": "none"}]
    got, errs = pt.match_data_snapshot_for_label(label, ds)
    assert got is None and any(("adjust_mismatch" in e or "version_mismatch" in e) for e in errs)


def test_data_snapshot_source_mismatch_rejected():
    h = _full("e")
    label = {"symbol": "600519", "price_data_version": _pdv(h, source="test")}
    ds = [{"snapshot_id": "d1", "symbol": "600519", "content_hash": h, "source": "other", "adjust": "qfq"}]
    got, errs = pt.match_data_snapshot_for_label(label, ds)
    assert got is None and any("source_mismatch" in e for e in errs)
