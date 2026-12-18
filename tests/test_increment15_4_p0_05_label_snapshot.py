"""增量15.4 · P0-05 标签快照强制 fail-closed —— 真实 SQLite 单元/集成测试。

直接测试 validator._verify_label_evidence_formal：标签必须绑定真实 OHLC 快照(label.snapshot_id)、
快照记录存在、content_hash 非空、与 label 内容哈希一致，且 Vendor Evidence verified + 哈希/ provider/
dataset/data_vintage/adjustment 一致；price_data_version 仅作版本标识（不当 content_hash）。
任一必要证据缺失/不一致 → 进入 block（BLOCKED）；时间序违反 → reject。输入快照与标签快照可哈希不同但各自有效。
"""
from __future__ import annotations

import pytest

import app.prediction.config as pconfig
from app.prediction import phase1_store as ps
from app.prediction.oos_evaluation import validator


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    try:
        ps._inited[0] = False
    except Exception:
        pass
    ps.init_phase1_tables()
    yield


def _pred_cut():
    ok, dt = validator._strict_ts("2026-06-01T15:00:00+08:00")
    return dt


def _snap(snapshot_id="ds1", content_hash="pdv1", symbol="600000", source="eastmoney",
          adjust_factor_version="qfq_v1"):
    ps.save_data_snapshot_metadata(symbol, source, "qfq", "2026-01-01", "fp-" + snapshot_id,
        content_hash=content_hash, snapshot_id=snapshot_id,
        source_version="sv1", adjust_method="qfq", adjust_factor_version=adjust_factor_version)


def _vendor(content_hash="pdv1", provider="eastmoney", dataset="ohlcv", symbol="600000",
            vintage="vint1", adjust="qfq_v1", verified="verified", evidence_id="vv1"):
    ps.save_vendor_vintage_evidence({
        "evidence_id": evidence_id, "provider": provider, "dataset": dataset, "symbol": symbol,
        "data_vintage_id": vintage, "vendor_published_at": "2026-06-02T15:00:00+08:00",
        "content_hash": content_hash, "source": provider, "adjust_method": "qfq",
        "adjust_factor_version": adjust, "schema_version": "v1",
        "verification_status": verified, "verified_at": "2026-06-02T15:00:00+08:00"})


def _label(**over):
    d = {"symbol": "600000", "snapshot_id": "ds1", "content_hash": "pdv1",
         "price_data_version": "pdv1", "provider": "eastmoney", "dataset": "ohlcv",
         "data_vintage_id": "vint1", "vendor_evidence_id": "vv1", "adjustment_version": "qfq_v1",
         "label_observed_at": "2026-06-02T15:05:00+08:00",
         "label_available_at": "2026-06-02T15:00:00+08:00",
         "label_availability_source": "vendor_published_at"}
    d.update(over)
    return d


def _event(**over):
    d = {"symbol": "600000", "input_data_snapshot_id": "ds1"}
    d.update(over)
    return d


def _verify(label, event=None):
    return validator._verify_label_evidence_formal(label, event or _event(), _pred_cut(), True)


def _has(block, key):
    return any(key in b for b in block)


def test_happy_no_block(env):
    _snap(); _vendor()
    block, reject = _verify(_label())
    assert block == [] and reject == [], (block, reject)


def test_snapshot_id_missing(env):
    _snap(); _vendor()
    block, _ = _verify(_label(snapshot_id=""))
    assert _has(block, "label_snapshot_id_missing")


def test_snapshot_record_missing(env):
    _vendor()  # 只建 vendor，不建快照
    block, _ = _verify(_label(snapshot_id="no-such-snap"))
    assert _has(block, "label_snapshot_missing")


def test_snapshot_content_hash_missing(env):
    _snap(content_hash=""); _vendor(content_hash="pdv1")
    block, _ = _verify(_label())
    assert _has(block, "label_snapshot_content_hash_missing")


def test_label_content_hash_vs_snapshot_mismatch(env):
    _snap(content_hash="pdv1"); _vendor(content_hash="pdv1")
    block, _ = _verify(_label(content_hash="DIFFERENT"))
    assert _has(block, "label_content_hash_vs_snapshot_mismatch")


def test_vendor_evidence_missing(env):
    _snap(content_hash="pdv1")  # 不建 vendor
    block, _ = _verify(_label())
    assert _has(block, "vendor_evidence_db_missing")


def test_vendor_not_verified(env):
    _snap(content_hash="pdv1"); _vendor(content_hash="pdv1", verified="pending")
    block, _ = _verify(_label())
    assert _has(block, "vendor_evidence_not_verified")


def test_vendor_hash_mismatch(env):
    _snap(content_hash="pdv1"); _vendor(content_hash="OTHERHASH")
    block, _ = _verify(_label())
    assert _has(block, "vendor_evidence_content_hash_vs_label_snapshot_mismatch")


def test_provider_mismatch(env):
    _snap(source="eastmoney"); _vendor(provider="eastmoney")
    block, _ = _verify(_label(provider="sina"))
    assert _has(block, "provider")


def test_data_vintage_mismatch_blocked(env):
    _snap(content_hash="pdv1"); _vendor(content_hash="pdv1", vintage="vint1")
    block, _ = _verify(_label(data_vintage_id="vint_other"))
    assert block  # 找不到对应 vendor 证据 / vintage 不一致 → BLOCKED


def test_adjustment_mismatch(env):
    _snap(adjust_factor_version="qfq_v1"); _vendor(adjust="qfq_v1")
    block, _ = _verify(_label(adjustment_version="qfq_v2"))
    assert _has(block, "label_snapshot_adjustment_version_mismatch")


def test_input_vs_label_snapshot_hash_different_but_each_valid(env):
    # 输入快照(dsInput, hash=inHash) 与 标签快照(ds1, hash=pdv1) 不同对象，哈希不必相等，各自有效即通过
    _snap(snapshot_id="dsInput", content_hash="inHash"); _snap(snapshot_id="ds1", content_hash="pdv1")
    _vendor(content_hash="pdv1")
    block, reject = _verify(_label(), _event(input_data_snapshot_id="dsInput"))
    assert block == [] and reject == [], (block, reject)


def test_time_violation_rejected(env):
    _snap(); _vendor()
    block, reject = _verify(_label(label_observed_at="2026-05-01T15:05:00+08:00"))  # 早于 pred_cut
    assert any("label_observed" in r for r in reject)
