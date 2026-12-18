"""增量15.5 · P0-05 标签快照 fail-closed 补充（真实 SQLite 单元测试）。

覆盖 15.4 复审缺陷：
- Label content_hash 必须存在（缺失 / 空字符串一律 BLOCKED，不得因一方为空跳过比较）；
- Snapshot content_hash 必须存在；Snapshot 内容(哈希)变化 → 与 label 记录不一致必须 BLOCKED；
- Label content_hash 必须与 Snapshot content_hash 完全一致；
- price_data_version 仅是数据版本标识(≠content_hash)：二者不同不应误判为哈希错误；
- 输入快照与标签快照是不同对象，哈希可不同，各自证据有效即通过。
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


def test_label_content_hash_missing(env):
    _snap(); _vendor()
    block, _ = _verify(_label(content_hash=None))
    assert _has(block, "label_content_hash_missing")


def test_label_content_hash_empty_string(env):
    _snap(); _vendor()
    block, _ = _verify(_label(content_hash=""))
    assert _has(block, "label_content_hash_missing")


def test_snapshot_content_hash_missing(env):
    _snap(content_hash=""); _vendor()
    block, _ = _verify(_label())
    assert _has(block, "label_snapshot_content_hash_missing")


def test_snapshot_content_modified_blocks(env):
    # 快照内容被篡改：快照 content_hash 与 label 记录的 content_hash 不一致
    _snap(content_hash="MODIFIED"); _vendor(content_hash="MODIFIED")
    block, _ = _verify(_label(content_hash="pdv1"))
    assert _has(block, "label_content_hash_vs_snapshot_mismatch")


def test_price_data_version_differs_from_content_hash_not_hash_error(env):
    # price_data_version 与 content_hash 不同，但其余证据完全一致 → 不得因此误判哈希错误
    _snap(content_hash="pdv1"); _vendor(content_hash="pdv1")
    block, reject = _verify(_label(price_data_version="VERSION_DIFFERENT"))
    assert block == [] and reject == [], block
    assert not any("price_data_version" in b for b in block)


def test_input_and_label_snapshot_different_but_valid(env):
    _snap(snapshot_id="dsInput", content_hash="inHash"); _snap(snapshot_id="ds1", content_hash="pdv1")
    _vendor(content_hash="pdv1")
    block, reject = _verify(_label(content_hash="pdv1"), _event(input_data_snapshot_id="dsInput"))
    assert block == [] and reject == [], (block, reject)
