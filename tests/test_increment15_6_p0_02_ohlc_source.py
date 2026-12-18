"""增量15.6 · P0-02 OHLC Snapshot 来源字段完整性 —— 真实 SQLite 集成测试。

修复：当 Snapshot 自身 source 为空时，旧代码 `if label_provider and snap_provider and ...` 会跳过 Provider 比较。
现要求 Snapshot source / Label provider / Label dataset / Data Vintage / Adjustment Version / Vendor Provider/Dataset
都必须存在，且 Snapshot Provider、Label Provider 必须与 Vendor Provider 完全一致；缺失任一 → BLOCKED。
覆盖负向 + 正向。
"""
from __future__ import annotations

import pytest
import pandas as pd

import app.prediction.config as pconfig
from app.prediction import phase1_store as ps
from app.prediction import data_versioning as dv
from app.prediction.decision import ohlc_repository as orep


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", str(tmp_path / "pred.db"))
    try:
        ps._inited[0] = False
    except Exception:
        pass
    ps.init_phase1_tables()
    yield


def _rows():
    return [{"date": "2026-06-0%d" % (i + 1), "open": 100 + i, "high": 101 + i,
             "low": 99 + i, "close": 100.5 + i, "volume": 1000 + i} for i in range(5)]


def _mk_df(source="eastmoney", adjust_factor_version="qfq_v1"):
    df = pd.DataFrame(_rows())
    df.attrs = {"source": source, "adjust": "qfq", "adjust_factor_version": adjust_factor_version,
                "data_asof": "2026-06-05"}
    return df


def _save(df, symbol="600000", source_override=None):
    fields = dv.data_snapshot_fields(df)
    src = source_override if source_override is not None else fields["source"]
    sid = ps.save_data_snapshot_metadata(
        symbol, src, fields["adjust"], fields["data_asof"], "fp-" + fields["content_hash"][:8],
        content_hash=fields["content_hash"], row_count=fields["row_count"], date_min=fields["date_min"],
        date_max=fields["date_max"], schema_version=fields["schema_version"], fetched_at=fields["fetched_at"],
        content_json=fields["content_json"], source_version=fields["source_version"],
        adjust_method=fields["adjust_method"], adjust_factor_version=fields["adjust_factor_version"])
    return sid, fields["content_hash"]


def _save_vendor(content_hash, provider="eastmoney", dataset="ohlcv", symbol="600000",
                 vintage="vint1", adjust="qfq_v1", verified="verified"):
    ps.save_vendor_vintage_evidence({
        "evidence_id": "vv1", "provider": provider, "dataset": dataset, "symbol": symbol,
        "data_vintage_id": vintage, "vendor_published_at": "2026-06-05T15:00:00+08:00",
        "content_hash": content_hash, "source": provider, "adjust_method": "qfq",
        "adjust_factor_version": adjust, "schema_version": "v1",
        "verification_status": verified, "verified_at": "2026-06-05T15:00:00+08:00"})


def _label(sid, content_hash, **over):
    d = {"symbol": "600000", "snapshot_id": sid, "provider": "eastmoney", "dataset": "ohlcv",
         "data_vintage_id": "vint1", "adjustment_version": "qfq_v1", "vendor_evidence_id": "vv1",
         "content_hash": content_hash, "price_data_version": "pdv1",
         "anchor_date": "2026-06-01", "target_date": "2026-06-05"}
    d.update(over)
    return d


def _load(label):
    return orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})


def _has(res, key):
    return any(key in r for r in res["block_reasons"])


def test_happy_passes(env):
    sid, ch = _save(_mk_df())
    _save_vendor(ch)
    res = _load(_label(sid, ch))
    assert res["ok"] is True, res["block_reasons"]


def test_snapshot_source_missing(env):
    sid, ch = _save(_mk_df(source=""), source_override="")
    _save_vendor(ch)
    res = _load(_label(sid, ch))
    assert res["ok"] is False
    assert _has(res, "ohlc_snapshot_source_missing")


def test_snapshot_provider_vs_vendor_mismatch(env):
    # 快照 source=sina，vendor/label provider=eastmoney → Snapshot Provider 与 Vendor 不一致
    sid, ch = _save(_mk_df(source="sina"), source_override="sina")
    _save_vendor(ch, provider="eastmoney")
    res = _load(_label(sid, ch, provider="eastmoney"))
    assert res["ok"] is False
    assert _has(res, "provider")


def test_label_dataset_missing(env):
    sid, ch = _save(_mk_df())
    _save_vendor(ch)
    res = _load(_label(sid, ch, dataset=""))
    assert res["ok"] is False
    assert _has(res, "label_dataset_missing")


def test_data_vintage_missing(env):
    sid, ch = _save(_mk_df())
    _save_vendor(ch)
    res = _load(_label(sid, ch, data_vintage_id=""))
    assert res["ok"] is False
    assert _has(res, "label_data_vintage_missing")


def test_snapshot_adjustment_missing(env):
    sid, ch = _save(_mk_df(adjust_factor_version=""))
    _save_vendor(ch, adjust="qfq_v1")
    res = _load(_label(sid, ch))
    assert res["ok"] is False
    assert _has(res, "ohlc_snapshot_adjustment_version_missing")


def test_vendor_provider_missing_defensive(env, monkeypatch):
    # Vendor Provider 缺失（防御性分支）：模拟取回 vendor 记录但 provider 为空
    sid, ch = _save(_mk_df())
    _save_vendor(ch)
    orig = ps.get_vendor_vintage_evidence

    def fake(*a, **k):
        r = orig(*a, **k)
        if r:
            r = dict(r)
            r["provider"] = ""
        return r
    monkeypatch.setattr(ps, "get_vendor_vintage_evidence", fake)
    res = _load(_label(sid, ch))
    assert res["ok"] is False
    assert _has(res, "ohlc_vendor_provider_missing")
