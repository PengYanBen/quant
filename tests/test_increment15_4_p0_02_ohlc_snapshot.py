"""增量15.4 · P0-02 正式 OHLC 快照证据仓库 —— 真实 SQLite 集成测试（非纯 Mock）。

真实创建 data_snapshot_metadata（含 content_json + content_hash）+ vendor_vintage_evidence + label，
验证 load_verified_ohlc_for_label 的通过/失败分支：内容哈希篡改、provider/vintage/adjustment/symbol 不一致、
未来数据、缺快照、缺 vendor 证据。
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


def _df(extra_date=None):
    dates = ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05"]
    if extra_date:
        dates = dates + [extra_date]
    n = len(dates)
    df = pd.DataFrame({
        "date": dates,
        "open": [100 + i for i in range(n)],
        "high": [101 + i for i in range(n)],
        "low": [99 + i for i in range(n)],
        "close": [100.5 + i for i in range(n)],
        "volume": [1000 + i for i in range(n)],
    })
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "adjust_factor_version": "qfq_v1",
                "data_asof": dates[-1]}
    return df


def _save_snapshot(symbol="600000", df=None, override_hash=None, data_asof=None):
    df = df if df is not None else _df()
    fields = dv.data_snapshot_fields(df)
    ch = override_hash if override_hash is not None else fields["content_hash"]
    sid = ps.save_data_snapshot_metadata(
        symbol, fields["source"], fields["adjust"], data_asof or fields["data_asof"], "fp-" + ch[:8],
        content_hash=ch, row_count=fields["row_count"], date_min=fields["date_min"],
        date_max=fields["date_max"], schema_version=fields["schema_version"],
        fetched_at=fields["fetched_at"], content_json=fields["content_json"],
        source_version=fields["source_version"], adjust_method=fields["adjust_method"],
        adjust_factor_version=fields["adjust_factor_version"])
    return sid, fields["content_hash"]


def _save_vendor(content_hash, provider="eastmoney", dataset="ohlcv", symbol="600000",
                 vintage="vint1", adjust="qfq_v1", verified="verified"):
    return ps.save_vendor_vintage_evidence({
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


def _build_happy(**label_over):
    sid, ch = _save_snapshot()
    _save_vendor(ch)
    return _label(sid, ch, **label_over)


def test_happy_path_verified_ohlc(env):
    label = _build_happy()
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is True, res["block_reasons"]
    assert len(res["bars"]) == 5
    b = res["bars"][0]
    for k in ("date", "open", "high", "low", "close", "snapshot_id", "content_hash",
              "provider", "dataset", "data_vintage_id", "adjustment_version", "price_data_version", "evidence_id"):
        assert k in b
    assert res["evidence"]["snapshot_id"] == label["snapshot_id"]


def test_content_hash_tamper_blocked(env):
    # 存储的 content_hash 与真实内容不符 -> 重算不一致 -> BLOCKED
    sid, real_hash = _save_snapshot(override_hash="0" * 64)
    _save_vendor("0" * 64)
    label = _label(sid, "0" * 64)
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert any("ohlc_content_hash_mismatch" in r for r in res["block_reasons"])


def test_missing_snapshot_blocked(env):
    label = _label("no-such-snapshot", "x")
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert any("ohlc_snapshot_missing" in r for r in res["block_reasons"])


def test_missing_snapshot_id_blocked(env):
    label = _label("", "x")
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert "label_snapshot_id_missing" in res["block_reasons"]


def test_provider_mismatch_blocked(env):
    sid, ch = _save_snapshot()
    _save_vendor(ch, provider="eastmoney")
    label = _label(sid, ch, provider="sina")   # label provider 与快照/vendor 不一致
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert any("provider" in r for r in res["block_reasons"])


def test_data_vintage_mismatch_blocked(env):
    sid, ch = _save_snapshot()
    _save_vendor(ch, vintage="vint1")
    label = _label(sid, ch, data_vintage_id="vint_other")  # 找不到对应 vendor 证据
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert any("vendor_evidence" in r or "vintage" in r for r in res["block_reasons"])


def test_adjustment_mismatch_blocked(env):
    sid, ch = _save_snapshot()
    _save_vendor(ch, adjust="qfq_v1")
    label = _label(sid, ch, adjustment_version="qfq_v2")  # 与快照/vendor 复权版本不符
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert any("adjustment" in r for r in res["block_reasons"])


def test_symbol_mismatch_blocked(env):
    sid, ch = _save_snapshot(symbol="600000")
    _save_vendor(ch)
    label = _label(sid, ch, symbol="000001")   # label symbol 与快照 symbol 不符
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "000001"})
    assert res["ok"] is False
    assert any("symbol" in r for r in res["block_reasons"])


def test_future_data_blocked(env):
    # 快照 data_asof=2026-06-05，但内容含 2026-06-09(未来) 行 -> 未来数据泄漏
    df = _df(extra_date="2026-06-09")
    fields = dv.data_snapshot_fields(df)
    sid = ps.save_data_snapshot_metadata(
        "600000", fields["source"], fields["adjust"], "2026-06-05", "fp-x",
        content_hash=fields["content_hash"], row_count=fields["row_count"],
        date_min=fields["date_min"], date_max=fields["date_max"],
        schema_version=fields["schema_version"], fetched_at=fields["fetched_at"],
        content_json=fields["content_json"], source_version=fields["source_version"],
        adjust_method=fields["adjust_method"], adjust_factor_version=fields["adjust_factor_version"])
    _save_vendor(fields["content_hash"])
    label = _label(sid, fields["content_hash"])
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert any("future_data_leak" in r for r in res["block_reasons"])


def test_vendor_evidence_not_verified_blocked(env):
    sid, ch = _save_snapshot()
    _save_vendor(ch, verified="pending")
    label = _label(sid, ch)
    res = orep.load_verified_ohlc_for_label(label, {"symbol": "600000"})
    assert res["ok"] is False
    assert any("not_verified" in r for r in res["block_reasons"])
