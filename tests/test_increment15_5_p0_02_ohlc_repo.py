"""增量15.5 · P0-02 OHLC 证据仓库补充加固（真实 SQLite 集成测试）。

覆盖 15.4 复审新增要求：
- data_asof 缺失 → BLOCKED（不得仅凭系统当前日期判断未来数据）；
- Vendor 与 Snapshot 的 adjustment_factor_version 直接比较（即使 Label 的 adjustment_version 缺失）；
- Provider / Dataset 缺失 → BLOCKED；
- 日期序列无重复；价格合理（high>=low、open/close 落在 high-low 区间）；
- 正常行情快照通过。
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


def _mk_df(rows=None, data_asof="2026-06-05"):
    df = pd.DataFrame(rows if rows is not None else _rows())
    df.attrs = {"source": "eastmoney", "adjust": "qfq", "adjust_factor_version": "qfq_v1",
                "data_asof": data_asof}
    return df


def _save(df, data_asof_override=None, symbol="600000"):
    fields = dv.data_snapshot_fields(df)
    sid = ps.save_data_snapshot_metadata(
        symbol, fields["source"], fields["adjust"],
        data_asof_override if data_asof_override is not None else fields["data_asof"],
        "fp-" + fields["content_hash"][:8],
        content_hash=fields["content_hash"], row_count=fields["row_count"],
        date_min=fields["date_min"], date_max=fields["date_max"],
        schema_version=fields["schema_version"], fetched_at=fields["fetched_at"],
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


def test_happy_snapshot_passes(env):
    sid, ch = _save(_mk_df())
    _save_vendor(ch)
    res = _load(_label(sid, ch))
    assert res["ok"] is True, res["block_reasons"]
    assert len(res["bars"]) == 5


def test_data_asof_missing_blocked(env):
    sid, ch = _save(_mk_df(), data_asof_override="")   # 元数据 data_asof 置空
    _save_vendor(ch)
    res = _load(_label(sid, ch))
    assert res["ok"] is False
    assert _has(res, "ohlc_data_asof_missing")


def test_snapshot_vs_vendor_adjustment_mismatch_blocked(env):
    # 快照 adjustment_factor_version=qfq_v1，vendor=qfq_v2；label 也填 qfq_v2 避免只命中 label 侧
    sid, ch = _save(_mk_df())
    _save_vendor(ch, adjust="qfq_v2")
    res = _load(_label(sid, ch, adjustment_version="qfq_v2"))
    assert res["ok"] is False
    assert _has(res, "ohlc_snapshot_vs_vendor_adjustment_mismatch")


def test_label_adjustment_missing_but_vendor_snapshot_mismatch_blocked(env):
    # Label 未提供 adjustment_version，但 Vendor(qfq_v2) 与 Snapshot(qfq_v1) 不一致 → 仍必须 BLOCKED
    sid, ch = _save(_mk_df())
    _save_vendor(ch, adjust="qfq_v2")
    res = _load(_label(sid, ch, adjustment_version=None))
    assert res["ok"] is False
    assert _has(res, "ohlc_snapshot_vs_vendor_adjustment_mismatch")


def test_provider_dataset_missing_blocked(env):
    sid, ch = _save(_mk_df())
    _save_vendor(ch)
    # label 缺 provider/dataset → 无法定位 vendor 证据 → BLOCKED
    res = _load(_label(sid, ch, provider="", dataset=""))
    assert res["ok"] is False
    assert _has(res, "vendor_evidence")


def test_duplicate_dates_blocked(env):
    rows = _rows() + [_rows()[0]]   # 重复 2026-06-01
    sid, ch = _save(_mk_df(rows))
    _save_vendor(ch)
    res = _load(_label(sid, ch))
    assert res["ok"] is False
    assert _has(res, "ohlc_duplicate_dates")


def test_high_lt_low_blocked(env):
    rows = _rows()
    rows[2] = {"date": "2026-06-03", "open": 100, "high": 95, "low": 99, "close": 97, "volume": 1000}
    sid, ch = _save(_mk_df(rows))
    _save_vendor(ch)
    res = _load(_label(sid, ch))
    assert res["ok"] is False
    assert _has(res, "ohlc_price_invalid")


def test_open_close_out_of_range_blocked(env):
    rows = _rows()
    rows[2] = {"date": "2026-06-03", "open": 100, "high": 101, "low": 99, "close": 105, "volume": 1000}
    sid, ch = _save(_mk_df(rows))
    _save_vendor(ch)
    res = _load(_label(sid, ch))
    assert res["ok"] is False
    assert _has(res, "ohlc_price_invalid")
