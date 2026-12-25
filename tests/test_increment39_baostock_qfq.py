"""增量39 回归测试：baostock 前复权(qfq) 真实 K线数据源接线（离线 mock，不联网）。

覆盖：
- _baostock_kline_qfq 归一化（列、volume 股->手、attrs source=baostock/adjust=qfq/trusted_qfq）。
- _baostock_enabled 开关（BAOSTOCK_ENABLED / pytest 保护）。
- kline() 在启用 baostock 且东财失败时返回 baostock 数据。
- data_adapter 严格门禁接受 baostock qfq（ok=True），仍拒绝未复权 sina（ok=False）。
"""
import os
import datetime as dt

os.environ.setdefault("PREDICTION_ENABLED", "1")

import pandas as pd
import pytest

from app import em_client as em


def _fake_baostock_df(n=30):
    rows = []
    base = 10.0
    for i in range(n):
        d = "2026-11-%02d" % ((i % 28) + 1)
        o = base + i * 0.01
        c = o + 0.05
        h = c + 0.03
        l = o - 0.02
        rows.append({"date": d, "open": o, "high": h, "low": l, "close": c,
                     "volume": (10000 + i) * 100, "amount": c * 100000,
                     "pctChg": 1.0, "tradestatus": 1, "code": "600000"})
    return pd.DataFrame(rows)


def test_baostock_adapter_normalizes(monkeypatch):
    import app.prediction.research.baostock_source as bs
    monkeypatch.setattr(bs, "fetch_kline", lambda code, start, end, adj: _fake_baostock_df(30))
    df = em._baostock_kline_qfq("600000")
    assert df is not None and len(df) == 30
    for c in ["date", "open", "close", "high", "low", "volume", "amount",
              "amplitude", "pct_chg", "change", "turnover", "code", "name"]:
        assert c in df.columns
    # volume 股 -> 手
    assert abs(df["volume"].iloc[0] - (10000 * 100) / 100.0) < 1e-6
    a = df.attrs
    assert a.get("source") == "baostock" and a.get("adjust") == "qfq"
    assert a.get("trusted_qfq") is True and a.get("is_fallback") is False


def test_baostock_enabled_flag(monkeypatch):
    """Baostock 是可选依赖：三种状态必须确定性可测，绝不依赖 Runner 是否恰好安装 baostock。

    1) BAOSTOCK_ENABLED=0（禁用）        → 一律 False（与是否安装无关）
    2) BAOSTOCK_ENABLED=1 且未安装 baostock → False（import 抛 ImportError）
    3) BAOSTOCK_ENABLED=1 且 baostock 可导入 → True
    """
    import sys
    import types
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    # 1) 显式禁用 → False
    monkeypatch.setenv("BAOSTOCK_ENABLED", "0")
    assert em._baostock_enabled() is False
    # 2) 启用但未安装：sys.modules 置 None 使 `import baostock` 抛 ImportError → False
    monkeypatch.setenv("BAOSTOCK_ENABLED", "1")
    monkeypatch.setitem(sys.modules, "baostock", None)
    assert em._baostock_enabled() is False
    # 3) 启用且可导入：用桩模块，避免真实安装/网络依赖 → True
    monkeypatch.setitem(sys.modules, "baostock", types.ModuleType("baostock"))
    assert em._baostock_enabled() is True


def test_kline_uses_baostock_when_enabled(monkeypatch):
    monkeypatch.setattr(em, "_throttle", lambda: None)
    monkeypatch.setattr(em._session, "get",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("eastmoney blocked")))
    monkeypatch.setattr(em, "_baostock_enabled", lambda: True)
    sentinel = _fake_baostock_df(30)
    sentinel.attrs["source"] = "baostock"
    sentinel.attrs["adjust"] = "qfq"
    monkeypatch.setattr(em, "_baostock_kline_qfq", lambda code, datalen=1600: sentinel)
    out = em.kline("600000", period="daily", adjust="qfq")
    assert out is sentinel


def _mk_kline_df(n, source, adjust, is_fallback):
    today = dt.date(2026, 12, 24)
    start = today - dt.timedelta(days=n - 1)
    rows = []
    for i in range(n):
        d = (start + dt.timedelta(days=i)).strftime("%Y-%m-%d")
        p = 10.0 + i * 0.01
        rows.append({"date": d, "open": p, "high": p + 0.1, "low": p - 0.1,
                     "close": p + 0.02, "volume": 1000, "amount": 1e6})
    df = pd.DataFrame(rows)
    df.attrs.update({"source": source, "adjust": adjust, "is_fallback": is_fallback,
                     "data_asof": rows[-1]["date"]})
    return df


def test_data_adapter_accepts_baostock_qfq(monkeypatch):
    from app.prediction import data_adapter
    import app.services as services
    df = _mk_kline_df(300, "baostock", "qfq", False)
    monkeypatch.setattr(services, "get_kline", lambda *a, **k: df)
    _df, q = data_adapter.load_history("600000", days=300)
    assert q.ok is True
    assert q.source == "baostock" and q.adjust == "qfq"
    assert not any("白名单" in x for x in q.issues)


def test_data_adapter_rejects_unadjusted_sina(monkeypatch):
    from app.prediction import data_adapter
    import app.services as services
    df = _mk_kline_df(300, "sina", "none", True)
    monkeypatch.setattr(services, "get_kline", lambda *a, **k: df)
    _df, q = data_adapter.load_history("600000", days=300)
    assert q.ok is False
    assert any("白名单" in x or "非前复权" in x for x in q.issues)
