"""回归测试：市场仪表盘数据准确性修复。

覆盖两个已修复的缺陷：

1) ``em_client.spot()`` 曾把 push2 clist 的「首批 100 行」当作全市场快照
   （push2 即使 pz 设很大，单页也最多返回 100 行，且默认按 pct_chg 降序，只有涨幅榜前 100 只），
   导致市场仪表盘「上涨/下跌/涨跌停家数」只统计涨幅榜前 100 只，出现「100 只全上涨、0 只下跌」。
   修复后：当 push2 返回被截断（total > 返回行数）时，应回退到 Sina 全市场快照。

2) ``services.market_overview()`` 曾用固定 ±9.8% 判定涨跌停，对创业板/科创板(±20%)、
   北交所(±30%)、ST(±5%) 判定错误。修复后：应按板块 + 是否 ST 判定。
"""
import pandas as pd

from app import em_client, services


class _FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _mk_sina_df(n=300):
    rows = []
    for i in range(n):
        rows.append({
            "code": "%06d" % (600000 + i), "name": "股%d" % i,
            "price": 10.0, "pct_chg": float((i % 41) - 20),  # -20..20
            "change": 0.0, "volume": 0.0, "amount": 0.0, "amplitude": None,
            "turnover": 1.0, "pe": 10.0, "vol_ratio": None, "high": 10.0,
            "low": 10.0, "open": 10.0, "pre_close": 10.0, "total_mv": 0.0,
            "circ_mv": 0.0, "pb": 1.0, "main_net_inflow": None,
            "industry": None, "market": None,
        })
    return pd.DataFrame(rows)


def test_spot_falls_back_to_sina_when_push2_truncated(monkeypatch):
    """push2 声称 total=5000 但只返回 100 行时，spot() 必须回退到 Sina 全市场(300 行)。"""
    diff = [{"f12": "%06d" % (600000 + i), "f14": "股%d" % i, "f2": 10.0,
             "f3": 20.0 - i * 0.01, "f6": 0.0, "f8": 1.0} for i in range(100)]
    payload = {"data": {"total": 5000, "diff": diff}}
    monkeypatch.setattr(em_client, "_throttle", lambda: None)
    monkeypatch.setattr(em_client._session, "get", lambda *a, **k: _FakeResp(payload))
    full = _mk_sina_df(300)
    monkeypatch.setattr(em_client, "_sina_spot", lambda: full)

    df = em_client.spot()
    assert len(df) == 300, "应回退到 Sina 全市场快照(300)，而不是被截断的 100 行"
    assert df["code"].nunique() == 300


def test_spot_uses_push2_when_complete(monkeypatch):
    """total 与返回行数一致时，应直接用 push2（不触发 Sina 回退）。"""
    diff = [{"f12": "600000", "f14": "浦发银行", "f2": 10.0, "f3": 1.5, "f6": 100.0, "f8": 2.0},
            {"f12": "600001", "f14": "股B", "f2": 5.0, "f3": -1.0, "f6": 50.0, "f8": 1.0}]
    payload = {"data": {"total": 2, "diff": diff}}
    monkeypatch.setattr(em_client, "_throttle", lambda: None)
    monkeypatch.setattr(em_client._session, "get", lambda *a, **k: _FakeResp(payload))
    called = {"sina": False}
    monkeypatch.setattr(em_client, "_sina_spot",
                        lambda: called.__setitem__("sina", True) or _mk_sina_df(5))

    df = em_client.spot()
    assert len(df) == 2
    assert called["sina"] is False, "覆盖全市场时不应触发 Sina 回退"


def _mk_spot(pairs):
    base = dict(price=10.0, amount=0.0, turnover=1.0)
    return pd.DataFrame([dict(base, code=c, name=n, pct_chg=p) for c, n, p in pairs])


def test_market_overview_board_aware_limits(monkeypatch):
    pairs = [
        ("600001", "主板涨10", 10.0),   # 主板 10% -> 涨停
        ("600003", "主板跌10", -10.0),  # 主板 -> 跌停
        ("300001", "创业涨10", 10.0),   # 创业板 20% -> 非涨停
        ("300002", "创业涨20", 20.0),   # 创业板 -> 涨停
        ("688001", "科创涨20", 20.0),   # 科创板 -> 涨停
        ("830001", "北交涨30", 30.0),   # 北交所 30% -> 涨停
        ("600009", "ST某某", 5.0),      # 主板 ST 5% -> 涨停
        ("600010", "普通跌5", -5.0),    # 主板 10% -> 非跌停
        ("000001", "平安银行", 3.0),    # 主板上涨
        ("000002", "横盘股", 0.0),      # 平盘
    ]
    df = _mk_spot(pairs)
    monkeypatch.setattr(services, "get_spot", lambda *a, **k: df)

    ov = services.market_overview()
    assert ov["count"] == 10
    assert ov["up"] == 7
    assert ov["down"] == 2
    assert ov["flat"] == 1
    assert ov["up"] + ov["down"] + ov["flat"] == ov["count"]
    # 涨跌停按板块判定：主板10% + 创业板20% + 科创板20% + 北交所30% + 主板ST5% = 5 涨停，1 跌停
    assert ov["limit_up"] == 5, "涨停应为 5（主板/双创/北交/ST 各命中），实际=%s" % ov["limit_up"]
    assert ov["limit_down"] == 1
