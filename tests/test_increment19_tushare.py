"""Increment 19 — Tushare 补充源适配器 离线单元测试（MOCK 模拟，不依赖真实网络/token）。

⚠️ 全部为 mock 模拟测试；真实 token 能力/公司行为补缺证明见验收演示（docs/increment19 或运行记录），
   mock 不代表真实行情或真实 token 权限。
"""
import pandas as pd
import pytest

from app.prediction.research import tushare_source as T

@pytest.fixture(autouse=True)
def _hermetic_token(monkeypatch):
    """测试全程隔离真实 .env/token：默认 dummy token，避免依赖本机 .env（CI 无 .env 时会报错）。"""
    monkeypatch.setattr(T, "get_token", lambda: "dummy-token")



class FakePro:
    def __init__(self, fail_times=0):
        self.fail_times = fail_times
        self.calls = []

    def daily(self, ts_code, start_date, end_date):
        self.calls.append(("daily", ts_code, start_date, end_date))
        return pd.DataFrame({
            "ts_code": [ts_code, ts_code], "trade_date": ["20240102", "20240103"],
            "open": [10.0, 11.0], "high": [10.2, 11.2], "low": [9.8, 10.8],
            "close": [10.0, 11.0], "pre_close": [9.9, 10.0], "change": [0.1, 1.0],
            "pct_chg": [1.0, 10.0], "vol": [100.0, 110.0], "amount": [1000.0, 1100.0]})

    def adj_factor(self, ts_code, start_date, end_date):
        return pd.DataFrame({"ts_code": [ts_code, ts_code], "trade_date": ["20240102", "20240103"],
                             "adj_factor": [1.0, 1.5]})

    def dividend(self, ts_code):
        return pd.DataFrame({"ts_code": [ts_code, ts_code],
                             "end_date": ["20191231", "20231231"],
                             "ex_date": ["20200611", "20240619"],
                             "cash_div": [0.30, 0.40], "stk_div": [0.0, 0.0]})

    def stock_basic(self, **kw):
        return pd.DataFrame({"ts_code": ["600000.SH"], "symbol": ["600000"], "name": ["浦发"],
                             "list_date": ["19991110"]})

    def trade_cal(self, **kw):
        return pd.DataFrame({"exchange": ["SSE"], "cal_date": ["20240102"], "is_open": [1]})


class FakeTS:
    def __init__(self, pro):
        self._pro = pro
        self.token = None

    def set_token(self, t):
        self.token = t

    def pro_api(self):
        return self._pro


@pytest.fixture
def fake(monkeypatch):
    def make(fail_times=0):
        pro = FakePro(fail_times)
        ts = FakeTS(pro)
        monkeypatch.setattr(T, "_import_tushare", lambda: ts)
        monkeypatch.setattr(T, "get_token", lambda: "fake-token")
        return pro
    return make


def test_code_mapping():
    assert T.code_to_ts("600000") == "600000.SH"
    assert T.code_to_ts("000001") == "000001.SZ"
    assert T.code_to_ts("300750") == "300750.SZ"
    assert T.code_to_ts("688981") == "688981.SH"
    assert T.code_to_ts("830799") == "830799.BJ"
    assert T.code_to_ts("600000.SH") == "600000.SH"
    with pytest.raises(ValueError):
        T.code_to_ts("abc")


def test_fetch_daily(fake):
    fake()
    df = T.fetch_daily("600000", "2024-01-01", "2024-02-01")
    assert df.attrs["source"] == "tushare" and len(df) == 2 and "close" in df.columns
    assert str(df["date"].iloc[0].date()) == "2024-01-02"


def test_fetch_adj_factor(fake):
    fake()
    df = T.fetch_adj_factor("600000", "20240101", "20240201")
    assert len(df) == 2 and "adj_factor" in df.columns and float(df["adj_factor"].iloc[1]) == 1.5


def test_fetch_dividend_and_ex_dates(fake):
    fake()
    df = T.fetch_dividend("600000")
    assert len(df) == 2 and "ex_date" in df.columns
    assert T.dividend_ex_dates(df) == {"20200611", "20240619"}


def test_no_token_raises(monkeypatch):
    monkeypatch.setattr(T, "_import_tushare", lambda: FakeTS(FakePro()))
    monkeypatch.setattr(T, "get_token", lambda: None)
    with pytest.raises(T.TushareAuthError):
        T.fetch_daily("600000", "20240101", "20240201")


def test_unavailable_raises(monkeypatch):
    def boom():
        raise T.TushareUnavailable("no pkg")
    monkeypatch.setattr(T, "_import_tushare", boom)
    with pytest.raises(T.TushareUnavailable):
        T.fetch_dividend("600000")


def test_verify_corp_via_tushare_covered(fake):
    fake()
    af = pd.DataFrame({"dividOperateDate": pd.to_datetime(["2020-06-11", "2024-06-19"])})
    div = T.fetch_dividend("600000")
    res = T.verify_corp_via_tushare(af, div, window=("2019-01-01", "2026-12-31"))
    assert res["status"] == "VERIFIED" and not res["uncovered"]


def test_verify_corp_via_tushare_uncovered(fake):
    fake()
    # 2022-12-27 为特别分红，mock 的 dividend 不含 -> 未覆盖
    af = pd.DataFrame({"dividOperateDate": pd.to_datetime(["2020-06-11", "2022-12-27"])})
    div = T.fetch_dividend("600000")
    res = T.verify_corp_via_tushare(af, div, window=("2019-01-01", "2026-12-31"))
    assert res["status"] == "UNVERIFIED" and "2022-12-27" in res["uncovered"]


def test_retry_then_success(monkeypatch):
    pro = FakePro()
    ts = FakeTS(pro)
    orig = pro.daily
    state = {"n": 0}

    def flaky(ts_code, start_date, end_date):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("抱歉，您访问接口频率超限(1次/分钟)")
        return orig(ts_code, start_date, end_date)

    pro.daily = flaky
    monkeypatch.setattr(T, "_import_tushare", lambda: ts)
    monkeypatch.setattr(T, "get_token", lambda: "t")
    monkeypatch.setattr(T.time, "sleep", lambda *a: None)  # 加速重试
    df = T.fetch_daily("600000", "20240101", "20240201")
    assert len(df) == 2


def test_is_available(fake):
    fake()
    ok, msg = T.is_available()
    assert ok is True and msg == "ok"


def test_verify_window_excludes_outside_events(fake):
    fake()
    af = pd.DataFrame({"dividOperateDate": pd.to_datetime(["2018-07-12", "2020-06-11"])})
    div = T.fetch_dividend("600000")
    # 窗口 2019 起：2018-07-12 应被排除，仅 2020-06-11 校验 -> VERIFIED
    res = T.verify_corp_via_tushare(af, div, window=("2019-01-01", "2026-12-31"))
    assert res["af_window"] == 1 and res["status"] == "VERIFIED"
