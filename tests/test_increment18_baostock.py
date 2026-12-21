"""Increment 18 — Baostock 适配器 / 校验 离线单元测试（MOCK 模拟，不依赖真实网络）。

⚠️ 本文件全部为 **mock 模拟测试**，用于验证代码逻辑与门禁，不代表真实行情验证。
   真实数据验收见 docs/increment18/baostock_acceptance_report.md（实际运行证据）。
"""
import numpy as np
import pandas as pd
import pytest

from app.prediction.research import baostock_source as B
from app.prediction.research import baostock_verify as V

HIST = ["date", "open", "high", "low", "close", "volume", "amount", "tradestatus", "pctChg"]


class _Obj:
    def __init__(self, ec="0", em="ok"):
        self.error_code = ec
        self.error_msg = em


class FakeERS:
    def __init__(self, fields, rows, ec="0", em=""):
        self.fields = fields
        self._rows = list(rows)
        self.error_code = ec
        self.error_msg = em
        self._i = -1

    def next(self):
        self._i += 1
        return self._i < len(self._rows)

    def get_row_data(self):
        return self._rows[self._i]


class FakeBS:
    """可注入的假 baostock 模块（用于离线测试）。"""
    def __init__(self, kline=None, af=None, div=None, cal=None, login_ok=True, raise_times=0):
        self.kline = kline or {}
        self.af = af or []
        self.div = div or []
        self.cal = cal or []
        self.login_ok = login_ok
        self.raise_times = raise_times
        self.calls = []
        self.logout_called = False

    def login(self):
        return _Obj("0" if self.login_ok else "10001", "ok" if self.login_ok else "auth failed")

    def logout(self):
        self.logout_called = True
        return _Obj()

    def query_history_k_data_plus(self, code, fields, start_date, end_date, frequency, adjustflag):
        self.calls.append(("kline", code, start_date, end_date, str(adjustflag)))
        if self.raise_times > 0:
            self.raise_times -= 1
            raise RuntimeError("socket boom (mock)")
        return FakeERS(fields.split(","), self.kline.get(str(adjustflag), []))

    def query_adjust_factor(self, code, start_date, end_date):
        self.calls.append(("af", code))
        return FakeERS(["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"], self.af)

    def query_dividend_data(self, code, year, yearType):
        self.calls.append(("div", code, str(year)))
        return FakeERS(B._DIV_COLS, self.div)

    def query_trade_dates(self, start_date, end_date):
        self.calls.append(("cal", start_date, end_date))
        return FakeERS(["calendar_date", "is_trading_day"], self.cal)


@pytest.fixture
def fake(monkeypatch):
    def make(**kw):
        fb = FakeBS(**kw)
        monkeypatch.setattr(B, "_import_baostock", lambda: fb)
        return fb
    return make


def _krows(closes, start="2024-01-02"):
    dates = pd.bdate_range(start, periods=len(closes))
    rows = []
    for d, c in zip(dates, closes):
        rows.append([d.strftime("%Y-%m-%d"), f"{c}", f"{c*1.01}", f"{c*0.99}", f"{c}", "1000000", "10000000", "1", "0.0"])
    return rows


# ---------------- 代码映射 ----------------
def test_code_mapping():
    assert B.code_to_bs("600000") == "sh.600000"
    assert B.code_to_bs("000001") == "sz.000001"
    assert B.code_to_bs("300750") == "sz.300750"
    assert B.code_to_bs("688981") == "sh.688981"
    assert B.code_to_bs("830799") == "bj.830799"
    assert B.code_to_bs("sh.600000") == "sh.600000"
    with pytest.raises(ValueError):
        B.code_to_bs("abc")


# ---------------- 三种复权模式映射 ----------------
def test_adjustflag_mapping(fake):
    fb = fake(kline={"2": _krows([10, 11]), "3": _krows([12, 13]), "1": _krows([100, 110])},
              cal=[["2024-01-02", "1"]])
    B.fetch_kline("600000", "2024-01-02", "2024-01-03", "qfq")
    B.fetch_kline("600000", "2024-01-02", "2024-01-03", "raw")
    B.fetch_kline("600000", "2024-01-02", "2024-01-03", "hfq")
    assert [c[4] for c in fb.calls if c[0] == "kline"] == ["2", "3", "1"]
    with pytest.raises(ValueError):
        B.fetch_kline("600000", "2024-01-02", "2024-01-03", "badmode")


# ---------------- 登录成功 + 退出资源清理 ----------------
def test_login_and_logout_cleanup(fake):
    fb = fake(kline={"2": _krows([10, 11])}, cal=[["2024-01-02", "1"]])
    df = B.fetch_kline("600000", "2024-01-02", "2024-01-03", "qfq")
    assert len(df) == 2 and df.attrs["source"] == "baostock"
    assert fb.logout_called is True  # 退出被调用（资源释放）


# ---------------- 登录失败不得伪成功 ----------------
def test_login_failure_raises(fake):
    fake(login_ok=False)
    with pytest.raises(B.BaostockLoginError):
        B.fetch_kline("600000", "2024-01-02", "2024-01-03", "qfq")


# ---------------- 空数据不当作有效历史 ----------------
def test_empty_data_marked_empty(fake):
    fake(kline={"2": []}, cal=[["2024-01-02", "1"]])
    df = B.fetch_kline("600000", "2024-01-02", "2024-01-03", "qfq")
    assert len(df) == 0 and df.attrs.get("empty") is True


# ---------------- 分页读取（多窗口） ----------------
def test_pagination_windows(fake):
    fb = fake(kline={"2": _krows([10, 11, 12])}, cal=[["2024-01-02", "1"]])
    B.fetch_kline("600000", "2024-01-01", "2024-12-31", "qfq", page_days=60)
    n_calls = len([c for c in fb.calls if c[0] == "kline"])
    assert n_calls > 1  # 分页：多个日期窗口


# ---------------- 请求异常重试后成功 ----------------
def test_retry_then_success(fake):
    fb = fake(kline={"2": _krows([10, 11])}, cal=[["2024-01-02", "1"]], raise_times=1)
    df = B.fetch_kline("600000", "2024-01-02", "2024-01-03", "qfq")
    assert len(df) == 2


# ---------------- 复权因子字段映射 ----------------
def test_adjust_factor_field_mapping(fake):
    fake(af=[["sh.600000", "2019-06-11", "0.731627", "9.779664", "9.779664"]])
    df = B.fetch_adjust_factor("600000", "2019-01-01", "2019-12-31")
    assert list(df.columns) == ["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"]
    assert float(df.iloc[0]["foreAdjustFactor"]) == pytest.approx(0.731627)
    assert float(df.iloc[0]["backAdjustFactor"]) == pytest.approx(9.779664)


# ---------------- 分红送转字段映射 + 跨年度列命名 ----------------
def test_dividend_field_mapping_and_range(fake):
    row = ["sh.600000", "", "2019-04-25", "2019-03-26", "2019-06-04", "2019-06-10", "2019-06-11",
           "2019-06-11", "", "0.35", "0.315", "0.0", "10派3.5元", "0.0"]
    fb = fake(div=[row])
    d1 = B.fetch_dividends("600000", "2019")
    assert "dividOperateDate" in d1.columns and d1.iloc[0]["dividOperateDate"] == "2019-06-11"
    d2 = B.fetch_dividends_range("600000", 2018, 2020)
    assert "dividOperateDate" in d2.columns and "_report_year" in d2.columns
    assert len(d2) == 3  # 3 年 * 1 行（mock 每年返回一行）


# ---------------- 复权关系：VERIFIED / UNVERIFIED ----------------
def _mk_rqh(cur, fore, back, n=20):
    dates = pd.bdate_range("2024-01-01", periods=n)
    raw = pd.DataFrame({"date": dates, "open": cur, "high": cur * 1.02, "low": cur * 0.98,
                        "close": cur, "volume": 1e6})
    qfq = raw.copy(); qfq["close"] = cur * fore
    hfq = raw.copy(); hfq["close"] = cur * back
    af = pd.DataFrame([{"dividOperateDate": pd.Timestamp("2020-01-01"),
                        "foreAdjustFactor": fore, "backAdjustFactor": back, "adjustFactor": back}])
    return raw, qfq, hfq, af


def test_adjust_relation_verified():
    raw, qfq, hfq, af = _mk_rqh(np.linspace(10, 12, 20), fore=0.8, back=5.0)
    res = V.verify_adjust_relation(raw, qfq, hfq, af)
    assert res["status"] == V.VERIFIED and res["max_rel_err_hfq"] <= 5e-3 and res["max_rel_err_qfq"] <= 5e-3


def test_adjust_relation_unverified_on_mismatch():
    raw, qfq, hfq, af = _mk_rqh(np.linspace(10, 12, 20), fore=0.8, back=5.0)
    qfq["close"] = np.linspace(10, 12, 20) * 0.9  # 破坏 qfq 关系
    res = V.verify_adjust_relation(raw, qfq, hfq, af)
    assert res["status"] == V.UNVERIFIED


# ---------------- 公司行为：VERIFIED / 窗口 / 不一致 ----------------
def test_corp_actions_verified_and_window():
    af = pd.DataFrame({"dividOperateDate": pd.to_datetime(["2019-06-11", "2020-07-23"]),
                       "foreAdjustFactor": [0.7, 0.75], "backAdjustFactor": [9.7, 10.3], "adjustFactor": [9.7, 10.3]})
    div = pd.DataFrame({"dividOperateDate": ["2019-06-11", "2020-07-23"], "_report_year": ["2019", "2020"]})
    res = V.verify_corp_actions(af, div, window=("2019-01-01", "2026-12-31"))
    assert res["status"] == V.VERIFIED and len(res["matched_ex_dates"]) == 2
    # 窗口外的 af 事件不计入（不误判为 only_in_af）
    res2 = V.verify_corp_actions(af, div, window=("2019-06-12", "2026-12-31"))
    assert "2019-06-11" not in res2["only_in_af"]


def test_corp_actions_mismatch_unverified():
    af = pd.DataFrame({"dividOperateDate": pd.to_datetime(["2019-06-11"]),
                       "foreAdjustFactor": [0.7], "backAdjustFactor": [9.7], "adjustFactor": [9.7]})
    div = pd.DataFrame({"dividOperateDate": ["2019-07-01"], "_report_year": ["2019"]})
    res = V.verify_corp_actions(af, div, window=("2019-01-01", "2026-12-31"))
    assert res["status"] == V.UNVERIFIED


# ---------------- VERIFIED_RAW 门禁 ----------------
def _raw_df(closes, tad="1", start="2024-01-02"):
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"date": dates, "open": closes, "high": [c * 1.01 for c in closes],
                         "low": [c * 0.99 for c in closes], "close": closes,
                         "volume": 1e6, "tradestatus": tad})


def test_verified_raw_pass():
    df = _raw_df([10, 11, 12, 13, 14])
    cal = pd.DataFrame({"calendar_date": [str(d.date()) for d in df["date"]], "is_trading_day": 1})
    prov = {"source": "baostock", "fetched_at": 1.0, "baostock_version": "0.9.4"}
    res = V.verify_raw_baostock(df, "600000", cal, "2024-01-02", "2024-01-10", corp_ok=True, provenance=prov)
    assert res["status"] == V.VERIFIED_RAW


def test_verified_raw_rejects_ohlc_abnormal():
    df = _raw_df([10, 11, 12, 13, 14])
    df.loc[2, "high"] = 5  # 破坏 OHLC 关系
    cal = pd.DataFrame({"calendar_date": [str(d.date()) for d in df["date"]], "is_trading_day": 1})
    res = V.verify_raw_baostock(df, "600000", cal, "2024-01-02", "2024-01-10", corp_ok=True,
                                provenance={"source": "baostock", "fetched_at": 1.0})
    assert res["status"] == V.UNVERIFIED_RAW and res["checks"]["ohlc_ok"] is False


def test_verified_raw_empty_unavailable():
    df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    res = V.verify_raw_baostock(df, "600000", pd.DataFrame(), "2024-01-02", "2024-01-10")
    assert res["status"] == V.RAW_UNAVAILABLE


def test_verified_raw_low_coverage_flagged():
    df = _raw_df([10, 11])  # 只有 2 天
    cal = pd.DataFrame({"calendar_date": pd.bdate_range("2024-01-02", "2024-01-12").strftime("%Y-%m-%d"),
                        "is_trading_day": 1})
    res = V.verify_raw_baostock(df, "600000", cal, "2024-01-02", "2024-01-12", coverage_min=0.98, corp_ok=True,
                                provenance={"source": "baostock", "fetched_at": 1.0})
    assert res["status"] == V.UNVERIFIED_RAW and res["checks"]["coverage_ok"] is False


# ---------------- 数据源切换：data_adapter 走 baostock ----------------
def test_data_adapter_source_switches_to_baostock(monkeypatch):
    from app.prediction import data_adapter
    dates = pd.bdate_range("2023-01-02", periods=300)
    df = pd.DataFrame({"date": dates, "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 1e6})
    df.attrs.update({"source": "baostock", "adjust": "qfq", "is_fallback": False,
                     "data_asof": str(dates[-1].date())})
    monkeypatch.setattr(B, "fetch_kline", lambda code, start, end, adjust="qfq", **kw: df)
    d, q = data_adapter.load_history("600000", source="baostock", start="2023-01-01", end="2024-12-31",
                                     check_fresh=False)
    assert q.ok is True and q.source == "baostock"


# ---------------- Baostock 不可用时默认仍用 AkShare（不破坏现有源） ----------------
def test_default_path_uses_akshare_when_baostock_unavailable(monkeypatch):
    from app.prediction import data_adapter
    from app import services
    dates = pd.bdate_range("2023-01-02", periods=300)
    df = pd.DataFrame({"date": dates, "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 1e6})
    df.attrs.update({"source": "tencent", "adjust": "qfq", "is_fallback": True,
                     "data_asof": str(dates[-1].date())})
    monkeypatch.setattr(services, "get_kline", lambda code, days=None, period="daily", adjust="qfq", force=False: df)
    # 若默认路径误用 baostock 则抛错，这里确保不抛、且走 akshare(tencent)
    d, q = data_adapter.load_history("600000", check_fresh=False)
    assert q.ok is True and q.source == "tencent"


# ---------------- 缺库：BaostockUnavailable ----------------
def test_baostock_unavailable_raises(monkeypatch):
    def _boom():
        raise B.BaostockUnavailable("not installed")
    monkeypatch.setattr(B, "_import_baostock", _boom)
    with pytest.raises(B.BaostockUnavailable):
        B.fetch_kline("600000", "2024-01-02", "2024-01-03", "qfq")
