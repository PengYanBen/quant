"""Increment 19.1 — Tushare 补充源（严格1:1匹配 / 补充核验入口 / 限流）离线单元测试。

⚠️ 全部为 **mock 模拟测试**，不依赖真实网络/token，也不代表真实行情证据。
   覆盖 §八：一对一匹配/同日/接近日/精确/日期差/现金不一致/送转差异/配股/未实施预案/空数据/缺ex_date/
   限流/长退避/跨Session节流/Token缺失/Token不出日志/缺库不影响他源/PARTIAL不升级/UNVERIFIED不入门禁。
"""
import logging

import pandas as pd
import pytest

from app.prediction.research import tushare_source as T
from app.prediction.research import baostock_verify as BV


# ---------------- 可注入 clock/sleep（自动重置限流状态，避免真实等待） ----------------
@pytest.fixture(autouse=True)
def clock():
    st = {"t": 1000.0, "sleeps": []}

    def clk():
        return st["t"]

    def slp(s):
        st["sleeps"].append(s)
        st["t"] += s

    oc, os_ = T._clock, T._sleep
    T.set_clock_sleep(clk, slp)
    T.reset_rate_state()
    yield st
    T.set_clock_sleep(oc, os_)
    T.reset_rate_state()


# ---------------- Fake tushare ----------------
class FakePro:
    def __init__(self, daily_df=None, div_df=None, af_df=None, raise_on=None, raise_msg="", calls=None):
        self.daily_df = daily_df
        self.div_df = div_df
        self.af_df = af_df
        self.raise_on = raise_on
        self.raise_msg = raise_msg
        self.calls = calls if calls is not None else []

    def _maybe_raise(self, name):
        self.calls.append(name)
        if self.raise_on == name:
            raise RuntimeError(self.raise_msg)

    def daily(self, ts_code, start_date, end_date):
        self._maybe_raise("daily")
        return self.daily_df

    def adj_factor(self, ts_code, start_date, end_date):
        self._maybe_raise("adj_factor")
        return self.af_df

    def dividend(self, ts_code):
        self._maybe_raise("dividend")
        return self.div_df

    def stock_basic(self, **kw):
        self._maybe_raise("stock_basic")
        return pd.DataFrame({"ts_code": ["600000.SH"], "symbol": ["600000"], "name": ["浦发"], "list_date": ["19991110"]})

    def trade_cal(self, **kw):
        self._maybe_raise("trade_cal")
        return pd.DataFrame({"exchange": ["SSE"], "cal_date": ["20240102"], "is_open": [1]})


class FakeTS:
    def __init__(self, pro, api_raises=False):
        self._pro = pro
        self.api_raises = api_raises
        self.token = None

    def set_token(self, t):
        self.token = t

    def pro_api(self):
        if self.api_raises:
            raise RuntimeError("api boom")
        return self._pro


def _install(monkeypatch, pro, token="dummy", api_raises=False):
    monkeypatch.setattr(T, "_import_tushare", lambda: FakeTS(pro, api_raises=api_raises))
    monkeypatch.setattr(T, "get_token", lambda: token)


# ---------------- 事件构造 helper ----------------
def EV(date, typ="cash", cash=None, stock=None, src="tushare"):
    return {"source": src, "event_date": date, "event_type": typ, "cash_div": cash, "stk_div": stock,
            "stk_bo_rate": None, "stk_co_rate": None, "source_record": {}}


def _tsdiv(rows):
    """rows: (ex_date, div_proc, cash, stk)."""
    return pd.DataFrame({"ex_date": [r[0] for r in rows], "div_proc": [r[1] for r in rows],
                         "cash_div": [r[2] for r in rows], "stk_div": [r[3] for r in rows],
                         "stk_bo_rate": [0.0] * len(rows), "stk_co_rate": [0.0] * len(rows)})


def _bdiv(rows):
    """rows: (date, cash, song, zhuan)."""
    return pd.DataFrame({"dividOperateDate": [r[0] for r in rows],
                         "dividCashPsBeforeTax": [r[1] for r in rows],
                         "dividStocksPs": [r[2] for r in rows],
                         "dividReserveToStockPs": [r[3] for r in rows]})


def _af(dates):
    return pd.DataFrame({"dividOperateDate": pd.to_datetime(dates)})


# ================= 代码/端点/字段 =================
def test_code_mapping():
    assert T.code_to_ts("600000") == "600000.SH"
    assert T.code_to_ts("000001") == "000001.SZ"
    assert T.code_to_ts("830799") == "830799.BJ"
    with pytest.raises(ValueError):
        T.code_to_ts("abc")


def test_endpoint_methods(monkeypatch):
    pro = FakePro(daily_df=pd.DataFrame({"trade_date": ["20240102"], "close": [10.0], "open": [10.0],
                                         "high": [10.1], "low": [9.9], "vol": [1.0], "amount": [1.0],
                                         "pre_close": [9.9], "change": [0.1], "pct_chg": [1.0]}),
                  af_df=pd.DataFrame({"trade_date": ["20240102"], "adj_factor": [1.0]}),
                  div_df=_tsdiv([("20200611", "实施", 0.3, 0.0)]))
    _install(monkeypatch, pro)
    T.fetch_daily("600000", "20240101", "20240110")
    T.fetch_adj_factor("600000", "20240101", "20240110")
    T.fetch_dividend("600000")
    assert "daily" in pro.calls and "adj_factor" in pro.calls and "dividend" in pro.calls


def test_fetch_dividend_fields_mapped(monkeypatch):
    pro = FakePro(div_df=_tsdiv([("20200611", "实施", 0.35, 0.0)]))
    _install(monkeypatch, pro)
    df = T.fetch_dividend("600000")
    assert "ex_date" in df.columns and df.iloc[0]["ex_date"] == "20200611"


# ================= 严格 1:1 匹配 =================
def test_one_tushare_event_not_reused_by_two_baostock():
    b = [EV("2020-06-11", "unknown", src="baostock"), EV("2020-06-11", "unknown", src="baostock")]
    t = [EV("2020-06-11", "cash", 0.3)]
    r = T.strict_match_events(b, t)
    assert r["n_matched"] == 1 and len(r["unmatched_baostock"]) == 1, "一个 Tushare 事件不可被两个 Baostock 事件重复匹配"


def test_multiple_same_day_disambiguated_by_fields():
    b = [EV("2020-06-11", "cash", 0.3, 0.0), EV("2020-06-11", "cash", 0.5, 0.0)]
    t = [EV("2020-06-11", "cash", 0.3, 0.0), EV("2020-06-11", "cash", 0.5, 0.0)]
    r = T.strict_match_events(b, t)
    assert r["n_matched"] == 2 and r["status"] == T.VERIFIED


def test_multiple_near_dates_ambiguous_not_guessed():
    b = [EV("2020-06-11", "cash", 0.3, 0.0)]
    t = [EV("2020-06-13", "cash", 0.3, 0.0), EV("2020-06-14", "cash", 0.3, 0.0)]
    r = T.strict_match_events(b, t, tol_days=5)
    assert r["n_matched"] == 0 and len(r["ambiguous"]) == 1


def test_exact_date_match():
    r = T.strict_match_events([EV("2020-06-11", "cash", 0.3, 0.0)], [EV("2020-06-11", "cash", 0.3, 0.0)])
    assert r["n_matched"] == 1 and r["matched"][0]["match_method"] == "date_exact" and r["status"] == T.VERIFIED


def test_date_diff_match_requires_field_corroboration():
    r = T.strict_match_events([EV("2020-06-11", "cash", 0.3, 0.0)], [EV("2020-06-13", "cash", 0.3, 0.0)], tol_days=5)
    assert r["n_matched"] == 1 and r["matched"][0]["match_method"] == "date_window_field_corroborated"


def test_near_date_without_field_corroboration_not_matched():
    # 日期接近但现金不一致 -> 不采纳（不猜测）
    r = T.strict_match_events([EV("2020-06-11", "cash", 0.3, 0.0)], [EV("2020-06-13", "cash", 0.9, 0.0)], tol_days=5)
    assert r["n_matched"] == 0


def test_cash_mismatch_conflict():
    r = T.strict_match_events([EV("2020-06-11", "cash", 0.3, 0.0)], [EV("2020-06-11", "cash", 0.5, 0.0)])
    assert r["n_matched"] == 0 and len(r["conflicts"]) == 1


def test_stock_split_field_difference_conflict():
    r = T.strict_match_events([EV("2020-06-11", "stock", 0.0, 1.0)], [EV("2020-06-11", "stock", 0.0, 0.5)])
    assert r["n_matched"] == 0 and len(r["conflicts"]) == 1


def test_rights_issue_stock_type_matches():
    r = T.strict_match_events([EV("2020-06-11", "stock", 0.0, 0.3)], [EV("2020-06-11", "stock", 0.0, 0.3)])
    assert r["n_matched"] == 1 and r["status"] == T.VERIFIED


def test_unimplemented_dividend_plan_excluded():
    df = _tsdiv([("2020-06-11", "预案", 0.3, 0.0), ("2020-06-11", "实施", 0.3, 0.0)])
    ev = T.normalize_tushare_dividend_events(df)
    assert len(ev) == 1 and ev[0]["impl_status"] == "实施", "未实施预案不得作为已发生事件"


def test_empty_tushare_data():
    assert T.normalize_tushare_dividend_events(pd.DataFrame()) == []
    assert T.strict_match_events([EV("2020-06-11", "unknown", src="baostock")], [])["status"] == T.UNVERIFIED


def test_missing_ex_date_excluded():
    df = pd.DataFrame({"ex_date": ["", None], "div_proc": ["实施", "实施"], "cash_div": [0.3, 0.3],
                       "stk_div": [0.0, 0.0], "stk_bo_rate": [0.0, 0.0], "stk_co_rate": [0.0, 0.0]})
    assert T.normalize_tushare_dividend_events(df) == []


def test_duplicate_records_not_double_counted():
    df = _tsdiv([("2020-06-11", "实施", 0.3, 0.0), ("2020-06-11", "实施", 0.3, 0.0)])
    ev = T.normalize_tushare_dividend_events(df)
    assert len(ev) == 1, "同事件重复记录不应重复计数"


# ================= verify_corp_via_tushare (af-based) =================
def test_af_based_supplement_is_partial_not_verified():
    af = _af(["2020-06-11", "2022-12-27"])
    df = _tsdiv([("2020-06-11", "实施", 0.3, 0.0), ("2022-12-27", "实施", 0.4, 0.0)])
    r = T.verify_corp_via_tushare(af, df, window=("2019-01-01", "2026-12-31"))
    # af 无 cash/stock 字段 -> 只能日期佐证 -> 至多 PARTIAL，绝不 VERIFIED
    assert r["status"] == T.PARTIAL


# ================= 限流 =================
def test_rate_limit_raises_after_long_backoff(clock, monkeypatch):
    pro = FakePro(raise_on="dividend", raise_msg="抱歉，您访问接口(dividend)频率超限(1次/分钟)")
    _install(monkeypatch, pro)
    with pytest.raises(T.TushareRateLimit):
        T.fetch_dividend("600000")
    assert any(s >= 60 for s in clock["sleeps"]), "频次超限应长退避(>=60s)"


def test_cross_session_throttle_shared(clock):
    # 同一进程内不同调用共享限流状态：第一次无等待，30s 后再次请求应补足到 60s
    T._throttle("dividend")          # last=1000
    clock["t"] = 1030.0              # 前进 30s
    T._throttle("dividend")          # 应 sleep 30
    assert 30.0 in clock["sleeps"]


def test_auth_error_no_retry(monkeypatch):
    pro = FakePro()
    _install(monkeypatch, pro, token=None)
    with pytest.raises(T.TushareAuthError):
        T.fetch_dividend("600000")


def test_permission_error_stops(monkeypatch):
    pro = FakePro(raise_on="dividend", raise_msg="抱歉，您没有访问该接口的权限，积分不足")
    _install(monkeypatch, pro)
    with pytest.raises(T.TushareError) as ei:
        T.fetch_dividend("600000")
    assert not isinstance(ei.value, T.TushareRateLimit)


# ================= 安全 =================
def test_token_not_in_exception(monkeypatch):
    pro = FakePro()
    monkeypatch.setattr(T, "_import_tushare", lambda: FakeTS(pro, api_raises=True))
    monkeypatch.setattr(T, "get_token", lambda: "SECRET_TOKEN_abc123")
    with pytest.raises(T.TushareAuthError) as ei:
        T.fetch_dividend("600000")
    assert "SECRET_TOKEN_abc123" not in str(ei.value)


def test_missing_dep_does_not_break_others(monkeypatch):
    def boom():
        raise T.TushareUnavailable("not installed")
    monkeypatch.setattr(T, "_import_tushare", boom)
    ok, msg = T.is_available()
    assert ok is False and "unavailable" in msg
    # Baostock 模块仍可导入（不受 Tushare 缺库影响）
    from app.prediction.research import baostock_source  # noqa: F401
    assert hasattr(baostock_source, "fetch_kline")


# ================= 补充核验入口：PARTIAL/UNVERIFIED 不入门禁 =================
def test_supplement_verified_when_baostock_covers_all():
    af = _af(["2020-06-11"])
    bdiv = _bdiv([("2020-06-11", 0.5, 0.0, 0.0)])
    rep = BV.supplement_corp_with_tushare("600000", af, bdiv, ("2019-01-01", "2026-12-31"), use_tushare=True)
    assert rep["final_status"] == BV.VERIFIED and rep["can_enter_corp_gate"] is True
    assert rep["tushare_used"] is False


def test_supplement_partial_does_not_enter_gate():
    af = _af(["2020-06-11", "2022-12-27"])
    bdiv = _bdiv([("2020-06-11", 0.5, 0.0, 0.0)])           # 缺 2022-12-27
    tsdiv = _tsdiv([("2022-12-27", "实施", 0.4, 0.0)])        # Tushare 补该日
    rep = BV.supplement_corp_with_tushare("600000", af, bdiv, ("2019-01-01", "2026-12-31"),
                                          use_tushare=True, ts_div_df=tsdiv)
    assert rep["final_status"] == BV.PARTIAL and rep["can_enter_corp_gate"] is False
    # 证据可追溯：含 baostock + tushare 来源，且 gap 事件标记 supplemented
    srcs = {e["source"] for e in rep["evidence"]}
    assert "baostock" in srcs and "tushare" in srcs
    assert any(e["match_status"] == "supplemented_by_tushare" for e in rep["evidence"])
    # 保留 Baostock 原始结果
    assert rep["baostock_original"]["status"] != BV.VERIFIED


def test_supplement_unverified_does_not_enter_gate():
    af = _af(["2020-06-11", "2022-12-27"])
    bdiv = _bdiv([("2020-06-11", 0.5, 0.0, 0.0)])
    rep = BV.supplement_corp_with_tushare("600000", af, bdiv, ("2019-01-01", "2026-12-31"),
                                          use_tushare=True, ts_div_df=_tsdiv([]))
    assert rep["final_status"] == BV.UNVERIFIED and rep["can_enter_corp_gate"] is False


def test_supplement_rate_limited_reports_blocked():
    af = _af(["2020-06-11", "2022-12-27"])
    bdiv = _bdiv([("2020-06-11", 0.5, 0.0, 0.0)])

    def _rl(code):
        raise T.TushareRateLimit("频次超限")
    rep = BV.supplement_corp_with_tushare("600000", af, bdiv, ("2019-01-01", "2026-12-31"),
                                          use_tushare=True, ts_fetch=_rl)
    assert rep["tushare_status"] == "RATE_LIMITED"
    assert rep["can_enter_corp_gate"] is False
    assert any("rate_limited" in b for b in rep["blocking_reasons"])
    assert rep["tags"] == ["RESEARCH", "HISTORICAL_REPLAY"] and rep["writes_production"] is False
