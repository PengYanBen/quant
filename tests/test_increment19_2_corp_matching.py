"""Increment 19.2 — Baostock verify_corp_actions 严格一对一匹配 回归测试（MOCK 模拟）。

⚠️ 全部为 **合成/模拟数据** 单元测试，不代表真实行情；用于锁定一对一匹配门禁、防止一对多误判 VERIFIED。

覆盖 §三 13 项：
 1 两 af 匹配同一 div；2 两 af 均落在同一 div ±5 内；3 两 div 候选都在容差内；4 精确日期多候选；
 5 已匹配事件再匹配；6 两独立事件正常一对一；7 未匹配 div；8 未匹配 af；9 重复 af 日期；10 空数据；
 11 窗口边界；12 supplement 遇 ambiguous 不放行；13 旧 bug 复现(2 af 在 1 div ±5 内 -> 必须 UNVERIFIED)。
"""
import pandas as pd
import pytest

from app.prediction.research import baostock_verify as V

W = ("2010-01-01", "2030-12-31")


def _af(dates):
    return pd.DataFrame({"dividOperateDate": pd.to_datetime(dates)})


def _div(dates):
    return pd.DataFrame({"dividOperateDate": [str(d) for d in dates]})


# §三.1 / §三.2 —— 两个 adjust_factor 日期匹配同一个 dividend 日期（一个在精确、一个在容差；或都在容差内）
def test_two_af_one_div_tolerance_not_reused():
    r = V.verify_corp_actions(_af(["2020-06-09", "2020-06-13"]), _div(["2020-06-11"]), window=W)
    assert r["status"] == V.UNVERIFIED
    assert len(r["matched"]) == 1 and len(r["only_in_af"]) == 1


def test_two_af_all_within_5_of_one_div():
    r = V.verify_corp_actions(_af(["2020-06-08", "2020-06-14"]), _div(["2020-06-11"]), window=W)
    assert r["status"] == V.UNVERIFIED and len(r["matched"]) == 1


# §三.3 —— 两个 dividend 候选都在容差范围内 -> ambiguous
def test_two_div_candidates_within_tolerance_ambiguous():
    r = V.verify_corp_actions(_af(["2020-06-11"]), _div(["2020-06-09", "2020-06-13"]), window=W)
    assert r["status"] == V.UNVERIFIED and len(r["ambiguous"]) == 1


# §三.4 —— 精确日期存在多个候选 -> ambiguous，不随意选第一条
def test_exact_multiple_candidates_ambiguous():
    r = V.verify_corp_actions(_af(["2020-06-11"]), _div(["2020-06-11", "2020-06-11"]), window=W)
    assert r["status"] == V.UNVERIFIED and len(r["ambiguous"]) >= 1


# §三.5 —— 已匹配 dividend 事件不能再次匹配
def test_used_dividend_not_rematched():
    r = V.verify_corp_actions(_af(["2020-06-11", "2020-06-12"]), _div(["2020-06-11"]), window=W)
    assert r["status"] == V.UNVERIFIED
    assert len(r["matched"]) == 1 and r["only_in_af"] == ["2020-06-12"]


# §三.6 —— 两个独立事件正常一对一匹配 -> VERIFIED
def test_two_independent_one_to_one_verified():
    r = V.verify_corp_actions(_af(["2020-06-11", "2021-07-15"]), _div(["2020-06-11", "2021-07-15"]), window=W)
    assert r["status"] == V.VERIFIED
    assert r["matched_ex_dates"] == ["2020-06-11", "2021-07-15"]


# §三.7 —— 存在未匹配 dividend 事件 -> UNVERIFIED
def test_unmatched_dividend():
    r = V.verify_corp_actions(_af(["2020-06-11"]), _div(["2020-06-11", "2021-07-15"]), window=W)
    assert r["status"] == V.UNVERIFIED and "2021-07-15" in r["only_in_div"]


# §三.8 —— 存在未匹配 adjust_factor 事件 -> UNVERIFIED
def test_unmatched_af():
    r = V.verify_corp_actions(_af(["2020-06-11", "2021-07-15"]), _div(["2020-06-11"]), window=W)
    assert r["status"] == V.UNVERIFIED and "2021-07-15" in r["only_in_af"]


# §三.9 —— 重复 adjust_factor 日期 -> UNVERIFIED
def test_duplicate_af_dates():
    r = V.verify_corp_actions(_af(["2020-06-11", "2020-06-11"]), _div(["2020-06-11"]), window=W)
    assert r["status"] == V.UNVERIFIED and r["duplicate_af_dates"]


# §三.10 —— 空数据
def test_empty_data():
    r1 = V.verify_corp_actions(pd.DataFrame(columns=["dividOperateDate"]), _div(["2020-06-11"]), window=W)
    assert r1["status"] == V.UNVERIFIED
    r2 = V.verify_corp_actions(_af(["2020-06-11"]), pd.DataFrame(columns=["dividOperateDate"]), window=W)
    assert r2["status"] == V.UNVERIFIED and r2["only_in_af"] == ["2020-06-11"]


# §三.11 —— 窗口边界（含端点；窗外剔除）
def test_window_boundary_inclusive():
    af = _af(["2020-06-10", "2020-06-11", "2021-06-11", "2021-06-12"])
    div = _div(["2020-06-11", "2021-06-11"])
    r = V.verify_corp_actions(af, div, window=("2020-06-11", "2021-06-11"))
    assert r["status"] == V.VERIFIED
    assert r["matched_ex_dates"] == ["2020-06-11", "2021-06-11"]


# §三.12 —— supplement 遇 ambiguous 不放行
def test_supplement_ambiguous_does_not_pass():
    af = _af(["2020-06-11"])
    bdiv = _div(["2020-06-09", "2020-06-13"])   # 两候选在容差内 -> ambiguous
    rep = V.supplement_corp_with_tushare("600000", af, bdiv, W, use_tushare=True, ts_div_df=pd.DataFrame())
    assert rep["can_enter_corp_gate"] is False
    assert rep["final_status"] != V.VERIFIED
    assert rep["baostock_original"]["status"] != V.VERIFIED


# §三.13 —— 旧问题复现（固定回归）：2 个 af 均落在 1 个 div 的 ±5 天内 -> 必须 UNVERIFIED（绝不能 VERIFIED）
def test_old_bug_two_af_one_div_must_unverified():
    af = _af(["2020-06-08", "2020-06-16"])   # 相对 D=2020-06-11 分别 3 天 / 5 天，均在 ±5
    div = _div(["2020-06-11"])
    r = V.verify_corp_actions(af, div, window=W)
    assert r["status"] == V.UNVERIFIED, "两个 adjust_factor 复用同一个 dividend 不得判 VERIFIED"
    assert len(r["matched"]) == 1 and len(r["only_in_af"]) == 1


# 兼容性：保留旧字段
def test_return_field_compat():
    r = V.verify_corp_actions(_af(["2020-06-11"]), _div(["2020-06-11"]), window=W)
    for k in ("status", "n_af_events", "n_div_events", "matched_exact", "matched_within_tol",
              "matched_ex_dates", "only_in_af", "only_in_div", "duplicate_af_dates", "ambiguous", "matched"):
        assert k in r


# 补充核验入口：仅严格一对一通过时才沿用 VERIFIED
def test_supplement_verified_only_when_strict_pass():
    af = _af(["2020-06-11"])
    bdiv = pd.DataFrame({"dividOperateDate": ["2020-06-11"], "dividCashPsBeforeTax": [0.5],
                         "dividStocksPs": [0.0], "dividReserveToStockPs": [0.0]})
    rep = V.supplement_corp_with_tushare("600000", af, bdiv, W, use_tushare=True)
    assert rep["final_status"] == V.VERIFIED and rep["can_enter_corp_gate"] is True
