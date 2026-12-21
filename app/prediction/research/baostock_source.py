"""Baostock 数据源适配器（可选依赖；RESEARCH 历史数据源候选）。

设计原则（Increment 18）：
  - **可选依赖**：只有显式 import 时才加载 baostock；缺库抛 BaostockUnavailable，绝不影响现有 AkShare 源。
  - **资源清理**：BaostockSession 上下文管理器保证 login/logout 成对；登录失败不伪造成功。
  - **不伪造数据**：空结果返回带 attrs 的空 DataFrame（empty=True），不当作有效历史；异常向上抛。
  - **统一结构**：返回 DataFrame（date/open/high/low/close/volume/amount[/tradestatus]）+ attrs
    {source, adjust, is_fallback, data_asof, fetched_at, baostock_version, bs_code, rows, empty}，
    复用现有数据层的 attrs 约定（source/adjust/is_fallback/data_asof）。
  - **分页 + 重试 + 超时**：按 page_days 日期窗口分页拉取再拼装；查询带重试；查询期间设置 socket 超时。

复权口径（实测验证，见 baostock_verify）：
  对日期 d，取 dividOperateDate <= d 的最新因子行 r：
    hfq = raw * r.backAdjustFactor ;  qfq = raw * r.foreAdjustFactor ;  adjustFactor == backAdjustFactor
"""
from __future__ import annotations

import socket
import threading
import time

import pandas as pd

SOURCE_NAME = "baostock"
DEFAULT_TIMEOUT = 20          # 秒（socket 超时）
DEFAULT_PAGE_DAYS = 730       # 单页日期窗口（约 2 年），实现分页读取
HISTORY_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount", "tradestatus", "pctChg"]
_DIV_COLS = ["code", "dividPreNoticeDate", "dividAgmPumDate", "dividPlanAnnounceDate", "dividPlanDate",
             "dividRegistDate", "dividOperateDate", "dividPayDate", "dividStockMarketDate",
             "dividCashPsBeforeTax", "dividCashPsAfterTax", "dividStocksPs", "dividCashStock",
             "dividReserveToStockPs"]
_ADJUSTFLAG = {"none": "3", "raw": "3", "": "3", "qfq": "2", "hfq": "1"}

_login_lock = threading.RLock()
_session_depth = 0


class BaostockUnavailable(RuntimeError):
    """baostock 未安装 / 不可导入。"""


class BaostockLoginError(RuntimeError):
    """baostock 登录失败（不得继续返回伪成功）。"""


class BaostockQueryError(RuntimeError):
    """baostock 查询返回错误码。"""


def _import_baostock():
    try:
        import baostock as bs  # noqa: F401
        return bs
    except Exception as e:  # noqa: BLE001
        raise BaostockUnavailable("baostock 未安装或不可导入: %s" % (str(e)[:120]))


def baostock_version() -> str | None:
    try:
        bs = _import_baostock()
        return str(getattr(bs, "__version__", "") or "")
    except Exception:
        return None


def code_to_bs(code) -> str:
    """6 位代码 -> baostock 代码（sh./sz./bj.）。已是带前缀则原样返回。"""
    c = str(code).strip()
    if c.startswith(("sh.", "sz.", "bj.")):
        return c
    digits = "".join(ch for ch in c if ch.isdigit())
    if len(digits) != 6:
        raise ValueError("非法股票代码: %r" % (code,))
    if digits[0] in ("6", "9"):
        return "sh." + digits
    if digits[0] in ("0", "1", "2", "3"):
        return "sz." + digits
    if digits[0] in ("4", "5", "8"):
        return "bj." + digits
    raise ValueError("无法映射的代码: %r" % (code,))


class BaostockSession:
    """baostock 会话上下文管理器：login/logout 可靠成对，支持嵌套复用与 socket 超时。"""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT):
        self.timeout = float(timeout)
        self._bs = None
        self._logged = False

    def __enter__(self):
        global _session_depth
        self._bs = _import_baostock()
        with _login_lock:
            _session_depth += 1
            if _session_depth == 1:
                old = socket.getdefaulttimeout()
                socket.setdefaulttimeout(self.timeout)
                try:
                    lg = self._bs.login()
                finally:
                    socket.setdefaulttimeout(old)
                if str(getattr(lg, "error_code", None)) != "0":
                    _session_depth -= 1
                    raise BaostockLoginError("baostock 登录失败: code=%s msg=%s"
                                             % (getattr(lg, "error_code", None), getattr(lg, "error_msg", None)))
            self._logged = True
        return self

    def __exit__(self, exc_type, exc, tb):
        global _session_depth
        try:
            with _login_lock:
                if self._logged:
                    _session_depth -= 1
                    if _session_depth == 0 and self._bs is not None:
                        old = socket.getdefaulttimeout()
                        socket.setdefaulttimeout(self.timeout)
                        try:
                            self._bs.logout()
                        finally:
                            socket.setdefaulttimeout(old)
        except Exception:
            pass
        self._logged = False
        return False

    @property
    def bs(self):
        return self._bs


def _retry(fn, tries: int = 3, delay: float = 0.4, timeout: float = DEFAULT_TIMEOUT):
    """带超时的重试；全部失败抛最后一个异常（不静默吞掉）。"""
    last = None
    for i in range(max(1, int(tries))):
        old = socket.getdefaulttimeout()
        socket.setdefaulttimeout(timeout)
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(delay * (i + 1))
        finally:
            socket.setdefaulttimeout(old)
    raise last if last is not None else RuntimeError("retry_failed_unknown")


def _collect(rs) -> list:
    """遍历 baostock 结果集；查询错误码非 0 抛 BaostockQueryError。"""
    if rs is None:
        raise BaostockQueryError("baostock 返回空结果集对象")
    if str(getattr(rs, "error_code", "0")) != "0":
        raise BaostockQueryError("baostock 查询错误: code=%s msg=%s"
                                 % (getattr(rs, "error_code", None), getattr(rs, "error_msg", None)))
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    return rows


def _date_windows(start: str, end: str, page_days: int):
    """把 [start, end] 切成若干日期窗口（分页读取）。"""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    if e < s:
        return []
    windows = []
    cur = s
    step = pd.Timedelta(days=max(1, int(page_days)))
    while cur <= e:
        nxt = min(cur + step - pd.Timedelta(days=1), e)
        windows.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + pd.Timedelta(days=1)
    return windows


def _empty_df(adjust, code, reason):
    df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "amount", "code"])
    df.attrs.update({"source": SOURCE_NAME, "adjust": adjust, "is_fallback": False,
                     "empty": True, "data_asof": None, "fetched_at": time.time(),
                     "bs_code": (code if str(code).startswith(("sh.", "sz.", "bj.")) else None),
                     "reason": reason, "baostock_version": baostock_version()})
    return df


def fetch_kline(code, start: str, end: str, adjust: str = "qfq", session: BaostockSession | None = None,
                page_days: int = DEFAULT_PAGE_DAYS) -> pd.DataFrame:
    """日线历史（adjust: raw/qfq/hfq）。分页拉取 + 重试；返回统一 DataFrame + attrs。"""
    af = _ADJUSTFLAG.get(adjust)
    if af is None:
        raise ValueError("不支持的 adjust=%r（仅 raw/qfq/hfq）" % (adjust,))
    bs_code = code_to_bs(code)

    def _do(sess):
        frames = []
        for (s, e) in _date_windows(start, end, page_days):
            rs = sess.bs.query_history_k_data_plus(bs_code, ",".join(HISTORY_COLUMNS),
                                                   start_date=s, end_date=e, frequency="d", adjustflag=af)
            rows = _collect(rs)
            if rows:
                frames.append(pd.DataFrame(rows, columns=HISTORY_COLUMNS))
        if not frames:
            return pd.DataFrame(columns=HISTORY_COLUMNS)
        return pd.concat(frames, ignore_index=True)

    if session is not None:
        raw = _retry(lambda: _do(session))
    else:
        with BaostockSession() as sess:
            raw = _retry(lambda: _do(sess))

    if raw is None or len(raw) == 0:
        return _empty_df(adjust, code, "no_rows")
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("open", "high", "low", "close", "volume", "amount", "tradestatus", "pctChg"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = (df.dropna(subset=["date"]).sort_values("date")
            .drop_duplicates(subset=["date"], keep="last").reset_index(drop=True))
    df["code"] = str(code)
    df.attrs.update({
        "source": SOURCE_NAME, "adjust": adjust, "is_fallback": False,
        "empty": len(df) == 0, "data_asof": (str(df["date"].iloc[-1].date()) if len(df) else None),
        "fetched_at": time.time(), "bs_code": bs_code, "rows": int(len(df)),
        "baostock_version": baostock_version(), "adjustflag": af,
    })
    if len(df) == 0:
        return _empty_df(adjust, code, "all_windows_empty")
    return df


def fetch_adjust_factor(code, start: str, end: str, session: BaostockSession | None = None) -> pd.DataFrame:
    """复权因子：dividOperateDate/foreAdjustFactor(前复权)/backAdjustFactor(后复权)/adjustFactor(=后复权)。"""
    bs_code = code_to_bs(code)

    def _do(sess):
        rs = sess.bs.query_adjust_factor(code=bs_code, start_date=start, end_date=end)
        return _collect(rs)
    rows = _retry(lambda: _do(session)) if session is not None else _do_ctx(_do)
    cols = ["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    if len(df):
        df["dividOperateDate"] = pd.to_datetime(df["dividOperateDate"], errors="coerce")
        for c in ("foreAdjustFactor", "backAdjustFactor", "adjustFactor"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["dividOperateDate"]).sort_values("dividOperateDate").reset_index(drop=True)
    df.attrs.update({"source": SOURCE_NAME, "kind": "adjust_factor", "code": bs_code, "rows": int(len(df))})
    return df


def _do_ctx(fn):
    with BaostockSession() as sess:
        return _retry(lambda: fn(sess))


def fetch_dividends(code, year, yearType: str = "report",
                    session: BaostockSession | None = None) -> pd.DataFrame:
    """分红送转（按报告年度）。字段含 dividOperateDate(实际除权除息日)/dividCashPsBeforeTax/dividStocksPs 等。"""
    bs_code = code_to_bs(code)
    div_cols = list(_DIV_COLS)

    def _do(sess):
        rs = sess.bs.query_dividend_data(code=bs_code, year=str(year), yearType=yearType)
        return _collect(rs)
    rows = _retry(lambda: _do(session)) if session is not None else _do_ctx(_do)
    df = pd.DataFrame(rows, columns=div_cols) if rows else pd.DataFrame(columns=div_cols)
    df.attrs.update({"source": SOURCE_NAME, "kind": "dividend", "code": bs_code,
                     "report_year": str(year), "rows": int(len(df))})
    return df


def fetch_dividends_range(code, start_year: int, end_year: int,
                          session: BaostockSession | None = None) -> pd.DataFrame:
    """跨年度分红送转（逐年 query_dividend_data 再拼接）。"""
    frames = []
    def _run(sess):
        for y in range(int(start_year), int(end_year) + 1):
            rs = sess.bs.query_dividend_data(code=code_to_bs(code), year=str(y), yearType="report")
            rows = _collect(rs)
            if rows:
                f = pd.DataFrame(rows, columns=_DIV_COLS)
                f["_report_year"] = str(y)
                frames.append(f)
    if session is not None:
        _run(session)
    else:
        with BaostockSession() as sess:
            _run(sess)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df.attrs.update({"source": SOURCE_NAME, "kind": "dividend", "code": code_to_bs(code), "rows": int(len(df))})
    return df


def fetch_trade_dates(start: str, end: str, session: BaostockSession | None = None) -> pd.DataFrame:
    """交易日历：calendar_date/is_trading_day。"""
    def _do(sess):
        rs = sess.bs.query_trade_dates(start_date=start, end_date=end)
        return _collect(rs)
    rows = _retry(lambda: _do(session)) if session is not None else _do_ctx(_do)
    df = pd.DataFrame(rows, columns=["calendar_date", "is_trading_day"]) if rows else \
        pd.DataFrame(columns=["calendar_date", "is_trading_day"])
    if len(df):
        df["is_trading_day"] = pd.to_numeric(df["is_trading_day"], errors="coerce")
    df.attrs.update({"source": SOURCE_NAME, "kind": "trade_dates", "rows": int(len(df))})
    return df


def is_available(timeout: float = 8.0) -> tuple[bool, str]:
    """探测 baostock 是否可用（import + login + logout）。返回 (ok, msg)。不抛异常。"""
    try:
        with BaostockSession(timeout=timeout):
            pass
        return True, "ok"
    except BaostockUnavailable as e:
        return False, "unavailable: %s" % e
    except BaostockLoginError as e:
        return False, "login_failed: %s" % e
    except Exception as e:  # noqa: BLE001
        return False, "%s: %s" % (type(e).__name__, str(e)[:120])
