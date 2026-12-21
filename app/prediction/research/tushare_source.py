"""Tushare 可选补充数据源适配器（Increment 19 · RESEARCH）。

定位（**补充**用途，非批量主源）：
  - 主要提供 公司行为(dividend) 与 复权因子(adj_factor) 的**第二来源交叉核验**，用于弥补
    Baostock `query_dividend_data` 覆盖不足（特别分红/配股等）导致的公司行为门禁缺口。
  - **不作为批量价格主源**：免费/低积分 token 频次严格（实测 adj_factor ≈ 1 次/分钟）。

安全 / 复用：
  - 可选依赖：仅在调用时 import tushare；缺库抛 TushareUnavailable，不影响 Baostock/AkShare。
  - token 从环境变量 TUSHARE_TOKEN 或仓库根 .env 读取；**绝不硬编码、不写日志、不外泄**。
  - 统一返回 DataFrame + attrs（source/kind/adjust/rows/data_asof/fetched_at/tushare_version）。
"""
from __future__ import annotations

import os
import time
import threading

import pandas as pd

SOURCE_NAME = "tushare"
DEFAULT_MIN_INTERVAL = 6.0     # 相邻请求最小间隔(秒)，规避频次超限；adj_factor 建议 >=60
_login_lock = threading.RLock()


class TushareUnavailable(RuntimeError):
    """tushare 未安装 / 不可导入。"""


class TushareAuthError(RuntimeError):
    """token 缺失 / 鉴权失败。"""


class TushareError(RuntimeError):
    """查询错误（含频次超限重试耗尽）。"""


def _import_tushare():
    try:
        import tushare as ts  # noqa: F401
        return ts
    except Exception as e:  # noqa: BLE001
        raise TushareUnavailable("tushare 未安装或不可导入: %s" % (str(e)[:120]))


def _quant_root():
    # app/prediction/research/tushare_source.py -> quant/
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _read_env_file_token():
    try:
        p = os.path.join(_quant_root(), ".env")
        if os.path.isfile(p):
            for line in open(p, encoding="utf-8"):
                s = line.strip()
                if s.startswith("TUSHARE_TOKEN"):
                    v = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if v:
                        return v
    except Exception:
        pass
    return None


def get_token():
    """token 优先取环境变量，其次仓库根 .env；返回 None 表示未配置。绝不打印。"""
    return os.getenv("TUSHARE_TOKEN") or _read_env_file_token()


def tushare_version():
    try:
        return str(getattr(_import_tushare(), "__version__", "") or "")
    except Exception:
        return None


def code_to_ts(code) -> str:
    """6 位代码 -> tushare 代码（600000.SH / 000001.SZ / 830799.BJ）。已带后缀原样返回。"""
    c = str(code).strip()
    if "." in c and c.split(".")[-1].upper() in ("SH", "SZ", "BJ"):
        return c.upper()
    d = "".join(ch for ch in c if ch.isdigit())
    if len(d) != 6:
        raise ValueError("非法股票代码: %r" % (code,))
    if d[0] in ("6", "9"):
        return d + ".SH"
    if d[0] in ("0", "1", "2", "3"):
        return d + ".SZ"
    if d[0] in ("4", "5", "8"):
        return d + ".BJ"
    raise ValueError("无法映射代码: %r" % (code,))


class TushareSession:
    """tushare pro 会话（token 鉴权 + 请求节流）。缺 token/鉴权失败明确抛错，不伪造成功。"""

    def __init__(self, token=None, min_interval=DEFAULT_MIN_INTERVAL):
        self.token = token or get_token()
        self.min_interval = float(min_interval)
        self._pro = None
        self._last = 0.0

    def __enter__(self):
        if not self.token:
            raise TushareAuthError("TUSHARE_TOKEN 未配置（.env 或环境变量）")
        ts = _import_tushare()
        ts.set_token(self.token)
        try:
            self._pro = ts.pro_api()
        except Exception as e:  # noqa: BLE001
            raise TushareAuthError("tushare pro_api 初始化失败: %s" % (str(e)[:120]))
        return self

    def __exit__(self, *exc):
        return False

    @property
    def pro(self):
        return self._pro

    def _throttle(self):
        dt = time.time() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.time()


def _retry(session, fn, tries=3, delay=2.0):
    last = None
    for i in range(max(1, int(tries))):
        try:
            if session is not None:
                session._throttle()
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            m = str(e)
            if ("token" in m.lower()) or ("权限" in m) or ("积分" in m) or ("没有接口访问权限" in m):
                raise TushareError("%s: %s" % (type(e).__name__, m[:160]))
            time.sleep(delay * (i + 1))
    raise TushareError("%s: %s" % (type(last).__name__, str(last)[:160]))


def _norm(df, code, kind, adjust=None):
    if df is None or len(df) == 0:
        out = pd.DataFrame()
        out.attrs.update({"source": SOURCE_NAME, "kind": kind, "empty": True, "rows": 0})
        return out
    out = df.copy()
    if "trade_date" in out.columns:
        out["date"] = pd.to_datetime(out["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    for c in ("open", "high", "low", "close", "pre_close", "change", "pct_chg", "vol", "amount", "adj_factor"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if "date" in out.columns:
        out = (out.dropna(subset=["date"]).sort_values("date")
               .drop_duplicates(subset=["date"], keep="last").reset_index(drop=True))
    out.attrs.update({"source": SOURCE_NAME, "kind": kind, "code": str(code), "adjust": adjust,
                      "rows": int(len(out)),
                      "data_asof": (str(out["date"].iloc[-1].date())
                                    if "date" in out.columns and len(out) else None),
                      "fetched_at": time.time(), "tushare_version": tushare_version()})
    return out


def _in_session(fn):
    with TushareSession() as sess:
        return _retry(sess, lambda: fn(sess))


def fetch_daily(code, start, end, session=None):
    """不复权日线（pro.daily）。start/end 支持 YYYYMMDD 或 YYYY-MM-DD。"""
    ts_code = code_to_ts(code)
    s = str(start).replace("-", ""); e = str(end).replace("-", "")

    def _do(sess):
        return sess.pro.daily(ts_code=ts_code, start_date=s, end_date=e)
    df = _retry(session, lambda: _do(session)) if session is not None else _in_session(_do)
    return _norm(df, code, "daily", adjust="none")


def fetch_adj_factor(code, start, end, session=None):
    """复权因子序列（pro.adj_factor）。注意：低积分 token 频次严格（~1 次/分钟）。"""
    ts_code = code_to_ts(code)
    s = str(start).replace("-", ""); e = str(end).replace("-", "")

    def _do(sess):
        return sess.pro.adj_factor(ts_code=ts_code, start_date=s, end_date=e)
    df = _retry(session, lambda: _do(session)) if session is not None else _in_session(_do)
    return _norm(df, code, "adj_factor", adjust=None)


def fetch_dividend(code, session=None):
    """公司行为全历史（pro.dividend）：现金分红/送股/转增；关键字段 ex_date(除权除息日)/cash_div/stk_div/stk_bo_rate/stk_co_rate。"""
    ts_code = code_to_ts(code)

    def _do(sess):
        return sess.pro.dividend(ts_code=ts_code)
    df = _retry(session, lambda: _do(session)) if session is not None else _in_session(_do)
    out = df.copy() if df is not None else pd.DataFrame()
    if len(out):
        for c in ("stk_div", "stk_bo_rate", "stk_co_rate", "cash_div", "cash_div_tax"):
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
    out.attrs.update({"source": SOURCE_NAME, "kind": "dividend", "code": str(code),
                      "rows": int(len(out)), "fetched_at": time.time(), "tushare_version": tushare_version()})
    return out


def fetch_stock_basic(session=None):
    def _do(sess):
        return sess.pro.stock_basic(exchange="", list_status="L",
                                    fields="ts_code,symbol,name,area,industry,list_date")
    df = _retry(session, lambda: _do(session)) if session is not None else _in_session(_do)
    out = df.copy() if df is not None else pd.DataFrame()
    out.attrs.update({"source": SOURCE_NAME, "kind": "stock_basic", "rows": int(len(out))})
    return out


def fetch_trade_cal(start, end, session=None):
    s = str(start).replace("-", ""); e = str(end).replace("-", "")

    def _do(sess):
        return sess.pro.trade_cal(exchange="SSE", start_date=s, end_date=e)
    df = _retry(session, lambda: _do(session)) if session is not None else _in_session(_do)
    out = df.copy() if df is not None else pd.DataFrame()
    out.attrs.update({"source": SOURCE_NAME, "kind": "trade_cal", "rows": int(len(out))})
    return out


def dividend_ex_dates(div_df) -> set:
    """从 Tushare dividend 提取实际除权除息日（ex_date）集合（排除空/未实施）。"""
    out = set()
    if div_df is None or len(div_df) == 0 or "ex_date" not in getattr(div_df, "columns", []):
        return out
    for x in div_df["ex_date"].tolist():
        s = str(x).strip()
        if s and s.lower() not in ("nan", "nat", "none", ""):
            out.add(s[:10])
    return out


def verify_corp_via_tushare(baostock_af_df, ts_div_df, window=None, tol_days=5) -> dict:
    """用 Tushare dividend 的 ex_date 交叉核验 Baostock adjust_factor 的除权除息日，
    判定 Tushare 能否覆盖 Baostock 分红端点未覆盖的事件（用于补公司行为门禁缺口）。"""
    res = {"status": "UNVERIFIED", "ts_ex_dates": 0, "af_window": 0, "covered": [], "uncovered": []}
    if baostock_af_df is None or len(baostock_af_df) == 0:
        res["reason"] = "无 baostock adjust_factor"
        return res
    af = pd.to_datetime(baostock_af_df["dividOperateDate"], errors="coerce")
    if window is not None:
        s0 = pd.Timestamp(window[0]); e0 = pd.Timestamp(window[1])
        af = af[(af >= s0) & (af <= e0)]
    af_list = [d for d in af.dropna().tolist()]
    ex = sorted(pd.Timestamp(x) for x in dividend_ex_dates(ts_div_df))
    res["ts_ex_dates"] = len(ex); res["af_window"] = len(af_list)
    for a in af_list:
        hit = [b for b in ex if abs((b - a).days) <= int(tol_days)]
        (res["covered"] if hit else res["uncovered"]).append(str(a.date()))
    if not af_list:
        res["reason"] = "窗口内无 baostock 事件"
    elif res["uncovered"]:
        res["reason"] = "Tushare dividend 未覆盖事件: %s" % ",".join(res["uncovered"][:8])
    else:
        res["status"] = "VERIFIED"
    return res


def is_available():
    """轻量探测：tushare 可导入 + token 存在 + pro_api 可初始化（不做真实取数，避免触发频次）。"""
    try:
        _import_tushare()
    except TushareUnavailable as e:
        return False, "unavailable: %s" % e
    if not get_token():
        return False, "no_token"
    try:
        with TushareSession():
            return True, "ok"
    except Exception as e:  # noqa: BLE001
        return False, "%s: %s" % (type(e).__name__, str(e)[:120])
