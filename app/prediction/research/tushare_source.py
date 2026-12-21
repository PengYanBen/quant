"""Tushare 可选补充数据源适配器（Increment 19 / 19.1 · RESEARCH）。

定位（**补充**用途，非批量主源）：提供 公司行为(dividend) 与 复权因子(adj_factor) 的**第二来源交叉核验**，
用于弥补 Baostock `query_dividend_data` 覆盖不足导致的公司行为门禁缺口。
**不作为批量价格主源**（免费/低积分 token 频次严格，实测 dividend/adj_factor ≈ 1 次/分钟）。

Increment 19.1 整改：
  - P1 限流：保守默认(adj_factor/dividend=60s)、支持 TUSHARE_MIN_INTERVAL/TUSHARE_MIN_INTERVAL_<EP> 环境变量、
    进程内**跨 Session 共享**节流状态、频次错误**长退避**、鉴权/积分/权限错误**停止重试**、
    可注入 clock/sleep（离线测试不真等一分钟）、保留请求耗时与失败原因（不含 token）。
  - P0 匹配：`verify_corp_via_tushare`/`strict_match_events` 严格**一对一**匹配（Tushare 事件不可被多个
    Baostock 事件重复使用；每个事件各有字段/类型/日期依据），输出 matched/unmatched/conflict/ambiguous，
    状态区分 VERIFIED/PARTIAL/UNVERIFIED；未实施预案不作为已发生事件；字段不足时保守不给 VERIFIED。

安全：可选依赖（缺库不影响 Baostock/AkShare）；token 只从 env/`.env` 读取，绝不硬编码/写日志/外泄。
"""
from __future__ import annotations

import os
import time
import threading

import pandas as pd

SOURCE_NAME = "tushare"
VERIFIED = "VERIFIED"
PARTIAL = "PARTIAL"
UNVERIFIED = "UNVERIFIED"

# 保守默认（低积分接口 ~1 次/分钟）；便宜接口见 _ENDPOINT_DEFAULT_INTERVAL
DEFAULT_MIN_INTERVAL = 60.0
_ENDPOINT_DEFAULT_INTERVAL = {
    "adj_factor": 60.0, "dividend": 60.0,
    "daily": 6.0, "stock_basic": 6.0, "trade_cal": 6.0, "general": 6.0,
}

_login_lock = threading.RLock()

# ---- 可注入时钟 / sleep（测试用；生产用真实 time）----
_clock = time.time
_sleep = time.sleep


def set_clock_sleep(clock=None, sleep=None):
    """注入 clock/sleep（仅测试用；生产勿改，否则可能降低真实限流保护）。"""
    global _clock, _sleep
    if clock is not None:
        _clock = clock
    if sleep is not None:
        _sleep = sleep


def _now():
    return _clock()


# ---- 进程内跨 Session 共享的限流状态 ----
_RATE_STATE: dict = {}
_rate_lock = threading.RLock()


def reset_rate_state():
    with _rate_lock:
        _RATE_STATE.clear()


class TushareUnavailable(RuntimeError):
    """tushare 未安装 / 不可导入。"""


class TushareAuthError(RuntimeError):
    """token 缺失 / 鉴权失败。"""


class TushareError(RuntimeError):
    """查询错误（含权限/积分/其它）。"""


class TushareRateLimit(TushareError):
    """频次超限（长退避重试后仍失败）。"""


def _import_tushare():
    try:
        import tushare as ts  # noqa: F401
        return ts
    except Exception as e:  # noqa: BLE001
        raise TushareUnavailable("tushare 未安装或不可导入: %s" % (str(e)[:120]))


def _quant_root():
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


# ------------------------------ 限流 ------------------------------
def _interval_for(endpoint: str) -> float:
    ep = str(endpoint or "general").lower()
    per = os.getenv("TUSHARE_MIN_INTERVAL_" + ep.upper())
    if per:
        try:
            return float(per)
        except Exception:
            pass
    glob = os.getenv("TUSHARE_MIN_INTERVAL")
    if glob:
        try:
            return float(glob)
        except Exception:
            pass
    return float(_ENDPOINT_DEFAULT_INTERVAL.get(ep, DEFAULT_MIN_INTERVAL))


def _throttle(endpoint: str = "general", min_interval: float | None = None):
    """进程内跨 Session 共享节流：同一 endpoint 相邻请求至少间隔 min_interval 秒。"""
    iv = float(min_interval) if min_interval is not None else _interval_for(endpoint)
    with _rate_lock:
        last = float(_RATE_STATE.get(endpoint, 0.0))
        now = _now()
        wait = iv - (now - last)
        if wait > 0:
            _sleep(wait)
            now = _now()
        _RATE_STATE[endpoint] = now


def _classify(msg: str) -> str:
    m = msg or ""
    if any(k in m for k in ("频率", "超限", "频次", "每分钟", "每分钟最多")):
        return "rate"
    if ("积分" in m) or ("权限" in m) or ("没有接口" in m) or ("无权" in m):
        return "permission"
    if ("token" in m.lower()) or ("令牌" in m) or ("无效的" in m and "token" in m.lower()):
        return "auth"
    return "other"


def _retry(fn, endpoint: str = "general", tries: int = 3, base_delay: float = 2.0,
           min_interval: float | None = None, max_rate_limits: int = 1):
    """带节流/重试。频次超限->长退避(≤max_rate_limits 次)后抛 TushareRateLimit；鉴权/权限->立即抛。"""
    last = None
    rate_hits = 0
    for i in range(max(1, int(tries))):
        try:
            _throttle(endpoint, min_interval)
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            kind = _classify(str(e))
            if kind == "auth":
                raise TushareAuthError("鉴权失败: %s" % (str(e)[:140]))
            if kind == "permission":
                raise TushareError("权限/积分不足: %s" % (str(e)[:140]))
            if kind == "rate":
                rate_hits += 1
                if rate_hits > int(max_rate_limits):
                    raise TushareRateLimit("频次超限(退避重试 %d 次仍失败): %s"
                                           % (rate_hits - 1, str(e)[:140]))
                _sleep(max(_interval_for(endpoint), float(min_interval or 0.0), 60.0))
                continue
            _sleep(base_delay * (i + 1))
    raise TushareError("%s: %s" % (type(last).__name__, str(last)[:160]))


class TushareSession:
    """tushare pro 会话（token 鉴权）。节流由模块级 _throttle 统一处理（跨 Session 共享）。"""

    def __init__(self, token=None, min_interval: float | None = None):
        self.token = token or get_token()
        self.min_interval = min_interval
        self._pro = None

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


def _in_session(fn, endpoint):
    with TushareSession() as sess:
        return _retry(lambda: fn(sess), endpoint=endpoint, min_interval=sess.min_interval)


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


def fetch_daily(code, start, end, session=None):
    ts_code = code_to_ts(code); s = str(start).replace("-", ""); e = str(end).replace("-", "")

    def _do(sess):
        return sess.pro.daily(ts_code=ts_code, start_date=s, end_date=e)
    df = _retry(lambda: _do(session), endpoint="daily", min_interval=session.min_interval) if session is not None \
        else _in_session(_do, "daily")
    return _norm(df, code, "daily", adjust="none")


def fetch_adj_factor(code, start, end, session=None):
    ts_code = code_to_ts(code); s = str(start).replace("-", ""); e = str(end).replace("-", "")

    def _do(sess):
        return sess.pro.adj_factor(ts_code=ts_code, start_date=s, end_date=e)
    df = _retry(lambda: _do(session), endpoint="adj_factor", min_interval=session.min_interval) if session is not None \
        else _in_session(_do, "adj_factor")
    return _norm(df, code, "adj_factor", adjust=None)


def fetch_dividend(code, session=None):
    ts_code = code_to_ts(code)

    def _do(sess):
        return sess.pro.dividend(ts_code=ts_code)
    df = _retry(lambda: _do(session), endpoint="dividend", min_interval=session.min_interval) if session is not None \
        else _in_session(_do, "dividend")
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
    df = _retry(lambda: _do(session), endpoint="stock_basic") if session is not None else _in_session(_do, "stock_basic")
    out = df.copy() if df is not None else pd.DataFrame()
    out.attrs.update({"source": SOURCE_NAME, "kind": "stock_basic", "rows": int(len(out))})
    return out


def fetch_trade_cal(start, end, session=None):
    s = str(start).replace("-", ""); e = str(end).replace("-", "")

    def _do(sess):
        return sess.pro.trade_cal(exchange="SSE", start_date=s, end_date=e)
    df = _retry(lambda: _do(session), endpoint="trade_cal") if session is not None else _in_session(_do, "trade_cal")
    out = df.copy() if df is not None else pd.DataFrame()
    out.attrs.update({"source": SOURCE_NAME, "kind": "trade_cal", "rows": int(len(out))})
    return out


# ------------------------------ 事件归一化 ------------------------------
def _num(v):
    if v is None:
        return 0.0
    s = str(v).strip()
    if s.lower() in ("", "nan", "none", "nat", "--", "-"):
        return 0.0
    # tushare 偶有 "0.315或0.35" 之类
    for part in str(v).replace("或", " ").split():
        try:
            f = float(part)
            if f == f:
                return f
        except Exception:
            continue
    return 0.0


def _etype(cash, stock):
    if cash > 0 and stock <= 0:
        return "cash"
    if stock > 0 and cash <= 0:
        return "stock"
    if cash > 0 and stock > 0:
        return "cash+stock"
    return "none"


def af_df_to_events(af_df, window=None) -> list:
    """Baostock adjust_factor(df) -> 事件列表（仅日期，无 cash/stock 字段，type=unknown）。"""
    ev = []
    if af_df is None or len(af_df) == 0 or "dividOperateDate" not in getattr(af_df, "columns", []):
        return ev
    dates = pd.to_datetime(af_df["dividOperateDate"], errors="coerce").dropna()
    for d in dates.tolist():
        if window is not None and not (pd.Timestamp(window[0]).date() <= d.date() <= pd.Timestamp(window[1]).date()):
            continue
        ev.append({"source": "baostock", "event_date": str(d.date()), "event_type": "unknown",
                   "cash_div": None, "stk_div": None, "stk_bo_rate": None, "stk_co_rate": None,
                   "source_record": {"dividOperateDate": str(d.date())}})
    return ev


def baostock_div_df_to_events(div_df, window=None) -> list:
    """Baostock dividend(df) -> 事件列表（含 cash/stock 字段）。去重。"""
    ev = []; seen = set()
    if div_df is None or len(div_df) == 0:
        return ev
    for _, r in div_df.iterrows():
        op = str(r.get("dividOperateDate") or "").strip()
        if not op or op.lower() in ("nan", "nat", "none", ""):
            continue
        try:
            d = pd.Timestamp(op).date()
        except Exception:
            continue
        if window is not None and not (pd.Timestamp(window[0]).date() <= d <= pd.Timestamp(window[1]).date()):
            continue
        cash = _num(r.get("dividCashPsBeforeTax"))
        stock = _num(r.get("dividStocksPs")) + _num(r.get("dividReserveToStockPs"))
        typ = _etype(cash, stock)
        if typ == "none":
            continue
        key = (str(d), round(cash, 4), round(stock, 4), typ)
        if key in seen:
            continue
        seen.add(key)
        ev.append({"source": "baostock", "event_date": str(d), "event_type": typ,
                   "cash_div": cash, "stk_div": stock, "stk_bo_rate": _num(r.get("dividStocksPs")),
                   "stk_co_rate": _num(r.get("dividReserveToStockPs")),
                   "source_record": {"dividOperateDate": str(d), "dividCashPsBeforeTax": r.get("dividCashPsBeforeTax"),
                                     "dividStocksPs": r.get("dividStocksPs"), "dividReserveToStockPs": r.get("dividReserveToStockPs")}})
    ev.sort(key=lambda e: e["event_date"])
    return ev


def normalize_tushare_dividend_events(div_df, window=None, require_implemented: bool = True) -> list:
    """Tushare dividend(df) -> 事件列表。仅保留**已实施**(div_proc 含'实施')且 ex_date 非空的事件；
    去重(同日期+同 cash+同 stock+同类型)；未实施预案 -> 不作为已发生事件。"""
    ev = []; seen = set()
    if div_df is None or len(div_df) == 0:
        return ev
    for _, r in div_df.iterrows():
        ex = str(r.get("ex_date") or "").strip()
        if not ex or ex.lower() in ("nan", "nat", "none", ""):
            continue
        try:
            d = pd.Timestamp(ex).date()
        except Exception:
            continue
        if window is not None and not (pd.Timestamp(window[0]).date() <= d <= pd.Timestamp(window[1]).date()):
            continue
        impl = str(r.get("div_proc") or "").strip()
        if require_implemented and ("实施" not in impl):
            continue  # 未实施预案不作为已发生事件
        cash = _num(r.get("cash_div"))
        if cash <= 0:
            cash = _num(r.get("cash_div_tax"))
        stock = _num(r.get("stk_div"))
        bo = _num(r.get("stk_bo_rate")); co = _num(r.get("stk_co_rate"))
        if stock <= 0:
            stock = bo + co
        typ = _etype(cash, stock)
        if typ == "none":
            continue
        key = (str(d), round(cash, 4), round(stock, 4), typ)
        if key in seen:
            continue
        seen.add(key)
        ev.append({"source": "tushare", "event_date": str(d), "event_type": typ,
                   "cash_div": cash, "stk_div": stock, "stk_bo_rate": bo, "stk_co_rate": co,
                   "impl_status": impl,
                   "source_record": {k: (None if r.get(k) is None else str(r.get(k)))
                                     for k in ("ts_code", "end_date", "ex_date", "div_proc",
                                               "cash_div", "stk_div", "stk_bo_rate", "stk_co_rate")}})
    ev.sort(key=lambda e: e["event_date"])
    return ev


# ------------------------------ 严格 1:1 匹配 ------------------------------
def _field_compare(b: dict, t: dict, field_tol: float):
    """比较两侧字段。返回 (ok, reason)。若 baostock 侧无字段 -> 视为字段不可比但仍可日期匹配。"""
    b_has = (b.get("cash_div") is not None or b.get("stk_div") is not None)
    if not b_has:
        return True, "baostock_field_missing"
    bt, tt = b.get("event_type"), t.get("event_type")
    if bt not in (None, "unknown") and tt not in (None, "unknown") and bt != tt:
        return False, "type_mismatch(%s!=%s)" % (bt, tt)

    def close(x, y):
        if x is None or y is None:
            return True
        return abs(float(x) - float(y)) <= field_tol * max(1.0, abs(float(y)))
    if not close(b.get("cash_div"), t.get("cash_div")):
        return False, "cash_mismatch(%s vs %s)" % (b.get("cash_div"), t.get("cash_div"))
    if not close(b.get("stk_div"), t.get("stk_div")):
        return False, "stock_mismatch(%s vs %s)" % (b.get("stk_div"), t.get("stk_div"))
    return True, "field_consistent"


def strict_match_events(b_events: list, t_events: list, tol_days: int = 0, field_tol: float = 0.02) -> dict:
    """Baostock 事件 vs Tushare 事件 **严格一对一** 匹配。

    规则：先精确日期；容差日期(>0)仅在**双方字段一致**且候选唯一时采纳；仅凭日期接近不放行。
    1:1 约束：每个 Tushare 事件只能用一次，每个 Baostock 事件最多匹配一个。
    """
    matched = []; conflicts = []; ambiguous = []; used_t = set(); matched_b = set()
    # Phase 1：精确日期
    for bi, b in enumerate(b_events):
        exact = [ti for ti, t in enumerate(t_events) if t["event_date"] == b["event_date"] and ti not in used_t]
        if not exact:
            continue
        cand = []
        for ti in exact:
            ok, reason = _field_compare(b, t_events[ti], field_tol)
            if ok:
                cand.append((ti, reason))
        if len(cand) == 1:
            ti, reason = cand[0]; used_t.add(ti); matched_b.add(bi)
            matched.append({"baostock": b, "tushare": t_events[ti], "date_diff_days": 0,
                            "match_method": "date_exact", "field_verify": reason,
                            "source_ref": "baostock:%s <-> tushare:%s" % (b["event_date"], t_events[ti]["event_date"])})
        elif len(cand) > 1:
            conflicts.append({"baostock": b, "candidates": [t_events[ti] for ti, _ in cand],
                              "reason": "multiple_exact_candidates"})
        else:
            conflicts.append({"baostock": b, "candidates": [t_events[ti] for ti in exact],
                              "reason": "exact_date_field_incompatible"})
    # Phase 2：容差日期（仅当 tol_days>0 且双方字段一致、候选唯一）
    if tol_days and tol_days > 0:
        for bi, b in enumerate(b_events):
            if bi in matched_b:
                continue
            near = []
            for ti, t in enumerate(t_events):
                if ti in used_t:
                    continue
                dd = abs((pd.Timestamp(t["event_date"]) - pd.Timestamp(b["event_date"])).days)
                if 0 < dd <= int(tol_days):
                    near.append((ti, dd))
            if not near:
                continue
            cand = []
            for ti, dd in near:
                ok, reason = _field_compare(b, t_events[ti], field_tol)
                if ok and reason == "field_consistent":   # 仅凭日期接近不放行，需字段佐证
                    cand.append((ti, dd))
            if len(cand) == 1:
                ti, dd = cand[0]; used_t.add(ti); matched_b.add(bi)
                matched.append({"baostock": b, "tushare": t_events[ti], "date_diff_days": int(dd),
                                "match_method": "date_window_field_corroborated", "field_verify": "field_consistent",
                                "source_ref": "baostock:%s <-> tushare:%s(±%dd)" % (b["event_date"], t_events[ti]["event_date"], dd)})
            elif len(cand) > 1:
                ambiguous.append({"baostock": b, "candidates": [t_events[ti] for ti, dd in cand],
                                  "reason": "multiple_near_field_candidates"})
            # 有 near 但无字段佐证 -> 不采纳（不猜测），留作 unmatched 或 ambiguous
            elif near:
                ambiguous.append({"baostock": b, "candidates": [t_events[ti] for ti, dd in near],
                                  "reason": "near_dates_without_field_corroboration"})
    conflict_b = {id(c["baostock"]) for c in conflicts} | {id(a["baostock"]) for a in ambiguous}
    unmatched_b = [b for bi, b in enumerate(b_events) if bi not in matched_b and id(b) not in conflict_b]
    unmatched_t = [t for ti, t in enumerate(t_events) if ti not in used_t]
    n_b, n_m = len(b_events), len(matched)
    strong = all(m["field_verify"] == "field_consistent" for m in matched) if matched else False
    if n_b == 0:
        status = UNVERIFIED; reason = "无 baostock 事件"
    elif n_m == n_b and strong and not conflicts and not ambiguous:
        status = VERIFIED; reason = "全部事件一对一匹配且字段一致"
    elif n_m > 0:
        status = PARTIAL
        reason = "部分匹配(%d/%d)；%s" % (n_m, n_b, "存在字段未可比事件或未匹配/冲突/歧义" )
    else:
        status = UNVERIFIED
        reason = "无可匹配事件；conflict=%d ambiguous=%d" % (len(conflicts), len(ambiguous))
    return {"status": status, "matched": matched, "unmatched_baostock": unmatched_b,
            "unmatched_tushare": unmatched_t, "conflicts": conflicts, "ambiguous": ambiguous,
            "n_baostock": n_b, "n_tushare": len(t_events), "n_matched": n_m,
            "all_field_verified": bool(strong), "reason": reason}


def verify_corp_via_tushare(baostock_af_df, ts_div_df, window=None, tol_days: int = 0,
                            field_tol: float = 0.02) -> dict:
    """用 Tushare dividend 补充核验 Baostock adjust_factor 事件（严格一对一）。

    注意：Baostock adjust_factor 事件本身不含 cash/stock 字段，故此处只能做到「日期精确/字段不可比」的
    第二来源覆盖，状态最高 **PARTIAL**（不会仅凭 Tushare 调用成功而置 VERIFIED）。
    """
    b_events = af_df_to_events(baostock_af_df, window=window)
    t_events = normalize_tushare_dividend_events(ts_div_df, window=window)
    res = strict_match_events(b_events, t_events, tol_days=tol_days, field_tol=field_tol)
    res["baostock_af_events"] = len(b_events)
    res["tushare_events"] = len(t_events)
    return res


def dividend_ex_dates(div_df) -> set:
    out = set()
    if div_df is None or len(div_df) == 0 or "ex_date" not in getattr(div_df, "columns", []):
        return out
    for x in div_df["ex_date"].tolist():
        s = str(x).strip()
        if s and s.lower() not in ("nan", "nat", "none", ""):
            out.add(s[:10])
    return out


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
