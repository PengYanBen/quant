"""模拟交易（Paper Trading）— 模拟持仓 / 记账本。

纯模拟盘：不对接真实券商、不产生真实委托或资金变动。
  * 买入 → 计入「模拟持股列表」并按金额摊薄持仓成本；可指定成交时间（精确到秒），
    并按所选日期自动带出当日收盘价作参考（可手动改价）。
  * 卖出 → 按现价实现盈亏、扣减持股。
  * 实时按现价估算每只股票与总体的盈亏、市值、仓位。
  * 交易流水可按股票代码查询/分页/单条删除/清空。

账户口径（自洽）：
  持仓成本 C = Σ(qty × avg_cost)；持仓市值 M = Σ(qty × 现价)
  已实现盈亏 R；浮动盈亏 = M − C；总盈亏 = 浮动盈亏 + R
  可用资金 = 初始资金 I − C + R；总资产 = 可用资金 + M = I + 总盈亏
  盈亏率 = 总盈亏 / I；仓位 = M / 总资产
"""
import sqlite3
import time
import threading

from .config import DB_PATH

_lock = threading.RLock()

DEFAULT_CAPITAL = 1_000_000.0
ENABLED = {"paper_trading": True, "live_trading": False}   # live disabled


def _conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c


def _init():
    with _lock:
        with _conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS _kv (k TEXT PRIMARY KEY, v TEXT)")
            c.execute("""CREATE TABLE IF NOT EXISTS trade_config (
                strategy TEXT PRIMARY KEY, enabled INTEGER, log_enabled INTEGER, note TEXT)""")
            c.execute("""CREATE TABLE IF NOT EXISTS trade_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, strategy TEXT, code TEXT, name TEXT,
                side TEXT, qty INTEGER, price REAL, amount REAL, note TEXT, mode TEXT,
                realized_pnl REAL DEFAULT 0)""")
            cols = [r["name"] for r in c.execute("PRAGMA table_info(trade_log)").fetchall()]
            if "realized_pnl" not in cols:                       # 幂等迁移旧库
                c.execute("ALTER TABLE trade_log ADD COLUMN realized_pnl REAL DEFAULT 0")
            c.execute("""CREATE TABLE IF NOT EXISTS positions (
                code TEXT PRIMARY KEY, name TEXT, qty INTEGER, avg_cost REAL,
                ts_created REAL, ts_updated REAL, note TEXT)""")


_init()


# --------------------------------------------------------------------------- #
# 账户参数 / 小工具
# --------------------------------------------------------------------------- #
def _num(x):
    try:
        f = float(x)
        return f if f == f and f not in (float("inf"), float("-inf")) else None
    except Exception:
        return None


def _parse_ts(ts):
    """接受 None/Unix 时间戳/'YYYY-MM-DD HH:MM:SS' 等，返回 Unix 秒。"""
    if ts is None or ts == "":
        return time.time()
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return time.mktime(time.strptime(s, fmt))
        except Exception:
            pass
    try:
        return float(ts)
    except Exception:
        return time.time()


def initial_capital():
    with _lock:
        with _conn() as c:
            row = c.execute("SELECT v FROM _kv WHERE k='trade_initial_capital'").fetchone()
            if not row:
                c.execute("INSERT OR REPLACE INTO _kv(k,v) VALUES('trade_initial_capital',?)",
                          (str(DEFAULT_CAPITAL),))
                return DEFAULT_CAPITAL
            return _num(row["v"]) or DEFAULT_CAPITAL


def set_initial_capital(v):
    v = _num(v)
    if v is None or v <= 0:
        return {"ok": False, "error": "初始资金必须是 > 0 的数字"}
    with _lock:
        with _conn() as c:
            c.execute("INSERT OR REPLACE INTO _kv(k,v) VALUES('trade_initial_capital',?)", (str(v),))
    return {"ok": True, "initial_capital": v}


def _realized():
    with _lock:
        with _conn() as c:
            row = c.execute("SELECT v FROM _kv WHERE k='trade_realized_pnl'").fetchone()
            return 0.0 if not row else (_num(row["v"]) or 0.0)


def _add_realized(c, delta):
    row = c.execute("SELECT v FROM _kv WHERE k='trade_realized_pnl'").fetchone()
    cur = 0.0 if not row else (_num(row["v"]) or 0.0)
    new = cur + float(delta)
    c.execute("INSERT OR REPLACE INTO _kv(k,v) VALUES('trade_realized_pnl',?)", (str(new),))
    return new


def _log(c, ts, strategy, code, name, side, qty, price, amount, realized_pnl, note):
    c.execute(
        "INSERT INTO trade_log(ts,strategy,code,name,side,qty,price,amount,realized_pnl,note,mode) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (ts, strategy, code, name, side, qty, price, amount, realized_pnl, note, "paper"))


# --------------------------------------------------------------------------- #
# 行情：现价 / 指定日期收盘价 / 名称查询
# --------------------------------------------------------------------------- #
def _quote(codes):
    codes = [str(c) for c in codes]
    out = {}
    if not codes:
        return out
    try:
        from . import services
        spot = services.get_spot()
    except Exception:
        spot = None
    if spot is not None and len(spot):
        try:
            want = set(codes)
            for _, row in spot.iterrows():
                ccode = str(row.get("code", ""))
                if ccode in want:
                    out[ccode] = {"price": _num(row.get("price")), "pct_chg": _num(row.get("pct_chg"))}
        except Exception:
            pass
    for code in codes:
        if code in out and out[code].get("price") is not None:
            continue
        try:
            from . import services
            df = services.get_kline(code, days=5)
            if df is not None and len(df):
                last = df.iloc[-1]
                out[code] = {"price": _num(last.get("close")), "pct_chg": _num(last.get("pct_chg"))}
        except Exception:
            pass
    return out


def price_at_date(code, date_str):
    """返回某只股票在指定日期（或之前最近交易日）的收盘价（与 K 线同口径，前复权）。"""
    code = str(code or "").strip()
    d = str(date_str or "")[:10]
    if not code or not d:
        return {"ok": False, "error": "参数不足"}
    try:
        from . import services
        df = services.get_kline(code, days=100000)
    except Exception:
        df = None
    if df is None or len(df) == 0:
        return {"ok": False, "error": "无K线数据"}
    dd = df.copy()
    dd["date"] = dd["date"].astype(str)
    sub = dd[dd["date"] == d]
    if len(sub) == 0:
        le = dd[dd["date"] <= d]
        sub = le.tail(1) if len(le) else dd.head(1)
    row = sub.iloc[-1]
    nm = str(row.get("name") or "") or None
    if not nm:
        try:
            from . import services
            nm = services.stock_name(code)
        except Exception:
            nm = None
    return {"ok": True, "code": code, "name": nm or code, "date": str(row["date"]),
            "price": _num(row["close"]), "pct_chg": _num(row.get("pct_chg"))}


def lookup(code, date=None):
    """根据代码（可选日期）返回名称与参考价：有日期→当日收盘价；无日期→当前价。"""
    code = str(code or "").strip()
    if not code:
        return {"ok": False, "error": "代码不能为空"}
    name = None
    try:
        from . import services
        name = services.stock_name(code)
    except Exception:
        name = None
    if date:
        r = price_at_date(code, date)
        if r.get("ok"):
            return {"ok": True, "code": code, "name": r.get("name") or name or code,
                    "date": r.get("date"), "price": r.get("price"), "pct_chg": r.get("pct_chg")}
    q = _quote([code]).get(code) or {}
    if not name or name == code:
        try:
            from . import services
            df = services.get_kline(code, days=5)
            if df is not None and len(df):
                name = str(df.iloc[-1].get("name") or name)
        except Exception:
            pass
    return {"ok": True, "code": code, "name": name or code, "price": q.get("price"), "pct_chg": q.get("pct_chg")}


# --------------------------------------------------------------------------- #
# 买卖 / 编辑 / 删除
# --------------------------------------------------------------------------- #
def buy(code, qty, price, name="", note="", strategy="manual", ts=None):
    code = str(code or "").strip()
    try:
        qty = int(qty)
    except Exception:
        return {"ok": False, "error": "数量必须是整数"}
    price = _num(price)
    if not code:
        return {"ok": False, "error": "代码不能为空"}
    if qty <= 0:
        return {"ok": False, "error": "数量必须 > 0"}
    if price is None or price <= 0:
        return {"ok": False, "error": "价格必须 > 0"}
    log_ts = _parse_ts(ts)
    now = time.time()
    with _lock:
        with _conn() as c:
            cur = c.execute("SELECT * FROM positions WHERE code=?", (code,)).fetchone()
            if cur:
                oq, oa = int(cur["qty"]), float(cur["avg_cost"])
                nq = oq + qty
                na = (oq * oa + qty * price) / nq if nq > 0 else price
                nm = name or cur["name"]
                c.execute("UPDATE positions SET qty=?, avg_cost=?, name=?, ts_updated=?, note=? WHERE code=?",
                          (nq, na, nm, now, note or cur["note"], code))
            else:
                c.execute("INSERT INTO positions(code,name,qty,avg_cost,ts_created,ts_updated,note) "
                          "VALUES (?,?,?,?,?,?,?)",
                          (code, name or code, qty, price, now, now, note))
            _log(c, log_ts, strategy, code, name, "buy", qty, price, round(qty * price, 2), 0.0, note)
    return {"ok": True, "code": code, "action": "buy", "qty": qty, "price": price}


def sell(code, qty, price, note="", strategy="manual", ts=None):
    code = str(code or "").strip()
    try:
        qty = int(qty)
    except Exception:
        return {"ok": False, "error": "数量必须是整数"}
    price = _num(price)
    if not code:
        return {"ok": False, "error": "代码不能为空"}
    if qty <= 0:
        return {"ok": False, "error": "数量必须 > 0"}
    if price is None or price <= 0:
        return {"ok": False, "error": "价格必须 > 0"}
    log_ts = _parse_ts(ts)
    now = time.time()
    realized = 0.0
    with _lock:
        with _conn() as c:
            cur = c.execute("SELECT * FROM positions WHERE code=?", (code,)).fetchone()
            if not cur:
                return {"ok": False, "error": f"无 {code} 持仓，无法卖出"}
            held, avg = int(cur["qty"]), float(cur["avg_cost"])
            if qty > held:
                return {"ok": False, "error": f"持仓不足：{code} 仅持有 {held} 股"}
            realized = round((price - avg) * qty, 2)
            _add_realized(c, realized)
            new_qty = held - qty
            if new_qty <= 0:
                c.execute("DELETE FROM positions WHERE code=?", (code,))
            else:
                c.execute("UPDATE positions SET qty=?, ts_updated=? WHERE code=?", (new_qty, now, code))
            _log(c, log_ts, strategy, code, cur["name"], "sell", qty, price, round(qty * price, 2), realized, note)
    return {"ok": True, "code": code, "action": "sell", "qty": qty, "price": price, "realized_pnl": realized}


def edit_position(code, qty=None, avg_cost=None, name=None, note=""):
    code = str(code or "").strip()
    with _lock:
        with _conn() as c:
            cur = c.execute("SELECT * FROM positions WHERE code=?", (code,)).fetchone()
            if not cur:
                return {"ok": False, "error": f"无 {code} 持仓"}
            nq = cur["qty"] if qty is None else int(qty)
            na = cur["avg_cost"] if avg_cost is None else _num(avg_cost)
            nn = cur["name"] if name is None else name
            if nq <= 0:
                return {"ok": False, "error": "持股数量必须 > 0（如需清仓请用删除）"}
            if na is None or na <= 0:
                return {"ok": False, "error": "成本价必须 > 0"}
            now = time.time()
            c.execute("UPDATE positions SET qty=?, avg_cost=?, name=?, ts_updated=? WHERE code=?",
                      (nq, na, nn, now, code))
            _log(c, now, "manual", code, nn, "edit", nq, na, round(nq * na, 2), 0.0, note or "编辑持仓")
    return {"ok": True, "code": code, "qty": nq, "avg_cost": na}


def delete_position(code):
    code = str(code or "").strip()
    with _lock:
        with _conn() as c:
            cur = c.execute("SELECT * FROM positions WHERE code=?", (code,)).fetchone()
            if not cur:
                return {"ok": False, "error": f"无 {code} 持仓"}
            c.execute("DELETE FROM positions WHERE code=?", (code,))
            now = time.time()
            _log(c, now, "manual", code, cur["name"], "delete",
                 int(cur["qty"]), float(cur["avg_cost"]), 0.0, 0.0, "删除持仓（按成本退回可用资金）")
    return {"ok": True, "code": code}


def clear_positions():
    with _lock:
        with _conn() as c:
            n = c.execute("SELECT COUNT(*) FROM positions").fetchone()[0]
            c.execute("DELETE FROM positions")
            _log(c, time.time(), "manual", "*", "", "clear", 0, 0, 0.0, 0.0, f"清空全部持仓（{n} 只）")
    return {"ok": True, "cleared": n}


# --------------------------------------------------------------------------- #
# 持仓 + 汇总
# --------------------------------------------------------------------------- #
def get_positions():
    with _lock:
        with _conn() as c:
            rows = c.execute("SELECT * FROM positions ORDER BY ts_created").fetchall()
    if not rows:
        return []
    quotes = _quote([r["code"] for r in rows])
    out = []
    for r in rows:
        q = quotes.get(str(r["code"])) or {}
        price = q.get("price")
        pct_chg = q.get("pct_chg")
        qty, avg = int(r["qty"]), float(r["avg_cost"])
        cost = round(qty * avg, 2)
        if price is not None:
            mv = round(price * qty, 2)
            pnl = round((price - avg) * qty, 2)
            pnl_pct = round((price - avg) / avg * 100, 2) if avg > 0 else None
            day_pnl = round(price * qty * (pct_chg or 0) / 100, 2)
        else:
            mv = pnl = day_pnl = None
            pnl_pct = None
        out.append({
            "code": str(r["code"]), "name": r["name"] or "", "qty": qty, "avg_cost": round(avg, 3),
            "price": price, "pct_chg": pct_chg, "cost": cost,
            "market_value": mv, "pnl": pnl, "pnl_pct": pnl_pct, "day_pnl": day_pnl,
            "note": r["note"] or "",
        })
    return out


def summary():
    I = initial_capital()
    R = round(_realized(), 2)
    pos = get_positions()
    total_cost = 0.0
    total_mv = 0.0
    total_day = 0.0
    for p in pos:
        total_cost += p["cost"]
        total_mv += p["market_value"] if p["market_value"] is not None else p["cost"]
        if p.get("day_pnl") is not None:
            total_day += p["day_pnl"]
    total_cost = round(total_cost, 2)
    total_mv = round(total_mv, 2)
    unrealized = round(total_mv - total_cost, 2)
    total_pnl = round(unrealized + R, 2)
    cash = round(I - total_cost + R, 2)
    total_assets = round(cash + total_mv, 2)
    pnl_pct = round(total_pnl / I * 100, 2) if I > 0 else None
    position_ratio = round(total_mv / total_assets * 100, 2) if total_assets > 0 else None
    return {
        "initial_capital": round(I, 2),
        "total_cost": total_cost, "market_value": total_mv,
        "unrealized_pnl": unrealized, "realized_pnl": R, "total_pnl": total_pnl, "pnl_pct": pnl_pct,
        "cash": cash, "total_assets": total_assets, "position_ratio": position_ratio,
        "day_pnl": round(total_day, 2), "holdings": len(pos),
    }


# --------------------------------------------------------------------------- #
# 交易流水：查询 / 分页 / 删除 / 清空
# --------------------------------------------------------------------------- #
def _rows_to_logs(rows):
    out = []
    for r in rows:
        d = dict(r)
        d["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(d["ts"]))
        out.append(d)
    return out


def get_logs(code=None, strategy=None, limit=200):
    with _lock:
        with _conn() as c:
            conds, params = [], []
            if code:
                conds.append("code=?"); params.append(str(code))
            if strategy:
                conds.append("strategy=?"); params.append(strategy)
            where = ("WHERE " + " AND ".join(conds)) if conds else ""
            cur = c.execute(f"SELECT * FROM trade_log {where} ORDER BY id DESC LIMIT ?", params + [limit])
            rows = cur.fetchall()
    return _rows_to_logs(rows)


def _boundary_ts(s, end_of_day=False):
    """日期/时间边界 -> Unix 秒；仅日期时按当天 00:00:00 或 23:59:59。"""
    if s is None or s == "":
        return None
    s = str(s).strip().replace("T", " ")
    if len(s) <= 10:                         # 'YYYY-MM-DD'
        s = s + (" 23:59:59" if end_of_day else " 00:00:00")
    return _parse_ts(s)


def log_query(code=None, page=1, page_size=20, order="desc", start=None, end=None):
    """分页查询交易流水；支持按 code 过滤、按时间排序(asc/desc)、按时间范围(start/end)筛选。"""
    try:
        page = max(1, int(page or 1))
        page_size = max(1, min(200, int(page_size or 20)))
    except Exception:
        page, page_size = 1, 20
    order_dir = "ASC" if str(order).lower() == "asc" else "DESC"
    conds, params = [], []
    if code:
        conds.append("code=?"); params.append(str(code))
    st = _boundary_ts(start, end_of_day=False)
    en = _boundary_ts(end, end_of_day=True)
    if st is not None:
        conds.append("ts >= ?"); params.append(st)
    if en is not None:
        conds.append("ts <= ?"); params.append(en)
    where = ("WHERE " + " AND ".join(conds)) if conds else ""
    with _lock:
        with _conn() as c:
            total = c.execute(f"SELECT COUNT(*) FROM trade_log {where}", params).fetchone()[0]
            cur = c.execute(
                f"SELECT * FROM trade_log {where} ORDER BY ts {order_dir}, id {order_dir} LIMIT ? OFFSET ?",
                params + [page_size, (page - 1) * page_size])
            rows = cur.fetchall()
    pages = ((total + page_size - 1) // page_size) if total else 0
    return {"logs": _rows_to_logs(rows), "total": total, "page": page, "page_size": page_size, "pages": pages}


def count_logs(code=None):
    with _lock:
        with _conn() as c:
            if code:
                return c.execute("SELECT COUNT(*) FROM trade_log WHERE code=?", (str(code),)).fetchone()[0]
            return c.execute("SELECT COUNT(*) FROM trade_log").fetchone()[0]


def delete_log(log_id):
    with _lock:
        with _conn() as c:
            cur = c.execute("DELETE FROM trade_log WHERE id=?", (int(log_id),))
            return {"ok": True, "deleted": cur.rowcount}


def clear_logs(code=None):
    with _lock:
        with _conn() as c:
            if code:
                cur = c.execute("DELETE FROM trade_log WHERE code=?", (str(code),))
            else:
                cur = c.execute("DELETE FROM trade_log")
            return {"ok": True, "deleted": cur.rowcount}


# --------------------------------------------------------------------------- #
# 兼容 / 其它
# --------------------------------------------------------------------------- #
def place_order(code, side, qty, price, strategy="manual", name="", note="", mode="paper", ts=None):
    if str(side).lower() == "sell":
        return sell(code, qty, price, note=note, strategy=strategy, ts=ts)
    return buy(code, qty, price, name=name, note=note, strategy=strategy, ts=ts)


def set_config(strategy, enabled=True, log_enabled=True, note=""):
    with _lock:
        with _conn() as c:
            c.execute("INSERT OR REPLACE INTO trade_config(strategy,enabled,log_enabled,note) VALUES (?,?,?,?)",
                      (strategy, int(enabled), int(log_enabled), note))


def get_configs():
    with _lock:
        with _conn() as c:
            rows = c.execute("SELECT strategy,enabled,log_enabled,note FROM trade_config").fetchall()
    return [{"strategy": r[0], "enabled": bool(r[1]), "log_enabled": bool(r[2]), "note": r[3]} for r in rows]


def ipo_reminder():
    """打新提示：每个交易日 10:00 触发提醒（不自动提交真实申购）。"""
    return {"task": "自动打新股", "trigger": "交易日 10:00", "mode": "提示/记录（不自动提交真实申购）",
            "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "message": "打新时间提醒：请到券商客户端确认当日新股申购。本系统不自动提交真实申购。"}


def status():
    s = summary()
    return {"paper_trading": ENABLED["paper_trading"], "live_trading": ENABLED["live_trading"],
            "note": "仅模拟盘；真实交易需本机券商客户端，请自行评估风险。",
            "trade_count": count_logs(),
            "holdings": s["holdings"], "total_pnl": s["total_pnl"]}
