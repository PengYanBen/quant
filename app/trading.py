"""模拟交易（Paper Trading）— 模拟持仓 / 记账本。

本模块是**纯模拟盘**：
  * 不对接任何真实券商接口，不会产生真实委托或资金变动；
  * 买入 → 计入「模拟持股列表」并按金额摊薄持仓成本；
  * 卖出 → 按现价实现盈亏、扣减持股；
  * 实时按现价估算每只股票与总体的盈亏、市值、仓位。

账户口径（自洽）：
  持仓成本 C = Σ(qty × avg_cost)
  持仓市值 M = Σ(qty × 现价)     （现价缺失时按成本计）
  已实现盈亏 R（卖出累计，存于 _kv）
  浮动盈亏 = M − C
  总盈亏   = 浮动盈亏 + R
  可用资金 = 初始资金 I − C + R
  总资产   = 可用资金 + M = I + 总盈亏
  盈亏率   = 总盈亏 / I
  仓位     = M / 总资产

表：
  positions   —— 当前模拟持仓（code 主键, name, qty, avg_cost, ts_created, ts_updated, note）
  trade_log   —— 交易流水审计（buy/sell/edit/delete/clear，含 realized_pnl）
  trade_config—— 策略开关（保留）
  _kv         —— trade_initial_capital / trade_realized_pnl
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
# 行情：现价（spot 优先，缺失回退最近 K 线收盘）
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


# --------------------------------------------------------------------------- #
# 买卖 / 编辑 / 删除
# --------------------------------------------------------------------------- #
def buy(code, qty, price, name="", note="", strategy="manual"):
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
            _log(c, now, strategy, code, name, "buy", qty, price, round(qty * price, 2), 0.0, note)
    return {"ok": True, "code": code, "action": "buy", "qty": qty, "price": price}


def sell(code, qty, price, note="", strategy="manual"):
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
            _log(c, now, strategy, code, cur["name"], "sell", qty, price, round(qty * price, 2), realized, note)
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
# 交易流水 / 兼容旧接口
# --------------------------------------------------------------------------- #
def get_logs(strategy=None, limit=200):
    with _lock:
        with _conn() as c:
            if strategy:
                cur = c.execute("SELECT * FROM trade_log WHERE strategy=? ORDER BY id DESC LIMIT ?",
                                (strategy, limit))
            else:
                cur = c.execute("SELECT * FROM trade_log ORDER BY id DESC LIMIT ?", (limit,))
            names = [d[0] for d in cur.description]
            rows = cur.fetchall()
    out = []
    for r in rows:
        d = dict(zip(names, r))
        d["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(d["ts"]))
        out.append(d)
    return out


def place_order(code, side, qty, price, strategy="manual", name="", note="", mode="paper"):
    """兼容旧调用：buy/sell 分发到新逻辑，返回流水 id 或错误。"""
    if str(side).lower() == "sell":
        return sell(code, qty, price, note=note, strategy=strategy)
    return buy(code, qty, price, name=name, note=note, strategy=strategy)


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
            "trade_count": len(get_logs(limit=100000)),
            "holdings": s["holdings"], "total_pnl": s["total_pnl"]}
