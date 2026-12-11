"""Auto-trading framework — PAPER trading only, disabled by default.

IMPORTANT / 风险提示:
  * 本模块仅提供「模拟盘（paper trading）」框架与交易日志，用于策略验证与学习。
  * 不对接任何真实券商接口，不会产生真实委托或资金变动。
  * 真实自动交易需在本机安装同花顺/券商下单客户端并配置（涉及资金，请自行评估风险）。
  * 内置「自动打新」仅做提示/记录，不自动提交真实申购。

Tables: trade_log (每一笔模拟成交), trade_config (每个策略的开关/日志开关).
"""
import sqlite3
import time
import threading
import pandas as pd
from .config import DB_PATH

_lock = threading.RLock()


def _conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


with _lock:
    with _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS trade_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, strategy TEXT, code TEXT, name TEXT,
            side TEXT, qty INTEGER, price REAL, amount REAL, note TEXT, mode TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS trade_config (
            strategy TEXT PRIMARY KEY, enabled INTEGER, log_enabled INTEGER, note TEXT)""")

ENABLED = {"paper_trading": True, "live_trading": False}   # live disabled


def place_order(code, side, qty, price, strategy="manual", name="", note="", mode="paper"):
    """Record a PAPER order. side: buy/sell. Returns the log row id."""
    qty = int(qty); price = float(price)
    amount = round(qty * price, 2)
    with _lock:
        with _conn() as c:
            cur = c.execute(
                "INSERT INTO trade_log(ts,strategy,code,name,side,qty,price,amount,note,mode) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time.time(), strategy, code, name, side, qty, price, amount, note, mode))
            return cur.lastrowid


def get_logs(strategy=None, limit=200):
    with _lock:
        with _conn() as c:
            if strategy:
                rows = c.execute("SELECT * FROM trade_log WHERE strategy=? ORDER BY id DESC LIMIT ?",
                                 (strategy, limit)).fetchall()
            else:
                rows = c.execute("SELECT * FROM trade_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    cols = ["id", "ts", "strategy", "code", "name", "side", "qty", "price", "amount", "note", "mode"]
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        d["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(d["ts"]))
        out.append(d)
    return out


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
    return {"paper_trading": ENABLED["paper_trading"], "live_trading": ENABLED["live_trading"],
            "note": "仅模拟盘；真实交易需本机券商客户端，请自行评估风险。",
            "trade_count": len(get_logs(limit=100000))}
