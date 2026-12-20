"""Increment 15.1 回归测试（多周期边界 / 保本佣金 / claim 恢复 / 明细持久化状态 / 路径持久化 / 买入区间语义 / 统计身份）。

覆盖 §五 验收点：多日累计涨跌停边界、终点与路径极值分别正确、statistical_mc 可信算法身份、
最低佣金保本价独立复算、失败 claim 可恢复重试、并发不重复、明细持久化失败状态正确、路径可持久化恢复、
合理买入区间与法定区间分离。fixture 走隔离临时库，不入生产统计。
"""
import os
import sqlite3
import tempfile
import threading

import numpy as np
import pandas as pd
import pytest

from app.prediction import config as pconfig
from app.prediction import timeutil
from app.prediction import trading_calendar as tcal

TODAY = timeutil.today_str()
ANCHOR = (pd.Timestamp(TODAY) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")


def _reset_caches():
    import app.prediction.phase1_store as ps
    ps._inited[0] = False
    import app.prediction.collector.collection_repository as crepo
    crepo._inited[0] = False
    import app.prediction.repository as repo
    repo._inited[0] = False
    import app.prediction.prediction_events as pe
    pe._inited.clear()
    import app.prediction.production.store as store
    store.reset_for_tests()
    import app.prediction.oos_evaluation.repository as oosr
    oosr.reset_for_tests()
    import app.prediction.models.artifact_registry as ar
    ar.reset_for_tests()


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = str(tmp_path / "prediction.db")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(pconfig, "PREDICTION_MC_SIMS", 1200)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", "2027-12-31")]
    tcal.set_calendar_for_test(days, source="test")
    _reset_caches()
    yield {"db": db}
    tcal._reset_for_test()
    _reset_caches()


def make_df(dates, seed=0, start=10.0):
    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
    n = len(dates)
    rng = np.random.default_rng(seed)
    close = start * np.cumprod(1 + rng.normal(0.0005, 0.012, n))
    op = close * (1 + rng.normal(0, 0.004, n))
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    vol = rng.integers(100000, 1000000, n).astype(float)
    return pd.DataFrame({"date": dates, "open": op, "high": hi, "low": lo, "close": close,
                         "volume": vol, "amount": vol * close,
                         "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100,
                         "name": ["测试"] * n})


def make_df_ratio(kind, n=70, last=10.0):
    """构造每日恒定比率的行情（用于确定性多日边界测试）。up: +15%/日; down: -15%/日。"""
    r = 1.15 if kind == "up" else 0.85
    vals = [last]
    for _ in range(n - 1):
        vals.append(vals[-1] / r)
    vals = list(reversed(vals))     # 升序，last==last，相邻比=r
    rows = []
    for i, c in enumerate(vals):
        prev = vals[i - 1] if i > 0 else c
        if kind == "up":
            o = prev; h = max(c, prev); l = min(c, prev) * 0.99; cl = c
        else:
            o = prev; h = max(c, prev) * 1.01; l = min(c, prev); cl = c
        rows.append((o, h, l, cl))
    dates = [f"2026-{(1 + i // 28) % 12 + 1:02d}-{(i % 28) + 1:02d}" for i in range(n)]
    return pd.DataFrame({"date": dates, "open": [x[0] for x in rows], "high": [x[1] for x in rows],
                         "low": [x[2] for x in rows], "close": [x[3] for x in rows],
                         "volume": [1e6] * n, "amount": [1e7] * n,
                         "pct_chg": pd.Series([x[3] for x in rows]).pct_change().fillna(0).values * 100})


class _R10:
    applies_limit = True
    limit_up_pct = 0.10
    limit_down_pct = 0.10
    rule_id = "test10"


def count_events(db):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT COUNT(*) FROM prediction_events").fetchone()[0]
    except Exception:
        return 0
    finally:
        con.close()


# ================================================= P0-01 多日累计涨跌停边界
def test_multiday_price_limit_bounds(env):
    from app.prediction.models.statistical import baseline as b
    # up: 单日+15% 但规则10% → 单日被夹到+10%；多日复利累计可超过起始日单日涨停
    up = make_df_ratio("up", n=70, last=10.0)
    r1 = b.predict_statistical(up, "600000", mc_sims=1500, horizon_days=1, rule=_R10())
    r5 = b.predict_statistical(up, "600000", mc_sims=1500, horizon_days=5, rule=_R10())
    C = r5["current_close"]
    t1 = r1["targets"]["close"]["p50"] / C
    t5 = r5["targets"]["close"]["p50"] / C
    pmax = r5["path"]["path_max_high"]["p50"] / C
    # 单日严格夹到 +10%（不是 +15%）
    assert abs(t1 - 1.10) < 0.02, "单日未夹到+10%: %s" % t1
    # 多日复利累计 ≈ 1.1^5（证明逐日约束+复利，不是单日边界、也不是 1.15^5 未约束）
    assert abs(t5 - 1.1 ** 5) < 0.03, "T+5 终点非多日复利: %s" % t5
    assert t5 > 1.2, "T+5 终点被错误压回单日边界: %s" % t5
    # 路径最高价可超过起始收盘价的一日涨停价（1.1）
    assert pmax > 1.10, "路径最高价未体现多日累计: %s" % pmax
    # OHLC 联合关系
    for q in ("p10", "p25", "p50", "p75", "p90"):
        t = r5["targets"]
        assert t["low"][q] - 1e-6 <= t["close"][q] <= t["high"][q] + 1e-6

    # down: 单日-15% 夹到 -10%；多日路径最低价可低于起始日单日跌停
    down = make_df_ratio("down", n=70, last=10.0)
    d5 = b.predict_statistical(down, "600000", mc_sims=1500, horizon_days=5, rule=_R10())
    Cd = d5["current_close"]
    et5 = d5["targets"]["close"]["p50"] / Cd
    pmin = d5["path"]["path_min_low"]["p50"] / Cd
    assert abs(et5 - 0.9 ** 5) < 0.03, "T+5 down 终点非多日复利: %s" % et5
    assert pmin < 0.90, "路径最低价未低于起始日单日跌停: %s" % pmin


# ================================================= P1-03 最低佣金保本价独立复算
def test_breakeven_min_commission(env):
    from app.prediction.decision import formulas as F
    cfg = F.TradingCostConfig(cost_status="server_managed_default", commission_rate=0.00025,
                              commission_min=5.0, stamp_tax_rate=0.0005, transfer_fee_rate=0.00001,
                              buy_slippage_rate=0.0005, sell_slippage_rate=0.0005,
                              version="cn_a_share_server_managed_v1", effective_date="2026-01-01")
    for shares, buy in [(100, 1.0), (100, 9.8), (300, 3.3)]:  # 小金额/低成交额触发双边最低佣金
        q = {"p50": buy * 1.05, "p75": buy * 1.08, "p90": buy * 1.12}
        plan = F.build_exit_plan(buy, q, shares, cfg, stop_ref=buy * 0.9, horizon_days=1, trade_date="2026-12-18")
        rc = plan["breakeven_recheck"]
        assert rc["satisfies"] is True, "保本价净收益不得为负: %s" % rc
        assert rc["net_pnl"] >= -1e-6
        assert rc["next_lower_tick_fails"] is True, "保本价非最低合法 tick: %s" % rc
        # 独立用 order_net_pnl 复算
        pnl = F.order_net_pnl(shares, buy, plan["breakeven_sell_price"], cfg)
        assert pnl["valid"] and pnl["net_pnl"] >= -1e-6


# ================================================= P1-04 claim 恢复（store 层）
def test_claim_recovery_store(env):
    from app.prediction.production import store
    key = "k-recover"
    assert store.claim_event(key, "run-A", ttl_sec=3600) is True
    assert store.release_claim(key, "run-A") is True          # 失败后 owner 释放
    assert store.claim_event(key, "run-B", ttl_sec=3600) is True  # 重试重新占位
    store.set_event_id(key, "ev-1")                            # 创建成功
    assert store.claim_event(key, "run-C") is False            # 成功占位不被重复
    assert store.get_claim(key)["event_id"] == "ev-1"          # 成功事件不被删除
    assert store.release_claim(key, "run-X") is False          # 非 owner 不能释放
    # 过期回收
    k2 = "k-expire"
    assert store.claim_event(k2, "run-D", ttl_sec=0) is True
    import time; time.sleep(0.02)
    assert store.claim_event(k2, "run-E", ttl_sec=0) is True   # 过期被回收
    # 并发仅一个获胜
    wins = []
    lk = threading.Lock()
    def w():
        ok = store.claim_event("k-concur", "run-z")
        with lk:
            wins.append(ok)
    ts = [threading.Thread(target=w) for _ in range(8)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert sum(1 for x in wins if x) == 1


# ================================================= P1-04 claim 恢复（producer 层：失败→释放→重试成功）
def test_claim_recovery_producer(env, monkeypatch):
    import app.prediction.prediction_events as pe
    real = pe.create_prediction_event
    state = {"n": 0}
    def flaky(**kw):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("simulated create failure")
        return real(**kw)
    monkeypatch.setattr(pe, "create_prediction_event", flaky)
    from app.prediction.production.producer import produce_events
    df = make_df(pd.date_range(end=ANCHOR, periods=160))
    r1 = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["statistical_mc"],
                        data_provider=lambda s: (df, {"ok": True}))
    assert r1["produced_count"] == 0            # 首次创建失败
    assert count_events(env["db"]) == 0
    r2 = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["statistical_mc"],
                        data_provider=lambda s: (df, {"ok": True}))
    assert r2["produced_count"] == 1            # 重试成功（claim 已释放）
    assert count_events(env["db"]) == 1


# ================================================= P1-05 明细持久化失败 → 状态降级（含 DB）
def test_persist_failure_degrades_status(env, monkeypatch):
    from app.prediction.production import producer, store
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(store, "add_item", boom)
    df = make_df(pd.date_range(end=ANCHOR, periods=160))
    r = producer.produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                                models=["statistical_mc"], data_provider=lambda s: (df, {"ok": True}))
    assert r["status"] in ("partial", "failed"), r["status"]
    assert r["persist_errors"], "持久化失败必须可见"
    db_run = store.get_run(r["prediction_run_id"])
    assert db_run is not None
    assert db_run["status"] in ("partial", "failed"), "数据库运行状态不得为 complete: %s" % db_run["status"]


# ================================================= P1-01 路径信息持久化并恢复
def test_path_persisted_and_recoverable(env):
    import app.prediction.prediction_events as pe
    from app.prediction.production.producer import produce_events
    df = make_df(pd.date_range(end=ANCHOR, periods=160))
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+3"], models=["statistical_mc"],
                   data_provider=lambda s: (df, {"ok": True}))
    evs = pe.list_prediction_events(symbol="600000", horizon="T+3", limit=5)
    assert evs, "应生成 T+3 事件"
    ev = evs[0]
    path = pe.get_event_path(ev)
    meta = pe.get_event_algo_meta(ev)
    assert path and "path_max_high" in path and "path_min_low" in path, "路径极值分布未持久化"
    assert meta and meta.get("algorithm_version"), "算法元数据未持久化"
    assert meta.get("input_data_snapshot_id"), "数据快照未绑定"
    assert pe.get_event_distribution(ev), "终点分布应保留（向后兼容）"
    assert pe.get_event_identity_type(ev) == "STATISTICAL_ALGORITHM"


# ================================================= P1-02 合理买入区间 vs 法定区间语义
def test_buy_range_semantics(env, monkeypatch):
    from app.prediction.decision import estimate_service as es
    df = make_df(pd.date_range(end=ANCHOR, periods=200))
    monkeypatch.setattr(es.em_client, "kline", lambda *a, **k: df.copy())
    monkeypatch.setattr(es.em_client, "spot_by_code", lambda *a, **k: {})
    monkeypatch.setattr(es.em_client, "secid", lambda *a, **k: "1.600000")
    monkeypatch.setattr(es, "_real_quote_time", lambda *a, **k: None)
    p = es.build_center_payload("600000", capital=30000, history_days=60)
    assert p.get("ok"), p
    ov = p["overview"]
    # 合理买入下限：缺入场价值模型 → None（不是法定跌停价）
    assert ov["buy_range_low"] is None
    assert ov.get("buy_range_low_reason"), "应给出暂无模型依据的原因"
    # 法定区间独立显示（非合理买入依据）
    assert ov.get("legal_price_limit_low") is not None
    assert ov.get("legal_price_limit_high") is not None
    # 最高可接受买入价独立
    assert "max_acceptable_buy_price" in ov


# ================================================= P0-02 统计基线可信算法身份
def test_statistical_identity_reasons(env):
    from app.prediction.oos_evaluation import validator as vd
    import app.prediction.prediction_events as pe
    # 完整身份：算法版本 + 数据快照 + 特征版本 + 周期 → 无缺失
    import json as _json
    ev_ok = {"model_identity_type": "STATISTICAL_ALGORITHM", "model_version": "mc_path_v2_h1",
             "input_data_snapshot_id": "ds-1", "feature_version": "fv1", "horizon": "T+1",
             "algo_metadata_json": _json.dumps({"algorithm_version": "mc_path_v2", "code_hash": "0123456789abcdef",
                 "horizon": "T+1", "horizon_days": 1, "seed": 20261214, "mc_sims": 10000})}
    mi_ok = {"model_identity_type": "STATISTICAL_ALGORITHM", "algorithm_version": "mc_path_v2"}
    assert vd._statistical_identity_reasons(ev_ok, mi_ok) == []
    # 缺算法版本/代码身份/数据指纹 → BLOCK
    ev_bad = {"model_identity_type": "STATISTICAL_ALGORITHM", "feature_version": "fv1", "horizon": "T+1"}
    reasons = vd._statistical_identity_reasons(ev_bad, {"model_identity_type": "STATISTICAL_ALGORITHM"})
    assert "baseline_algorithm_version_missing" in reasons
    assert "baseline_input_data_snapshot_missing" in reasons
    # 身份类型推断
    assert pe.get_event_identity_type({"model_name": "statistical_mc"}) == "STATISTICAL_ALGORITHM"
    assert pe.get_event_identity_type({"model_name": "lightgbm", "model_artifact_id": "a1"}) == "PERSISTED_MODEL_ARTIFACT"
