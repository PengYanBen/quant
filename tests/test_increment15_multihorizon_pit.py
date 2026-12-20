"""Increment 15 回归测试：多周期预测修复 + PIT 用途隔离 + 调度/去重 + 成本/整手。

覆盖任务书 §九 关键点（隔离临时库 + fixture，不入生产统计）：
- T+1/T+3/T+5 统计预测各自正确、不复用；(2) 不支持周期明确拒绝；(3) 不同周期不复用错误分布；
- (4)(5) PIT 历史回看 vs 正式生产用途隔离，历史非严格不进入正式决策；
- (10)(11) 双边成本/滑点、A股整手约束；(16) 调度阶段失败状态传播；(17) 持久化失败可见；
- (18) 并发生产不重复创建相同事件；(20) 历史数据不被覆盖。
真实生产模型/真实 OOS 相关点由真实运行验收报告承担；此处用 fixture 明确标记。
"""
import sqlite3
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
    monkeypatch.setattr(pconfig, "PREDICTION_MC_SIMS", 1500)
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
                         "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100})


def count_events(db):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT COUNT(*) FROM prediction_events").fetchone()[0]
    except Exception:
        return 0
    finally:
        con.close()


def list_events(db):
    con = sqlite3.connect(db); con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM prediction_events").fetchall()]
    except Exception:
        return []
    finally:
        con.close()


# ======================================================= §三 多周期正确性
def test_multihorizon_baseline_distinct(env):
    from app.prediction.models.statistical import baseline as b
    df = make_df(pd.date_range(end=ANCHOR, periods=180))
    r1 = b.predict_statistical(df, "600000", mc_sims=2000, horizon_days=1)
    r3 = b.predict_statistical(df, "600000", mc_sims=2000, horizon_days=3)
    r5 = b.predict_statistical(df, "600000", mc_sims=2000, horizon_days=5)
    assert (r1["meta"]["horizon_days"], r3["meta"]["horizon_days"], r5["meta"]["horizon_days"]) == (1, 3, 5)
    # 独立随机过程
    seeds = {r1["meta"]["seed"], r3["meta"]["seed"], r5["meta"]["seed"]}
    assert len(seeds) == 3
    # 分布不复用
    assert r1["targets"] != r3["targets"] and r3["targets"] != r5["targets"]
    # 多步路径模拟有持有期路径极值分布
    assert "path" in r3 and "path_max_high" in r3["path"] and "path_min_low" in r3["path"]
    assert "path" in r5
    # 波动随周期扩大（一般性质）
    s1 = r1["targets"]["close"]["p90"] - r1["targets"]["close"]["p10"]
    s5 = r5["targets"]["close"]["p90"] - r5["targets"]["close"]["p10"]
    assert s5 > s1


def test_unsupported_horizon_rejected(env):
    from app.prediction.production.producer import _validate_horizons, produce_events
    with pytest.raises(ValueError):
        _validate_horizons(["T+999"])
    df = make_df(pd.date_range(end=ANCHOR, periods=180))
    with pytest.raises(ValueError):
        produce_events(["600000"], trade_date=ANCHOR, horizons=["T+999"],
                       models=["statistical_mc"], data_provider=lambda s: (df, {"ok": True}))


def test_producer_multihorizon_events_not_reused(env):
    """生产层：同一股票同一预测日的 T+1 与 T+3 statistical_mc 事件来自各自周期计算，不复用。"""
    from app.prediction.production.producer import produce_events
    df = make_df(pd.date_range(end=ANCHOR, periods=180))
    dp = lambda s: (df, {"ok": True})
    # 使用默认 model_provider（统计基准按 horizon 真实计算）
    res = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1", "T+3"],
                         models=["statistical_mc"], data_provider=dp, days=None)
    assert res["produced_count"] == 2, res.get("items")
    evs = list_events(env["db"])
    mv = {e["horizon"]: e["model_version"] for e in evs}
    assert mv["T+1"] == "mc_single_v1_h1"
    assert mv["T+3"] == "mc_path_v2_h3"
    dist = {e["horizon"]: e["pred_distribution_json"] for e in evs}
    assert dist["T+1"] != dist["T+3"], "T+1/T+3 分布复用！"


# ======================================================= §四 PIT 用途隔离
def test_usage_of_mapping():
    from app.prediction import prediction_events as pe
    assert pe._usage_of(pe.PIT_STRICT) == pe.USAGE_STRICT == "STRICT_PRODUCTION"
    assert pe._usage_of(pe.PIT_FORWARD) == pe.USAGE_FORWARD == "FORWARD_OBSERVED"
    assert pe._usage_of(pe.PIT_HISTORICAL) == pe.USAGE_HISTORICAL == "HISTORICAL_REPLAY"
    assert pe._usage_of(pe.PIT_BLOCKED) == pe.USAGE_HISTORICAL


def test_historical_event_marked_and_excluded_from_formal(env):
    """历史非 PIT 数据产生的事件 usage_purpose=HISTORICAL_REPLAY，且被正式决策候选过滤。"""
    from app.prediction.production.producer import produce_events
    from app.prediction.decision import estimate_service as es
    df = make_df(pd.date_range(end=ANCHOR, periods=180))
    dp = lambda s: (df, {"ok": True})
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                   models=["statistical_mc"], data_provider=dp)
    evs = list_events(env["db"])
    assert len(evs) == 1
    assert evs[0]["pit_status"] == "historical_non_pit"
    assert evs[0]["usage_purpose"] == "HISTORICAL_REPLAY"
    # 正式决策候选过滤：历史回看事件被剔除
    from app.prediction import prediction_events as pe
    full = pe.get_prediction_event(evs[0]["prediction_event_id"])
    assert es._is_historical_replay(full) is True
    assert es._select_valid_event([full], analysis_date=TODAY) is None


# ======================================================= §七 调度 / 持久化 / 去重
def test_scheduler_status_propagation(env):
    from app.prediction.production import scheduler
    # 行情失败 → 生产 blocked → 整体非 complete
    def bad_dp(s):
        return None, {"ok": False, "reason": "market_unavailable"}
    res = scheduler.run_daily(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                              models=["statistical_mc"], force=True, do_maturity=False,
                              do_oos=False, data_provider=bad_dp)
    assert res["status"] in ("blocked", "failed", "partial")
    assert res["phases"]["production"] == "blocked"


def test_scheduler_calendar_unavailable_blocks(env, monkeypatch):
    from app.prediction.production import scheduler

    def boom(*a, **k):
        raise RuntimeError("calendar down")
    monkeypatch.setattr(tcal, "is_trading_day", boom)
    res = scheduler.run_daily(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                              models=["statistical_mc"], force=False)
    assert res["status"] == "blocked"
    assert res["phases"]["production"] == "blocked"


def test_persistence_failure_visible(env, monkeypatch):
    from app.prediction.production import producer, store
    df = make_df(pd.date_range(end=ANCHOR, periods=180))

    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(store, "add_item", boom)
    res = producer.produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                                  models=["statistical_mc"], data_provider=lambda s: (df, {"ok": True}))
    assert res["persist_errors"], "持久化失败必须可见（persist_errors 非空）"


def test_concurrent_claim_exactly_one_winner(env):
    from app.prediction.production import store
    winners = []
    lock = threading.Lock()

    def worker():
        ok = store.claim_event("same-key", "run-x")
        with lock:
            winners.append(ok)
    ts = [threading.Thread(target=worker) for _ in range(8)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert sum(1 for w in winners if w) == 1, "并发 claim 必须恰好一个获胜，避免重复创建"


def test_concurrent_produce_no_duplicate_event(env):
    from app.prediction.production.producer import produce_events
    df = make_df(pd.date_range(end=ANCHOR, periods=180))
    dp = lambda s: (df, {"ok": True})

    def worker():
        try:
            produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                           models=["statistical_mc"], data_provider=dp)
        except Exception:
            pass
    ts = [threading.Thread(target=worker) for _ in range(5)]
    for t in ts: t.start()
    for t in ts: t.join()
    # 并发生产不得产生重复事件
    assert count_events(env["db"]) <= 1


def test_idempotent_no_overwrite(env):
    from app.prediction.production.producer import produce_events
    df = make_df(pd.date_range(end=ANCHOR, periods=180))
    dp = lambda s: (df, {"ok": True})
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["statistical_mc"], data_provider=dp)
    ev1 = list_events(env["db"])[0]["prediction_event_id"]
    r2 = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["statistical_mc"], data_provider=dp)
    assert r2["produced_count"] == 0 and r2["skipped_count"] == 1
    assert count_events(env["db"]) == 1
    assert list_events(env["db"])[0]["prediction_event_id"] == ev1


# ======================================================= 成本 / 整手（§五/§九 10,11）
def test_round_lot_ashare(env):
    from app.prediction.decision import formulas as F
    assert F.round_lot(150, 100) == 100
    assert F.round_lot(99, 100) == 0
    assert F.round_lot(250, 100) == 200
    assert F.round_lot(1000, 100) == 1000


def test_double_side_cost_and_slippage(env):
    from app.prediction.decision import formulas as F
    cfg = F.TradingCostConfig(cost_status="server_managed_default", commission_rate=0.00025,
                              commission_min=5.0, stamp_tax_rate=0.0005, transfer_fee_rate=0.00001,
                              buy_slippage_rate=0.0005, sell_slippage_rate=0.0005,
                              version="cn_a_share_server_managed_v1", effective_date="2026-01-01")
    shares = 1000; buy = 10.0; sell = 11.0
    pnl = F.order_net_pnl(shares, buy, sell, cfg)
    assert pnl.get("valid") is True
    gross = (sell - buy) * shares
    assert abs(pnl["gross_pnl"] - gross) < 1e-6
    # 净收益 < 毛收益（双边成本+印花税+滑点）
    assert pnl["net_pnl"] < pnl["gross_pnl"]
    assert pnl["net_return"] < (sell / buy - 1.0)
