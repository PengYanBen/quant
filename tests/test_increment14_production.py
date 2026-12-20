"""Increment 14 · 真实预测事件生产 / OOS 闭环 —— 单元/集成测试（隔离临时库 + fixture）。

重要：
- fixture 数据（合成 OHLC）仅用于**隔离临时库**，不进入生产证据统计（生产库为 data/prediction.db）。
- 生产模型制品在测试中以 {artifact_purpose: production} 注册为 fixture 制品，仅存在于临时库。
- 覆盖任务书 §九 要求的 18 个测试点。
"""
import sqlite3
import pandas as pd
import numpy as np
import pytest

from app.prediction import config as pconfig
from app.prediction import timeutil
from app.prediction import trading_calendar as tcal


TODAY = timeutil.today_str()
ANCHOR = (pd.Timestamp(TODAY) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- 隔离环境 fixture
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
    md = str(tmp_path / "models")
    monkeypatch.setattr(pconfig, "PREDICTION_DB_PATH", db)
    monkeypatch.setattr(pconfig, "PREDICTION_MODEL_DIR", md)
    # 确定性交易日历（所有自然日，避免联网 akshare）
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", "2027-12-31")]
    tcal.set_calendar_for_test(days, source="test")
    _reset_caches()
    yield {"db": db, "model_dir": md, "days": days}
    tcal._reset_for_test()
    _reset_caches()


# ---------------------------------------------------------------- 工具
def make_df(dates, seed=0, start=10.0, source="eastmoney", adjust="qfq"):
    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]
    n = len(dates)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.01, n)
    close = start * np.cumprod(1 + rets)
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    vol = rng.integers(100000, 1000000, n).astype(float)
    amount = vol * close
    pct = pd.Series(close).pct_change().fillna(0).values * 100
    df = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low,
                       "close": close, "volume": vol, "amount": amount, "pct_chg": pct})
    df.attrs = {"source": source, "adjust": adjust, "data_asof": dates[-1]}
    return df


def reg_artifact(model_name, model_version="v1", feature_version="fvfix", artifact_id=None):
    from app.prediction.models import artifact_registry as ar
    aid = artifact_id or ("art-%s-%s" % (model_name, model_version))
    ar.register_artifact({
        "artifact_id": aid, "model_name": model_name, "model_version": model_version,
        "algorithm_version": "quantile", "feature_version": feature_version,
        "feature_schema_version": feature_version, "artifact_purpose": "production",
        "training_cutoff": "2026-01-01", "training_dataset_fingerprint": "fp-fixture",
        "training_sample_count": 200,
    })
    return aid


def make_model_provider(art_map, feature_version="fvfix"):
    """art_map: {model_name: artifact_id}. 每个模型返回独立（互不相同）的分布。"""
    def _mp(symbol, df, trade_date, horizon, model_name):
        aid = art_map.get(model_name)
        if not aid:
            return {"available": False, "error": "no_production_artifact"}
        cur = float(df["close"].iloc[-1])
        bias = 0.0 if model_name == "lightgbm" else 0.02  # 不同模型不同中心

        def q(x):
            return round(cur * (1 + bias + x), 3)
        targets = {
            "high": {"p10": q(0.00), "p25": q(0.01), "p50": q(0.02), "p75": q(0.03), "p90": q(0.04)},
            "close": {"p10": q(-0.02), "p25": q(-0.01), "p50": q(0.00), "p75": q(0.01), "p90": q(0.02)},
            "low": {"p10": q(-0.04), "p25": q(-0.03), "p50": q(-0.02), "p75": q(-0.01), "p90": q(0.00)},
        }
        return {"available": True, "targets": targets, "model_version": "v1",
                "artifact_id": aid, "feature_version": feature_version}
    return _mp


def count_events(db):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT COUNT(*) FROM prediction_events").fetchone()[0]
    except Exception:
        return 0
    finally:
        con.close()


def list_events(db):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM prediction_events").fetchall()]
    except Exception:
        return []
    finally:
        con.close()


def count_labels(db):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT COUNT(*) FROM multitarget_labels").fetchone()[0]
    except Exception:
        return 0
    finally:
        con.close()


# ============================================================ 1. 生产事件创建
def test_produce_creates_events(env):
    from app.prediction.production.producer import produce_events
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    res = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                         models=["lightgbm"], data_provider=dp, model_provider=mp)
    assert res["produced_count"] == 1
    assert count_events(env["db"]) == 1
    evs = list_events(env["db"])
    assert evs[0]["model_name"] == "lightgbm"
    assert evs[0]["model_artifact_id"] == aid
    assert evs[0]["horizon"] == "T+1"
    assert evs[0]["pred_distribution_json"]


# ============================================================ 2. 无 production 制品 → BLOCKED
def test_blocked_without_production_artifact(env):
    from app.prediction.production.producer import produce_events
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    # 不注册任何制品，使用**真实默认** model_provider → 应 BLOCKED(no_production_artifact)
    res = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                         models=["lightgbm"], data_provider=dp)
    assert res["produced_count"] == 0
    assert res["blocked_count"] == 1
    assert any("no_production_artifact" in (it.get("reason") or "") for it in res["items"])
    assert count_events(env["db"]) == 0


# ============================================================ 3. PIT 不合格 → 不创建
def test_pit_not_acceptable_blocks_event(env):
    from app.prediction.production.producer import produce_events
    aid = reg_artifact("lightgbm")
    # 未来数据泄漏：data_as_of 晚于预测时点 → PIT=blocked → 拒绝创建生产事件
    future = (pd.Timestamp(TODAY) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
    df = make_df(pd.date_range(end=future, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    res = produce_events(["600000"], trade_date=future, horizons=["T+1"],
                         models=["lightgbm"], data_provider=dp, model_provider=mp)
    assert res["produced_count"] == 0
    assert count_events(env["db"]) == 0
    assert any("pit_not_acceptable" in (it.get("reason") or "") for it in res["items"])


# ============================================================ 4/16. 幂等 + 历史不覆盖
def test_idempotent_no_duplicate_and_history_preserved(env):
    from app.prediction.production.producer import produce_events
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    r1 = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                        data_provider=dp, model_provider=mp)
    ev1 = list_events(env["db"])[0]["prediction_event_id"]
    r2 = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                        data_provider=dp, model_provider=mp)
    assert r1["produced_count"] == 1
    assert r2["produced_count"] == 0
    assert r2["skipped_count"] == 1
    assert count_events(env["db"]) == 1
    # 原事件未被覆盖/修改
    assert list_events(env["db"])[0]["prediction_event_id"] == ev1


# ============================================================ 5. 不同模型独立
def test_different_models_independent_events(env):
    from app.prediction.production.producer import produce_events
    a_l = reg_artifact("lightgbm")
    a_x = reg_artifact("xgboost")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": a_l, "xgboost": a_x})
    res = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"],
                         models=["lightgbm", "xgboost"], data_provider=dp, model_provider=mp)
    assert res["produced_count"] == 2
    evs = list_events(env["db"])
    names = {e["model_name"] for e in evs}
    assert names == {"lightgbm", "xgboost"}
    # 两个模型分布不相同（未被简单平均冒充）
    import json
    d = {e["model_name"]: json.loads(e["pred_distribution_json"]) for e in evs}
    assert d["lightgbm"]["close"]["p50"] != d["xgboost"]["close"]["p50"]


# ============================================================ 6. 不同持有周期
def test_different_horizons_events(env):
    from app.prediction.production.producer import produce_events
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    res = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1", "T+3"],
                         models=["lightgbm"], data_provider=dp, model_provider=mp)
    assert res["produced_count"] == 2
    horizons = {e["horizon"] for e in list_events(env["db"])}
    assert horizons == {"T+1", "T+3"}


# ============================================================ 7. 未来交易日计算
def test_future_trading_day_math(env):
    # 注入的确定性日历包含所有自然日
    anchor = "2026-12-20"
    assert tcal.next_trading_day(anchor, 1) == "2026-12-21"
    assert tcal.next_trading_day(anchor, 3) == "2026-12-23"
    assert tcal.prev_trading_day("2026-12-21", 1) == "2026-12-20"
    assert tcal.is_trading_day("2026-12-20") is True


# ============================================================ 8. 标签未成熟 → PENDING
def test_label_pending_when_target_not_reached(env):
    from app.prediction.production.producer import produce_events
    from app.prediction.production.pipeline import mature_events
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+5"], models=["lightgbm"],
                   data_provider=dp, model_provider=mp)
    # 当前数据只到今天，today=TODAY，T+5 目标日未到 → pending
    res = mature_events(symbols=["600000"], horizon_ids=["T+5"], today=TODAY,
                        data_provider=lambda s: (df, {"ok": True}))
    assert res["pending"] >= 1
    assert res["matured"] == 0


# ============================================================ 9. 标签成熟 → 实际价格正确
def test_label_mature_correct_price(env):
    from app.prediction.production.producer import produce_events
    from app.prediction.production.pipeline import mature_events
    from app.prediction import phase1_store as ps
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                   data_provider=dp, model_provider=mp)
    # 构造覆盖 anchor 及未来 10 天的行情（模拟时间推进）
    future_dates = pd.date_range(end=pd.Timestamp(TODAY) + pd.Timedelta(days=10), periods=140)
    fdf = make_df(future_dates, seed=1)
    today_after = (pd.Timestamp(TODAY) + pd.Timedelta(days=11)).strftime("%Y-%m-%d")
    res = mature_events(symbols=["600000"], horizon_ids=["T+1"], today=today_after,
                        data_provider=lambda s: (fdf, {"ok": True}))
    assert res["matured"] == 1
    labels = ps.list_multitarget_labels(symbol="600000", horizon="T+1", status="mature")
    assert labels
    lab = labels[0]
    # 目标日 = anchor + 1 交易日（注入日历=自然日）
    target = (pd.Timestamp(ANCHOR) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    expected = float(fdf.loc[fdf["date"] == target, "close"].iloc[0])
    assert abs(float(lab["target_close"]) - round(expected, 4)) < 1e-2


# ============================================================ 10. 行情缺失 → 不造成熟标签
def test_missing_target_bar_no_mature_label(env):
    from app.prediction.production.producer import produce_events
    from app.prediction.production.pipeline import mature_events
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                   data_provider=dp, model_provider=mp)
    # 构造未来行情但**缺少** T+1 目标日那一根 K 线
    target = (pd.Timestamp(ANCHOR) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(end=pd.Timestamp(TODAY) + pd.Timedelta(days=10), periods=140)]
    dates = [d for d in dates if d != target]
    fdf = make_df(dates, seed=2)
    today_after = (pd.Timestamp(TODAY) + pd.Timedelta(days=11)).strftime("%Y-%m-%d")
    res = mature_events(symbols=["600000"], horizon_ids=["T+1"], today=today_after,
                        data_provider=lambda s: (fdf, {"ok": True}))
    assert res["matured"] == 0
    assert res["failed"] >= 1


# ============================================================ 11. 标签幂等
def test_label_task_idempotent(env):
    from app.prediction.production.producer import produce_events
    from app.prediction.production.pipeline import mature_events
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                   data_provider=dp, model_provider=mp)
    future_dates = pd.date_range(end=pd.Timestamp(TODAY) + pd.Timedelta(days=10), periods=140)
    fdf = make_df(future_dates, seed=3)
    today_after = (pd.Timestamp(TODAY) + pd.Timedelta(days=11)).strftime("%Y-%m-%d")
    mature_events(symbols=["600000"], horizon_ids=["T+1"], today=today_after,
                  data_provider=lambda s: (fdf, {"ok": True}))
    n1 = count_labels(env["db"])
    mature_events(symbols=["600000"], horizon_ids=["T+1"], today=today_after,
                  data_provider=lambda s: (fdf, {"ok": True}))
    n2 = count_labels(env["db"])
    assert n1 == n2 == 1


# ============================================================ 12. OOS 只消费成熟真实标签
def test_oos_only_consumes_mature_labels(env):
    from app.prediction.production.producer import produce_events
    from app.prediction.production.pipeline import mature_events, run_oos
    from app.prediction import phase1_store as ps
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                   data_provider=dp, model_provider=mp)
    future_dates = pd.date_range(end=pd.Timestamp(TODAY) + pd.Timedelta(days=10), periods=140)
    fdf = make_df(future_dates, seed=4)
    today_after = (pd.Timestamp(TODAY) + pd.Timedelta(days=11)).strftime("%Y-%m-%d")
    mature_events(symbols=["600000"], horizon_ids=["T+1"], today=today_after,
                  data_provider=lambda s: (fdf, {"ok": True}))
    # 额外制造一条 pending 标签（T+5，today=TODAY 未到）
    mature_events(symbols=["600000"], horizon_ids=["T+5"], today=TODAY,
                  data_provider=lambda s: (fdf, {"ok": True}))
    all_labels = ps.list_multitarget_labels(symbol="600000")
    mature = [l for l in all_labels if l.get("label_status") == "mature"]
    pending = [l for l in all_labels if l.get("label_status") == "pending"]
    assert mature and pending
    summary = run_oos(symbol="600000")
    # 只考虑成熟标签
    assert summary["labels_considered"] == len(mature)
    # 真实链路无 vendor 发布时间证据 → OOS fail-closed，不会 ELIGIBLE
    assert summary["eligible"] == 0
    assert all(r.get("eligibility_status") != "ELIGIBLE" for r in summary["records"])


# ============================================================ 13. 不同 artifact_id 不混用
def test_oos_repository_isolates_artifact_id(env):
    from app.prediction.oos_evaluation import repository as oosr, schemas as oos
    def mk(eid, aid):
        rec = oos.empty_record()
        rec.update({"evaluation_id": eid, "prediction_event_id": "pe-" + eid, "label_id": "lb-" + eid,
                    "symbol": "600000", "horizon": "T+1", "model_name": "lightgbm",
                    "model_version": "v1", "model_artifact_id": aid,
                    "eligibility_status": oos.BLOCKED, "is_test_fixture": 1})
        oosr.save_evaluation(rec)
    mk("e1", "art-A")
    mk("e2", "art-A")
    mk("e3", "art-B")
    a = oosr.list_evaluations(model_artifact_id="art-A", include_fixtures=True)
    b = oosr.list_evaluations(model_artifact_id="art-B", include_fixtures=True)
    assert {x["evaluation_id"] for x in a} == {"e1", "e2"}
    assert {x["evaluation_id"] for x in b} == {"e3"}


# ============================================================ 14. 样本不足 → 非 ELIGIBLE / INSUFFICIENT
def test_insufficient_samples_not_eligible(env):
    from app.prediction.production.pipeline import build_calibration, run_oos
    # 无制品/无样本 → build_calibration 必为 INSUFFICIENT（不得 VALIDATED）
    r = build_calibration("600000", "T+1", "lightgbm", "v1", feature_version="fvfix")
    assert r.get("status") != "OK"
    assert r.get("status") in ("INSUFFICIENT", "blocked")
    # 空库 OOS 评价 → eligible 0
    s = run_oos(symbol="600000")
    assert s["eligible"] == 0


# ============================================================ 15. 三阶段失败状态传播
def test_three_stage_failure_propagation(env):
    from app.prediction.production.producer import produce_events
    from app.prediction.production.pipeline import mature_events, run_oos
    # 行情获取失败 → 生产 blocked
    def bad_dp(sym):
        return None, {"ok": False, "reason": "market_unavailable"}
    res = produce_events(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                        data_provider=bad_dp)
    assert res["produced_count"] == 0 and res["blocked_count"] == 1
    # 无事件 → 成熟无输入
    mat = mature_events(symbols=["600000"], today=TODAY, data_provider=bad_dp)
    assert mat["matured"] == 0
    # 无成熟标签 → OOS 0
    oos = run_oos(symbol="600000")
    assert oos["labels_considered"] == 0 and oos["eligible"] == 0


# ============================================================ 17. 调度：非交易日跳过 + 断点续跑
def test_scheduler_non_trading_day_and_resume(env):
    from app.prediction.production import scheduler
    aid = reg_artifact("lightgbm")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": aid})
    # 非交易日：把日历改成不含该日期
    tcal.set_calendar_for_test(["2026-12-18", "2026-12-21", "2026-12-22"], source="test")
    res = scheduler.run_daily(["600000"], trade_date="2026-12-19", horizons=["T+1"],
                              models=["lightgbm"], force=False, data_provider=dp,
                              model_provider=mp, do_maturity=False, do_oos=False)
    assert res["status"] == "skipped"
    # 恢复完整日历；断点续跑：连跑两次，第二次幂等跳过
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", "2027-12-31")]
    tcal.set_calendar_for_test(days, source="test")
    r1 = scheduler.run_daily(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                             force=True, data_provider=dp, model_provider=mp,
                             do_maturity=False, do_oos=False)
    r2 = scheduler.run_daily(["600000"], trade_date=ANCHOR, horizons=["T+1"], models=["lightgbm"],
                             force=True, data_provider=dp, model_provider=mp,
                             do_maturity=False, do_oos=False)
    assert r1["production"]["produced_count"] == 1
    assert r2["production"]["produced_count"] == 0
    assert r2["production"]["skipped_count"] == 1
    assert count_events(env["db"]) == 1


# ============================================================ 18. 生产状态统计与实际一致
def test_status_matches_db(env):
    from app.prediction.production.producer import produce_events
    from app.prediction.production.status import status_report
    a_l = reg_artifact("lightgbm")
    a_x = reg_artifact("xgboost")
    df = make_df(pd.date_range(end=ANCHOR, periods=130))
    dp = lambda sym: (df, {"ok": True})
    mp = make_model_provider({"lightgbm": a_l, "xgboost": a_x})
    produce_events(["600000", "000001"], trade_date=ANCHOR, horizons=["T+1"],
                   models=["lightgbm", "xgboost"], data_provider=dp, model_provider=mp)
    rep = status_report()
    db_events = list_events(env["db"])
    assert rep["prediction_events_total"] == len(db_events) == 4
    from collections import Counter
    c = Counter(e["model_name"] for e in db_events)
    assert rep["events_by_model"] == dict(c)
    assert rep["events_by_horizon"] == {"T+1": 4}
