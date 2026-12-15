"""预测中心重构（P2-01）后端 API 集成测试。

覆盖本轮新增/依赖的接口契约，确保前端所需字段真实存在：
- /multi-horizon/records（预测记录）
- /multi-horizon/pending（实际兑现·未到期/待重试）
- 路由已注册
不依赖网络：直接构造 mh 快照库并调用路由处理函数。
"""
import os
import sys

import pytest

os.environ.setdefault("PREDICTION_ENABLED", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture
def db(tmp_path, monkeypatch):
    from app.prediction import config as pcfg, mh_repository, repository
    monkeypatch.setattr(pcfg, "PREDICTION_DB_PATH", str(tmp_path / "p.db"))
    mh_repository._inited[0] = False
    repository._inited[0] = False
    mh_repository.init_mh_tables()
    yield
    mh_repository._inited[0] = False
    repository._inited[0] = False


def _save(mh_repository, **over):
    base = dict(
        run_id="run-test", symbol="600519", name="贵州茅台", base_date="2026-12-10",
        horizon="T+5", trading_days=5, target_date="2026-12-17",
        model_name="historical_return_baseline", model_version="v1", data_fingerprint="fp-a",
        expected_return=0.02, predicted_target_price=100.0, ret_lower=-0.03, ret_upper=0.07,
        prob_up=0.6, prob_down=0.3, prob_flat=0.1, confidence_score=0.55,
        model_status="ok", calibration_status="nominal_p10_p90", calibration_applied=0,
        is_strict_backtest=0, prediction_mode="current_model_replay",
        payload={"horizon": over.get("horizon", "T+5"), "model_status": "ok"},
    )
    base.update(over)
    return mh_repository.save_prediction(base)


def test_routes_registered():
    from app.prediction import multi_horizon_api
    paths = {r.path for r in multi_horizon_api.router.routes}
    assert "/multi-horizon/records" in paths
    assert "/multi-horizon/pending" in paths


class TestRecordsEndpoint:
    def test_records_returns_items_with_fields(self, db):
        from app.prediction import mh_repository, multi_horizon_api
        _save(mh_repository)
        res = multi_horizon_api.mh_records()
        assert res["ok"] is True
        assert res["total"] >= 1
        assert res["items"], "预测记录应至少返回一条"
        it = res["items"][0]
        for k in ("prediction_id", "symbol", "horizon", "base_date", "target_date",
                  "expected_return", "prob_up", "prediction_mode", "created"):
            assert k in it, "预测记录缺少字段 %s" % k

    def test_records_filter_by_symbol(self, db):
        from app.prediction import mh_repository, multi_horizon_api
        _save(mh_repository, symbol="600519", data_fingerprint="a")
        _save(mh_repository, symbol="000858", name="五粮液", horizon="T+1", data_fingerprint="b")
        res = multi_horizon_api.mh_records(symbol="000858")
        assert res["items"] and all(it["symbol"] == "000858" for it in res["items"])


class TestPendingEndpoint:
    def test_pending_lists_unsettled_prediction(self, db):
        from app.prediction import mh_repository, multi_horizon_api
        _save(mh_repository, symbol="000858", horizon="T+1", target_date="2026-12-11", data_fingerprint="p1")
        res = multi_horizon_api.mh_pending()
        assert res["ok"] is True
        assert res["count"] >= 1
        assert any(p["symbol"] == "000858" for p in res["pending"])
        row = [p for p in res["pending"] if p["symbol"] == "000858"][0]
        for k in ("symbol", "horizon", "base_date", "target_date", "prediction_mode"):
            assert k in row
