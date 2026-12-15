"""P2 批次2 修复的 fixture 回归测试。

覆盖：P2-02 校准状态、P2-03 math_features window、P2-04 持久化指纹、
      P2-05 并发去重、P2-06 compare rolling_refit、P2-09 execution_status/result_quality、
      P1-04 CORS/监听安全。
不依赖外部 API 或 ML 库（lightgbm/xgboost 等）。
"""
import os
import json
import tempfile
import sqlite3
import threading
import time

import numpy as np
import pandas as pd
import pytest


# ============================ P2-02：校准状态 ============================

class TestP202CalibrationState:
    """校准元数据列 + get_calibration_state TTL/版本/样本检查。"""

    def _make_db(self, tmp_path):
        """创建临时预测 DB 并初始化表结构。"""
        from app.prediction import config as pred_config
        from app.prediction import repository
        db_path = str(tmp_path / "test_pred.db")
        pred_config.PREDICTION_DB_PATH = db_path
        repository._inited[0] = False  # 强制重新初始化
        repository.init_db()
        return db_path, repository

    def test_calibration_table_has_metadata_columns(self, tmp_path):
        """校准表应包含 P2-02 新增的 7 个元数据列。"""
        db_path, repo = self._make_db(tmp_path)
        conn = sqlite3.connect(db_path)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(calibration)").fetchall()]
        conn.close()
        for expected in ("calibration_asof", "window_start", "window_end",
                         "data_source", "adjust", "model_version", "feature_version"):
            assert expected in cols, "校准表缺少列 %s" % expected

    def test_get_calibration_state_no_record(self, tmp_path):
        """无校准记录时返回 ok=False, reason=no_calibration。"""
        db_path, repo = self._make_db(tmp_path)
        qmap, meta, ok, reason = repo.get_calibration_state(
            "600519", model_version="v1", feature_version="fv1",
            max_age_days=30, min_samples=20)
        assert ok is False
        assert reason == "no_calibration"
        assert qmap == {}


# ============================ P2-03：math_features window ============================

class TestP203MathFeaturesWindow:
    """_fit_point 应接受 window 参数，不再硬编码 250。"""

    def test_fit_point_accepts_window_param(self):
        from app.prediction.models.math_features import _fit_point
        # 用小数据集验证 window 参数传递不报错
        rng = np.random.default_rng(42)
        n = 300
        ret = rng.normal(0, 0.02, n)
        close = 50.0 * np.exp(np.cumsum(ret))
        df = pd.DataFrame({
            "date": pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n),
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": 1e6, "amount": close * 1e6,
        })
        # window=100 不应报错（之前硬编码 250）
        logret = np.diff(np.log(close))
        result = _fit_point(logret, window=100)
        assert isinstance(result, dict)
        assert "mf_hmm_mapping_similarity" in result

    def test_build_math_features_passes_window(self):
        from app.prediction.models import math_features
        rng = np.random.default_rng(42)
        n = 300
        ret = rng.normal(0, 0.02, n)
        close = 50.0 * np.exp(np.cumsum(ret))
        df = pd.DataFrame({
            "date": pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n),
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": 1e6, "amount": close * 1e6,
        })
        calls = []
        original = math_features._fit_point

        def fake_fit(logret, window=250, previous_profile=None):
            calls.append(window)
            return dict(math_features._NAN)

        math_features._fit_point = fake_fit
        try:
            mdf = math_features.build_math_features(df, step=20, window=100)
        finally:
            math_features._fit_point = original
        assert mdf is not None
        assert calls
        assert set(calls) <= {100}
        assert "mf_hmm_mapping_similarity" in mdf.columns


# ============================ P2-04：持久化指纹 ============================

class TestP204PersistenceFingerprint:
    """build_fingerprint 应生成确定性 SHA-256 指纹。"""

    def test_fingerprint_deterministic(self):
        from app.prediction.models.persistence import build_fingerprint
        fp1, comp1 = build_fingerprint("lightgbm", data_asof="2026-01-01",
                                        n_rows=500, source="eastmoney", adjust="qfq")
        fp2, comp2 = build_fingerprint("lightgbm", data_asof="2026-01-01",
                                        n_rows=500, source="eastmoney", adjust="qfq")
        assert fp1 == fp2, "相同参数应生成相同指纹"
        assert len(fp1) == 64, "SHA-256 指纹应为 64 字符"

    def test_fingerprint_differs_on_change(self):
        from app.prediction.models.persistence import build_fingerprint
        fp1, _ = build_fingerprint("lightgbm", data_asof="2026-01-01",
                                    n_rows=500, source="eastmoney", adjust="qfq")
        fp2, _ = build_fingerprint("xgboost", data_asof="2026-01-01",
                                    n_rows=500, source="eastmoney", adjust="qfq")
        assert fp1 != fp2, "不同 kind 应生成不同指纹"

    def test_fingerprint_components_returned(self):
        from app.prediction.models.persistence import build_fingerprint
        fp, comp = build_fingerprint("lightgbm", data_asof="2026-01-01",
                                      n_rows=500, source="eastmoney", adjust="qfq")
        assert isinstance(comp, dict)
        assert "kind" in comp
        assert comp["kind"] == "lightgbm"

    def test_fingerprint_changes_when_history_content_changes(self):
        from app.prediction.models.persistence import build_fingerprint
        base = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=3),
            "open": [10.0, 10.1, 10.2],
            "high": [10.5, 10.6, 10.7],
            "low": [9.5, 9.6, 9.7],
            "close": [10.2, 10.3, 10.4],
            "volume": [100.0, 101.0, 102.0],
            "amount": [1000.0, 1010.0, 1020.0],
        })
        changed = base.copy()
        changed.loc[1, "close"] = 11.1
        fp1, comp1 = build_fingerprint("lightgbm", data_asof="2026-01-03",
                                       n_rows=3, source="eastmoney", adjust="qfq", df=base)
        fp2, comp2 = build_fingerprint("lightgbm", data_asof="2026-01-03",
                                       n_rows=3, source="eastmoney", adjust="qfq", df=changed)
        assert fp1 != fp2
        assert comp1["data_digest"] != comp2["data_digest"]


# ============================ P2-05：并发去重 ============================

class TestP205EnqueueDedup:
    """_enqueue 应对相同参数原子去重，不同参数各自创建。"""

    def test_dedup_same_key(self):
        from app.prediction import service
        # 重置内部状态
        service._active.clear()
        service._sem = threading.BoundedSemaphore(service._CAP)

        call_count = [0]

        def fake_fn(*args, **kwargs):
            call_count[0] += 1
            time.sleep(0.05)
            return {"ok": True}

        # 同参提交两次应返回相同 task_id
        tid1 = service._enqueue("test", ("A",), fake_fn)
        tid2 = service._enqueue("test", ("A",), fake_fn)
        assert tid1 == tid2, "相同参数应返回相同 task_id（去重）"

        # 等待任务完成
        time.sleep(0.2)
        assert call_count[0] == 1, "去重应只执行一次"

    def test_different_keys_separate(self):
        from app.prediction import service
        service._active.clear()
        service._sem = threading.BoundedSemaphore(service._CAP)

        def fake_fn(*args, **kwargs):
            return {"ok": True}

        tid1 = service._enqueue("test", ("A",), fake_fn)
        tid2 = service._enqueue("test", ("B",), fake_fn)
        assert tid1 != tid2, "不同参数应返回不同 task_id"


# ============================ P2-06：compare rolling_refit ============================

class TestP206CompareRefitInterval:
    """run_compare 应接受 refit_interval 参数并标注策略。"""

    def test_run_compare_signature(self):
        import inspect
        from app.prediction.backtest.compare import run_compare
        sig = inspect.signature(run_compare)
        assert "refit_interval" in sig.parameters, "run_compare 应有 refit_interval 参数"

    def test_config_has_refit_interval(self):
        from app.prediction import config
        assert hasattr(config, "PREDICTION_COMPARE_REFIT_INTERVAL")

    def test_service_passes_refit_interval(self):
        import inspect
        from app.prediction import service
        sig = inspect.signature(service.start_compare_task)
        assert "refit_interval" in sig.parameters, "start_compare_task 应有 refit_interval 参数"

    def test_refit_trains_before_prediction_and_records_skip(self, monkeypatch):
        from app.prediction.backtest import compare
        n = 100
        close = np.linspace(100, 110, n)
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=n),
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": 1e6, "amount": close * 1e6,
        })
        df.attrs.update({"source": "eastmoney", "adjust": "qfq"})
        monkeypatch.setattr(compare.data_adapter, "load_history",
                            lambda code: (df, type("Q", (), {"ok": True})()))
        monkeypatch.setattr(compare.repository, "save_backtest", lambda *args, **kwargs: None)

        train_calls = []
        def fake_fit(sub, kind):
            train_calls.append((kind, len(sub)))
            return {"kind": kind}

        import app.prediction.models.machine_learning.gbdt as gbdt
        monkeypatch.setattr(gbdt, "fit_models", fake_fit)

        prediction_calls = []
        def fake_predict(sub, code, **kwargs):
            prediction_calls.append(kwargs["ml_models"])
            if len(prediction_calls) == 1:
                raise RuntimeError("injected prediction failure")
            return ({
                "statistical_mc": {"available": True, "targets": {
                    t: {"p50": float(sub["close"].iloc[-1])} for t in ("high", "low", "close")
                }, "baselines": {}},
            }, float(sub["close"].iloc[-1]))

        monkeypatch.setattr(compare.runner, "predict_equity_bundle", fake_predict)
        out = compare.run_compare("600519", days=5, mc_sims=100, refit_interval=2)
        window = out["metrics"]["_window"]
        assert window["planned_days"] == window["attempted_days"]
        assert window["succeeded_days"] + window["skipped_count"] == window["planned_days"]
        assert window["skipped_days"][0]["category"] == "prediction_error"
        assert len(train_calls) == 6


# ============================ P2-09：execution_status / result_quality ============================

class TestP209ExecutionStatus:
    """compare/walk_forward 返回应包含 execution_status 和 result_quality。"""

    def test_compare_return_fields(self, monkeypatch):
        """行为测试：run_compare 实际返回 execution_status/result_quality 和覆盖率。"""
        from app.prediction.backtest import compare
        n = 110
        ret = np.linspace(100, 120, n)
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=n),
            "open": ret, "high": ret * 1.01, "low": ret * 0.99, "close": ret,
            "volume": 1e6, "amount": ret * 1e6,
        })
        df.attrs.update({"source": "eastmoney", "adjust": "qfq"})

        monkeypatch.setattr(compare.data_adapter, "load_history",
                            lambda code: (df, type("Q", (), {"ok": True})()))
        monkeypatch.setattr(compare.repository, "save_backtest", lambda *args, **kwargs: None)
        monkeypatch.setattr(compare.runner, "predict_equity_bundle", lambda sub, code, **kw: ({
            "statistical_mc": {"available": True, "targets": {
                t: {"p50": float(sub["close"].iloc[-1])} for t in ("high", "low", "close")
            }, "baselines": {}},
        }, float(sub["close"].iloc[-1])))
        out = compare.run_compare("600519", days=10, mc_sims=100)
        assert "execution_status" in out
        assert "result_quality" in out
        assert "planned_days" in out["metrics"]["_window"]

    def test_walk_forward_return_fields(self):
        from app.prediction.backtest import walk_forward
        import inspect
        src = inspect.getsource(walk_forward.run_backtest)
        assert "execution_status" in src, "run_backtest 应输出 execution_status"
        assert "result_quality" in src, "run_backtest 应输出 result_quality"


# ============================ P2-07：math_feature_compare ============================

class TestP207MathFeatureCompare:
    """math_feature_compare 默认不回退 synthetic，需 --allow-synthetic。"""

    def test_build_df_rejects_no_code_no_synthetic(self):
        """无 --code 且无 --allow-synthetic 时应返回错误。"""
        from scripts.math_feature_compare import build_df
        class Args:
            code = ""
            rows = 520
            allow_synthetic = False
        df, is_real, err = build_df(Args())
        assert df is None, "无 code 且无 allow_synthetic 应返回 None"
        assert err is not None, "应返回错误原因"
        assert "synthetic" in err.lower() or "真实" in err

    def test_build_df_allows_synthetic(self):
        """--allow-synthetic 时应返回合成数据。"""
        from scripts.math_feature_compare import build_df
        class Args:
            code = ""
            rows = 520
            allow_synthetic = True
        df, is_real, err = build_df(Args())
        assert df is not None, "allow_synthetic 应返回合成数据"
        assert is_real is False
        assert err is None

    def test_build_df_accepts_tencent_source(self):
        """build_df 应接受 tencent qfq 作为可信源（不只 eastmoney）。"""
        from scripts.math_feature_compare import build_df
        # 验证 build_df 代码中包含 tencent 接受逻辑
        import inspect
        src = inspect.getsource(build_df)
        assert "tencent" in src, "build_df 应接受 tencent qfq 作为可信源"


# ============================ P1-04：CORS / 监听安全 ============================

class TestP104CorsSecurity:
    """CORS 白名单可配置，默认不允 *；run.sh 默认 127.0.0.1。"""

    def test_main_cors_not_wildcard_by_default(self):
        """main.py 中 CORS 不应硬编码 allow_origins=['*']。"""
        with open("app/main.py", encoding="utf-8") as f:
            src = f.read()
        assert 'allow_origins=["*"]' not in src, "CORS 不应硬编码 *（P1-04）"
        assert "_cors_origins" in src, "应有可配置 CORS 白名单逻辑"

    def test_run_sh_default_localhost(self):
        """run.sh 默认监听 127.0.0.1，不暴露 0.0.0.0。"""
        with open("run.sh", encoding="utf-8") as f:
            src = f.read()
        assert "127.0.0.1" in src, "run.sh 应默认 127.0.0.1"
        # HOST 环境变量可覆盖
        assert "HOST" in src, "run.sh 应支持 HOST 环境变量覆盖"

    def test_env_example_documents_cors(self):
        """.env.example 应包含 CORS_ORIGINS 说明。"""
        with open(".env.example", encoding="utf-8") as f:
            src = f.read()
        assert "CORS_ORIGINS" in src, ".env.example 应包含 CORS_ORIGINS 说明"
        assert "HOST" in src, ".env.example 应包含 HOST 说明"
        assert "API_AUTH_ENABLED" in src
        assert "API_AUTH_TOKEN" in src


# ============================ P2-01：920 板块识别 ============================

class TestP201Board920:
    """920 开头代码应识别为北交所板块。"""

    def test_board_of_920(self):
        from app.prediction.security_status import board_of
        assert board_of("920001") == "bse", "920 开头应识别为北交所(bse)"

    def test_secid_920(self):
        from app.em_client import secid
        s = secid("920001")
        assert "920001" in s, "secid 应包含 920 代码"
