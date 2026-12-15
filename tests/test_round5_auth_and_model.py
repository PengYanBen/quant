"""第五轮代码审查（round5）回归测试。

覆盖：
  - R5-P1-01 启动安全（app/server.py 受控入口 subprocess 集成测试）
  - R5-P1-02 网页认证（真实 HTTP TestClient：401/正确 token/会话登录/CSRF/OPTIONS/非 API 页面）
  - R5-P1-03 共形校准 fail-closed（缺规则/缺现价/finalize 异常/各板块边界）
  - R5-P2-01 数据摘要含 pct_chg 且失败 fail-closed
  - R5-P2-02 特征实现哈希纳入指纹
  - R5-P2-03 Compare 训练失败透明化 + result_quality 降级
  - R5-P2-04 HMM mapping_similarity（首拟合 NaN，列已改名）
  - R5-P2-08 任务去重 key 规范化 JSON + SHA-256（保留类型、规避碰撞）

不依赖外部网络；ML 相关若缺依赖会被跳过或以 NaN 体现（不伪造）。
"""
import os
import sys
import subprocess

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ==================================================================
# R5-P1-02：API 认证真实 HTTP 集成测试（TestClient）
# ==================================================================
def _client():
    from fastapi.testclient import TestClient
    import app.main as m
    return TestClient(m.app)


class TestApiAuthIntegration:
    def test_auth_disabled_allows(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "0")
        r = _client().get("/api/strategies")
        assert r.status_code == 200

    def test_auth_enabled_no_token_401(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        assert _client().get("/api/strategies").status_code == 401

    def test_auth_enabled_wrong_token_401(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        r = _client().get("/api/strategies", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401

    def test_auth_enabled_correct_bearer_ok(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        r = _client().get("/api/strategies", headers={"Authorization": "Bearer s3cret-token"})
        assert r.status_code == 200

    def test_login_session_flow(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        c = _client()
        assert c.get("/api/strategies").status_code == 401     # 未登录
        r = c.post("/api/auth/login", json={"token": "s3cret-token"})
        assert r.status_code == 200 and r.json().get("ok") is True
        assert c.get("/api/strategies").status_code == 200      # 会话 Cookie 生效
        c.post("/api/auth/logout")
        assert c.get("/api/strategies").status_code == 401      # 登出后失效

    def test_login_wrong_token_401(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        r = _client().post("/api/auth/login", json={"token": "nope"})
        assert r.status_code == 401

    def test_auth_status_endpoint(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        c = _client()
        j = c.get("/api/auth/status").json()
        assert j["auth_required"] is True and j["authenticated"] is False
        c.post("/api/auth/login", json={"token": "s3cret-token"})
        j2 = c.get("/api/auth/status").json()
        assert j2["authenticated"] is True

    def test_non_api_page_not_blocked(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        # 页面壳不受 Bearer 中间件拦截（数据仍由受保护的 /api/* 提供）
        assert _client().get("/").status_code == 200

    def test_options_preflight_not_401(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        r = _client().options(
            "/api/strategies",
            headers={"Origin": "http://127.0.0.1:8080",
                     "Access-Control-Request-Method": "GET"})
        assert r.status_code != 401

    def test_csrf_origin_mismatch_403(self, monkeypatch):
        monkeypatch.setenv("API_AUTH_ENABLED", "1")
        monkeypatch.setenv("API_AUTH_TOKEN", "s3cret-token")
        r = _client().post(
            "/api/trade/order",
            headers={"Authorization": "Bearer s3cret-token", "Origin": "http://evil.example"},
            json={"side": "buy", "code": "600000", "qty": 1, "price": 1})
        assert r.status_code == 403   # 中间件在进入 handler 前拒绝，不会写入交易


# ==================================================================
# R5-P1-01：启动入口安全校验（真实 subprocess 跑 app.server）
# ==================================================================
class TestStartupValidation:
    def _run(self, args, env_extra):
        env = dict(os.environ)
        env.update(env_extra)
        return subprocess.run([sys.executable, "-m", "app.server"] + args,
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)

    def test_refuse_nonloopback_without_auth(self):
        r = self._run(["--host", "0.0.0.0", "--check-only"],
                      {"API_AUTH_ENABLED": "0", "API_AUTH_TOKEN": ""})
        assert r.returncode != 0
        assert "拒绝" in (r.stdout + r.stderr)

    def test_refuse_nonloopback_auth_empty_token(self):
        r = self._run(["--host", "0.0.0.0", "--check-only"],
                      {"API_AUTH_ENABLED": "1", "API_AUTH_TOKEN": ""})
        assert r.returncode != 0

    def test_allow_loopback(self):
        r = self._run(["--host", "127.0.0.1", "--check-only"],
                      {"API_AUTH_ENABLED": "0", "API_AUTH_TOKEN": ""})
        assert r.returncode == 0
        assert "启动校验通过" in r.stdout

    def test_allow_nonloopback_with_auth(self):
        r = self._run(["--host", "0.0.0.0", "--check-only"],
                      {"API_AUTH_ENABLED": "1", "API_AUTH_TOKEN": "x" * 24})
        assert r.returncode == 0


# ==================================================================
# R5-P1-03：共形校准 fail-closed
# ==================================================================
class TestConformalFailClosed:
    @staticmethod
    def _full():
        return {"high": {"p10": 100, "p25": 101, "p50": 102, "p75": 103, "p90": 104},
                "close": {"p10": 98, "p25": 99, "p50": 100, "p75": 101, "p90": 102},
                "low": {"p10": 96, "p25": 97, "p50": 98, "p75": 99, "p90": 100}}

    def test_missing_rule_and_close_raises(self):
        from app.prediction.calibration import conformal
        with pytest.raises(conformal.CalibrationError):
            conformal.widen_targets(self._full(), {"close": {"80": 2.0}})

    def test_missing_close_raises(self):
        from app.prediction.calibration import conformal
        from app.prediction import trading_rules
        rule = trading_rules.get_rule("600519", reference_price=100.0)
        with pytest.raises(conformal.CalibrationError):
            conformal.widen_targets(self._full(), {"close": {"80": 2.0}},
                                    current_close=None, rule=rule)

    def test_finalize_exception_propagates(self, monkeypatch):
        from app.prediction.calibration import conformal
        from app.prediction import trading_rules
        import app.prediction.models._common as common

        def _boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(common, "finalize_targets", _boom)
        rule = trading_rules.get_rule("600519", reference_price=100.0)
        with pytest.raises(conformal.CalibrationError):
            conformal.widen_targets(self._full(), {"close": {"80": 2.0}},
                                    current_close=100.0, rule=rule)

    def test_success_validated_all_boards(self):
        from app.prediction.calibration import conformal
        from app.prediction import trading_rules
        for code, lim in {"600519": 0.10, "300750": 0.20, "688981": 0.20, "830799": 0.30}.items():
            close = 100.0
            rule = trading_rules.get_rule(code, reference_price=close)
            tg = {
                "high": {"p10": close * 1.01, "p25": close * 1.02, "p50": close * 1.03,
                         "p75": close * 1.04, "p90": close * 1.05},
                "close": {"p10": close * 0.99, "p25": close * 0.995, "p50": close,
                          "p75": close * 1.005, "p90": close * 1.01},
                "low": {"p10": close * 0.95, "p25": close * 0.96, "p50": close * 0.97,
                        "p75": close * 0.98, "p90": close * 0.99},
            }
            out = conformal.widen_targets(tg, {"close": {"80": 1.0}}, current_close=close, rule=rule)
            lo, hi = close * (1 - lim), close * (1 + lim)
            for t in ("high", "low", "close"):
                for k in ("p10", "p25", "p50", "p75", "p90"):
                    assert lo - 1e-6 <= out[t][k] <= hi + 1e-6
                assert out["low"][k] <= out["close"][k] <= out["high"][k]


# ==================================================================
# R5-P2-01 / R5-P2-02：数据摘要与特征实现指纹
# ==================================================================
class TestPersistenceDigestAndFingerprint:
    @staticmethod
    def _df(pct=0.0):
        return pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=3),
            "open": [10, 10.1, 10.2], "high": [10.5, 10.6, 10.7],
            "low": [9.5, 9.6, 9.7], "close": [10.2, 10.3, 10.4],
            "volume": [100, 101, 102], "amount": [1000, 1010, 1020],
            "pct_chg": [pct, 0.1, 0.2],
        })

    def test_pct_chg_changes_fingerprint(self):
        from app.prediction.models import persistence
        fp1, c1 = persistence.build_fingerprint("lightgbm", data_asof="2026-01-03", n_rows=3,
                                                source="eastmoney", adjust="qfq", df=self._df(0.0))
        fp2, c2 = persistence.build_fingerprint("lightgbm", data_asof="2026-01-03", n_rows=3,
                                                source="eastmoney", adjust="qfq", df=self._df(5.0))
        assert fp1 != fp2
        assert c1["data_digest"] != c2["data_digest"]

    def test_model_input_columns_cover_pct_chg(self):
        from app.prediction.models import persistence
        assert "pct_chg" in persistence.MODEL_INPUT_COLUMNS

    def test_digest_error_forces_unique_fingerprint(self, monkeypatch):
        from app.prediction.models import persistence
        monkeypatch.setattr(persistence, "_data_digest", lambda df: None)
        fp1, c1 = persistence.build_fingerprint("lightgbm", data_asof="2026-01-03", n_rows=3,
                                                source="eastmoney", adjust="qfq", df=self._df())
        fp2, c2 = persistence.build_fingerprint("lightgbm", data_asof="2026-01-03", n_rows=3,
                                                source="eastmoney", adjust="qfq", df=self._df())
        assert c1["data_digest_status"] == "error"
        assert fp1 != fp2   # 唯一哨兵 -> 强制 cache miss

    def test_feature_impl_hash_present_and_stable(self):
        from app.prediction.models import persistence
        _, c1 = persistence.build_fingerprint("lightgbm", data_asof="d", n_rows=1)
        _, c2 = persistence.build_fingerprint("lightgbm", data_asof="d", n_rows=1)
        assert c1["feature_implementation_hash"] == c2["feature_implementation_hash"]
        assert c1["feature_implementation_hash"] != "na"
        assert c1["math_feature_implementation_hash"] != "na"
        assert c1["feature_schema_version"] == "v2"


# ==================================================================
# R5-P2-03：Compare 训练失败透明化 + result_quality 降级
# ==================================================================
class TestCompareModelStatus:
    def test_model_status_and_quality_degrade(self, monkeypatch):
        from app.prediction.backtest import compare
        n = 120
        close = np.linspace(100, 110, n)
        df = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=n),
            "open": close, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": 1e6, "amount": close * 1e6,
        })
        df.attrs.update({"source": "eastmoney", "adjust": "qfq"})
        monkeypatch.setattr(compare.data_adapter, "load_history",
                            lambda code: (df, type("Q", (), {"ok": True})()))
        monkeypatch.setattr(compare.repository, "save_backtest", lambda *a, **k: None)

        import app.prediction.models.machine_learning.gbdt as gbdt
        calls = {"lightgbm": 0}

        def fake_fit(sub, kind):
            if kind == "lightgbm":
                calls["lightgbm"] += 1
                return {"kind": kind} if calls["lightgbm"] == 1 else None   # 首次成功，之后失败->stale
            return None                                                      # xgboost 始终失败->unavailable

        monkeypatch.setattr(gbdt, "fit_models", fake_fit)

        def fake_predict(sub, code, **kw):
            return ({"statistical_mc": {"available": True, "targets": {
                t: {"p50": float(sub["close"].iloc[-1])} for t in ("high", "low", "close")},
                "baselines": {}}}, float(sub["close"].iloc[-1]))

        monkeypatch.setattr(compare.runner, "predict_equity_bundle", fake_predict)
        out = compare.run_compare("600519", days=6, mc_sims=100, refit_interval=1)
        w = out["metrics"]["_window"]
        assert "model_train_state" in w
        assert w["model_train_state"]["lightgbm"]["train_status"] == "stale"
        assert w["model_train_state"]["xgboost"]["train_status"] == "unavailable"
        assert w["model_train_state"]["lightgbm"]["last_error"]
        # 模型缺失/陈旧不能被标为无条件 complete
        assert out["result_quality"] in ("partial", "degraded")
        assert "ml_train_count_semantics" in w


# ==================================================================
# R5-P2-04：HMM mapping_similarity（首拟合 NaN + 列改名）
# ==================================================================
class TestHMMSimilarity:
    def test_columns_renamed(self):
        from app.prediction.models import math_features as mf
        assert "mf_hmm_mapping_similarity" in mf.MATH_FEATURE_COLUMNS
        assert "mf_hmm_mapping_confidence" not in mf.MATH_FEATURE_COLUMNS

    def test_first_fit_no_fake_confidence(self):
        from app.prediction.models import math_features as mf
        rng = np.random.default_rng(0)
        logret = rng.normal(0, 0.02, 300)
        out = mf._fit_point(logret, window=120)  # 无 previous_profile
        assert "mf_hmm_mapping_confidence" not in out
        # 首次拟合理想情况下相似度为 NaN（未执行跨窗口匹配，不臆造 1.0）
        assert np.isnan(out.get("mf_hmm_mapping_similarity", float("nan")))


# ==================================================================
# R5-P2-08：任务去重 key 规范化 JSON + SHA-256
# ==================================================================
class TestDedupKey:
    def test_type_distinguishes(self):
        from app.prediction import service
        keys = {service._dedup_key("x", [None]),
                service._dedup_key("x", [""]),
                service._dedup_key("x", [0]),
                service._dedup_key("x", ["0"])}
        assert len(keys) == 4

    def test_semantic_stable(self):
        from app.prediction import service
        assert service._dedup_key("x", ["a", 1]) == service._dedup_key("x", ["a", 1])

    def test_old_concat_collision_avoided(self):
        from app.prediction import service
        assert service._dedup_key("x", ["a|b", "c"]) != service._dedup_key("x", ["a", "b|c"])

    def test_kind_separates(self):
        from app.prediction import service
        assert service._dedup_key("predict", ["a"]) != service._dedup_key("train", ["a"])
