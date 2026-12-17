"""统一模型运行器：一次运行所有可用模型，返回 {model_key: 结果dict}。

每个模型独立 try/except：任何模型失败/缺库只标记 available=False，不影响其它模型与主流程。

P1-03：抽出 predict_equity_bundle()（统计/ML/融合 + 统一 finalize），线上预测与 Compare 回测
       共用同一函数，避免"统计模型截断、ML/融合不截断"。
P1-02：run_all_models 支持 trade_date / status / name，规则按交易日与状态选择（见 trading_rules）；
       name 仅用于实时 ST 近似识别（历史回测请传 status 或留空，避免网络/未来信息）。
"""
from __future__ import annotations

from .statistical.baseline import predict_statistical
from .statistical import advanced
from .machine_learning import gbdt
from .ensemble.ensemble import build_ensemble
from ._common import finalize_targets
from .. import trading_rules, security_status
from .. import config as pconfig
from .. import timeutil
from .. import prediction_events as _pe
from .. import event_status


def _validate_finalized(targets: dict):
    """P1-03 硬校验：可用模型的全部分位必须有限、单调(LOW<=CLOSE<=HIGH)，否则视为不可信。"""
    import math as _math
    for tgt in ("high", "low", "close"):
        d = targets.get(tgt) or {}
        prev = None
        for k in ("p10", "p25", "p50", "p75", "p90"):
            v = d.get(k)
            if v is None or not _math.isfinite(float(v)):
                raise ValueError("分位 %s.%s 缺失/非有限值" % (tgt, k))
            if prev is not None and float(v) < float(prev) - 1e-9:
                raise ValueError("分位 %s 非单调(%s)" % (tgt, k))
            prev = v
    for k in ("p10", "p25", "p50", "p75", "p90"):
        lo = (targets.get("low") or {}).get(k)
        cl = (targets.get("close") or {}).get(k)
        hi = (targets.get("high") or {}).get(k)
        if lo is not None and cl is not None and hi is not None:
            if not (float(lo) - 1e-6 <= float(cl) <= float(hi) + 1e-6):
                raise ValueError("一致性失败 %s: low<=close<=high" % k)


def _finalize_model(v: dict, cur_close: float, rule) -> dict:
    """P1-03：后处理/校验失败必须 fail-closed —— 禁用该模型、移除 targets，禁止其进入融合/输出。"""
    if not (isinstance(v, dict) and v.get("available") and v.get("targets")):
        return v
    try:
        v["targets"] = finalize_targets(v["targets"], cur_close, rule)
        _validate_finalized(v["targets"])
    except Exception as e:  # noqa
        v["available"] = False
        v["error"] = "finalize_failed: %s: %s" % (type(e).__name__, e)
        v["targets_finalize_error"] = v["error"]
        v.pop("targets", None)
    return v


def build_rule(code, cur_close, trade_date=None, status=None, name=None):
    """按交易日 + 状态构建交易规则（P1-02）。status 缺省时用 security_status 快照。"""
    if status is None:
        status = security_status.get_status(code, trade_date, name=name)
    rule = trading_rules.get_rule(code, trade_date=trade_date,
                                  reference_price=cur_close, status=status)
    return rule, status


def predict_equity_bundle(df, code, rule, mc_sims=None, use_model_cache=False, ml_models=None):
    """P1-03 统一后处理核心：statistical_mc / lightgbm / xgboost / ensemble 全部经
    finalize_targets 施加同一涨跌停约束。线上预测、Walk-Forward、Compare 必须复用本函数。

    P2-06：ml_models 可选，{kind: 已训练模型}；提供时 gbdt 直接复用（rolling_refit），
    不再在每个预测日重训。返回 (out, cur_close)；out 含 statistical_mc 与各模型 targets。
    """
    cur_close = float(df["close"].iloc[-1])
    # ml_models is not None means the caller owns training responsibility (for example Compare).
    # This prevents an implicit second training on refit days.
    _ml = ml_models if ml_models is not None else {}
    no_training = ml_models is not None
    out = {}

    try:
        mc = predict_statistical(df, code, mc_sims=mc_sims, rule=rule)
        out["statistical_mc"] = {"available": True, **mc}
    except Exception as e:  # noqa
        out["statistical_mc"] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}

    out["lightgbm"] = gbdt.run_lightgbm(df, code=code, use_cache=use_model_cache,
                                        precomputed=_ml.get("lightgbm"), no_training=no_training)
    out["xgboost"] = gbdt.run_xgboost(df, code=code, use_cache=use_model_cache,
                                      precomputed=_ml.get("xgboost"), no_training=no_training)

    # 先对基础模型统一施加约束，再据以构建融合
    for k in ("statistical_mc", "lightgbm", "xgboost"):
        if k in out:
            _finalize_model(out[k], cur_close, rule)

    try:
        out["ensemble"] = build_ensemble(out)
        _finalize_model(out["ensemble"], cur_close, rule)
    except Exception as e:  # noqa
        out["ensemble"] = {"available": False, "error": "%s: %s" % (type(e).__name__, e)}

    # P2-02：samples 仅用于样本级融合，剔除后再返回，避免大数组落库/序列化膨胀
    for _m in out.values():
        if isinstance(_m, dict):
            _m.pop("samples", None)
    return out, cur_close


def run_all_models(df, code, mc_sims=None, trade_date=None, status=None, name=None, event_context=None) -> dict:
    code = str(code).strip()
    _started = timeutil.now_iso()
    cur_close = float(df["close"].iloc[-1])
    rule, status = build_rule(code, cur_close, trade_date=trade_date, status=status, name=name)
    out, cur_close = predict_equity_bundle(df, code, rule, mc_sims,
                                           use_model_cache=getattr(pconfig, "PREDICTION_MODEL_CACHE", True))

    # 进阶统计模型（不进融合，仅并列展示）
    out["arima"] = advanced.run_arima(df)
    out["garch"] = advanced.run_garch(df)
    out["egarch"] = advanced.run_egarch(df)
    out["hmm"] = advanced.run_hmm(df)

    out["_rule"] = rule.to_dict()
    out["_status"] = status
    if event_context is not None:
        out["_prediction_events"] = _record_events(out, code, event_context, _started)
    return out



def _hash_json(x):
    import hashlib, json
    try:
        return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    except Exception:
        return "na"


def _register_model_artifact(mkey, m, mv, ctx, component_ids=None):
    """P0-02：为可用模型登记服务端产物溯源（best-effort，失败不阻断预测）。

    统计基准：algorithm_version + parameters_hash（无训练截止，不臆造）。
    Ensemble：component_artifact_ids + weights_version。
    ML：parameters_hash + deps；训练溯源在预测路径未知 → 留空（validator 会 BLOCKED，诚实）。
    """
    try:
        from .. import model_artifact_registry as _mar
        from . import persistence as _p
        fv = ctx.get("feature_version") or _p.feature_version()
        try:
            from .. import feature_engineering as _fe
            fsv = getattr(_fe, "FEATURE_SCHEMA_VERSION", None)
        except Exception:
            fsv = None
        base = dict(model_name=mkey, model_version=str(mv or "unknown"),
                    artifact_purpose="production", feature_version=fv, feature_schema_version=fsv,
                    status="active")
        if mkey == "statistical_mc":
            base.update(model_family="STATISTICAL", model_type="STATISTICAL",
                        provenance_policy="statistical_input_snapshot",
                        algorithm_version="statistical_mc_v1",
                        parameters_hash="statistical_mc_params_v1",
                        dependency_versions=_p._deps_versions())
        elif mkey == "ensemble":
            comp = component_ids or {}
            if len(comp) < 3:
                return None  # 组件未齐 → 不生成看似有效的 Ensemble 产物
            base.update(model_family="ENSEMBLE", model_type="ENSEMBLE",
                        provenance_policy="require_components",
                        algorithm_version="ensemble_static_v1",
                        component_artifact_ids=comp,
                        weights_version=(m.get("weights_version") or "static_weights_v1"),
                        weights_hash=_hash_json(m.get("weights") or "static"),
                        ensemble_algorithm_version="ensemble_static_v1",
                        parameters_hash=_hash_json(m.get("weights") or "static"))
        else:
            # P0-01：ML 从真实训练记录/manifest 带出训练元数据（缺失即 None → 正式 OOS 会被阻断，诚实）
            base.update(model_family="ML", model_type="ML", provenance_policy="require_training",
                        parameters_hash=_hash_json(_p._ml_hyperparams()),
                        dependency_versions=_p._deps_versions(),
                        feature_version=(m.get("feature_version") or fv),
                        training_cutoff=m.get("training_cutoff"),
                        training_dataset_fingerprint=m.get("training_dataset_fingerprint"),
                        training_data_available_at=m.get("training_data_available_at"))
        _reg = _mar.register_artifact(**base)
        # P0-01：登记成功后立即从数据库重读并核验（best-effort）
        try:
            _rb = _mar.get_artifact(_reg.get("model_artifact_id"))
            if _rb:
                _reg = _rb
        except Exception:
            pass
        return _reg
    except Exception:
        return None


def _record_events(out, code, ctx, started):
    """P0-03：真实推理后为每个可用模型创建预测事件（绑定额定快照与真实时间）。
    ctx 需提供 input_data_snapshot_id / feature_snapshot_id / feature_available_at 及 PIT 证据；
    缺任一硬约束则记录错误，不伪造。
    """
    created = []
    completed = timeutil.now_iso()
    ctx = dict(ctx or {})
    started = started or completed
    horizon = ctx.get("horizon", "T+1")
    evidence = ctx.get("pit_evidence") or {
        "data_as_of": ctx.get("data_as_of"), "first_observed_at": ctx.get("first_observed_at"),
        "vendor_published_at": ctx.get("vendor_published_at"), "fetched_at": ctx.get("data_fetched_at"),
        "prediction_cutoff": ctx.get("prediction_cutoff"),
        "feature_available_at": ctx.get("feature_available_at"),
        "source_record_id": ctx.get("source_record_id"),
        "trusted_publish_time": ctx.get("trusted_publish_time"),
        "local_hash_verified": ctx.get("local_hash_verified"), "vendor": ctx.get("vendor"),
    }
    _mv_map = dict(ctx.get("model_versions") or {})
    _cal_map = dict(ctx.get("calibration_versions") or {})
    _art_ids = {}
    for mkey in ("statistical_mc", "lightgbm", "xgboost", "ensemble"):
        m = out.get(mkey)
        if not (isinstance(m, dict) and m.get("available")):
            continue
        # 每个模型使用自己的版本（不回填通用版本给所有模型）
        mv = (_mv_map.get(mkey) or m.get("model_version")
              or (ctx.get("model_version") if len(_mv_map) == 0 else None)
              or getattr(pconfig, "PREDICTION_MODEL_VERSION", None) or "unknown")
        cal_v = _cal_map.get(mkey) or m.get("calibration_version") or ctx.get("calibration_version")
        dist = m.get("targets")   # 真实模型预测分布（P10..P90 × high/low/close）
        # P0-02：登记服务端模型产物溯源并绑定 model_artifact_id（best-effort，失败不阻断）
        _art = _register_model_artifact(mkey, m, mv, ctx,
                                        component_ids=(_art_ids if mkey == "ensemble" else None))
        if _art and _art.get("model_artifact_id"):
            _art_ids[mkey] = _art["model_artifact_id"]
        # P1-02：登记审计字段持久化到事件（失败不阻断预测，但缺 artifact_id 会阻断正式 OOS）
        _reg_status = "registered" if (_art and _art.get("model_artifact_id")) else "failed"
        _reg_error = None if _reg_status == "registered" else "artifact_registration_failed"
        _reg_attempted_at = timeutil.now_iso()
        try:
            ev = _pe.create_prediction_event(
                symbol=code, horizon=horizon,
                prediction_started_at=started, prediction_completed_at=completed,
                feature_available_at=ctx.get("feature_available_at"),
                input_data_snapshot_id=ctx.get("input_data_snapshot_id"),
                feature_snapshot_id=ctx.get("feature_snapshot_id"),
                model_name=mkey, model_version=mv,
                feature_version=ctx.get("feature_version"), calibration_version=cal_v,
                prediction_cutoff=ctx.get("prediction_cutoff"), prediction_status=event_status.DEFAULT_PRODUCED_STATUS,
                pit_evidence=evidence, prediction_snapshot_id=ctx.get("prediction_snapshot_id"),
                pred_distribution=dist,
                model_artifact_id=(_art.get("model_artifact_id") if _art else None),
                artifact_registration_status=_reg_status,
                artifact_registration_error=_reg_error,
                registration_attempted_at=_reg_attempted_at)
            created.append({"model": mkey, "prediction_event_id": ev["prediction_event_id"],
                            "pit_status": ev["pit_status"], "model_version": mv,
                            "has_distribution": bool(dist),
                            "model_artifact_id": (_art.get("model_artifact_id") if _art else None),
                            "artifact_registration_status": _reg_status,
                            "artifact_registration_error": _reg_error,
                            "registration_attempted_at": _reg_attempted_at})
        except Exception as e:  # noqa
            created.append({"model": mkey, "error": "%s: %s" % (type(e).__name__, str(e)[:200])})
    return created
