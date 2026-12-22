"""增量13.8 · OOS Evaluation 只读查询路由。

挂载方式与 multi_horizon_api / phase1_api 一致：router **不带 prefix**，路由用相对路径 `/oos/*`，
由 app/prediction/api.py 的父路由（prefix="/api/prediction"）统一加前缀 →
最终对外为 `/api/prediction/oos/{overview,aggregate,groups}`。

无真实样本时如实返回 OOS_STATUS=BLOCKED、计数 0，绝不返回虚假有效评分。
"""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from . import aggregation_service as agg

router = APIRouter(tags=["oos-evaluation"])


@router.get("/oos/overview")
def oos_overview():
    try:
        return JSONResponse(agg.overview())
    except Exception as e:  # noqa
        return JSONResponse({"OOS_STATUS": "BLOCKED", "error": type(e).__name__}, status_code=200)


@router.get("/oos/aggregate")
def oos_aggregate(symbol: str = None, horizon: str = None, model_name: str = None,
                  model_version: str = None, feature_version: str = None,
                  min_samples: int = agg.DEFAULT_MIN_SAMPLES):
    try:
        return JSONResponse(agg.aggregate(
            symbol=symbol, horizon=horizon, model_name=model_name,
            model_version=model_version, feature_version=feature_version,
            min_samples=min_samples))
    except Exception as e:  # noqa
        return JSONResponse({"status": "BLOCKED", "error": type(e).__name__}, status_code=200)


@router.get("/oos/models")
def oos_models(symbol: str = None, horizon: str = None, min_samples: int = agg.DEFAULT_MIN_SAMPLES):
    try:
        return JSONResponse(agg.aggregate_model_comparison(
            symbol=symbol, horizon=horizon, min_samples=min_samples))
    except Exception as e:  # noqa
        return JSONResponse({"status": "BLOCKED", "error": type(e).__name__}, status_code=200)


@router.get("/oos/groups")
def oos_groups():
    try:
        return JSONResponse({"groups": agg.aggregate_grouped()})
    except Exception as e:  # noqa
        return JSONResponse({"groups": [], "error": type(e).__name__}, status_code=200)


@router.post("/oos/run")
def oos_run(symbol: str = None, horizon: str = None, limit: int = 5000):
    """真实 OOS 生产闭环：真实成熟标签 + 预测事件 → OOS 评估。"""
    from . import pipeline
    try:
        return JSONResponse(pipeline.run_oos_evaluation(symbol=symbol, horizon=horizon, limit=int(limit)))
    except Exception as e:  # noqa
        return JSONResponse({"status": "ERROR", "error": type(e).__name__}, status_code=200)


@router.post("/oos/calibrate")
def oos_calibrate(symbol: str, horizon: str, model_name: str, model_version: str,
                  feature_version: str = None, calibration_version: str = None):
    """由真实 ELIGIBLE OOS 残差构建并登记校准证据（达标才 validated）。"""
    from . import pipeline
    try:
        return JSONResponse(pipeline.build_calibration(
            symbol=symbol, horizon=horizon, model_name=model_name, model_version=model_version,
            feature_version=feature_version, calibration_version=calibration_version))
    except Exception as e:  # noqa
        return JSONResponse({"status": "ERROR", "error": type(e).__name__}, status_code=200)


@router.get("/oos/calibration")
def oos_calibration(model_name: str = None, horizon: str = None, limit: int = 100):
    """查询校准证据库。"""
    from ..calibration import store as cal_store
    try:
        return JSONResponse({"evidence": cal_store.list_evidence(model_name=model_name, horizon=horizon, limit=int(limit))})
    except Exception as e:  # noqa
        return JSONResponse({"evidence": [], "error": type(e).__name__}, status_code=200)


# ===== Increment 24: FORWARD_CAPTURE 独立读取路由（只读；独立轨道，绝不进 STRICT/正式 OOS）=====
@router.get("/oos/forward/overview")
def oos_forward_overview():
    from . import forward_capture_validator as fcv
    try:
        return JSONResponse(fcv.forward_oos_overview())
    except Exception as e:  # noqa
        return JSONResponse({"oos_track": "FORWARD", "error": type(e).__name__}, status_code=200)


@router.post("/oos/forward/eligibility")
def oos_forward_eligibility(prediction_event_id: str, label_id: str,
                            expected_symbol: str = None, expected_horizon: str = None):
    """FORWARD 资格判定（只读计算）。P0-01：不接受客户端 raw_verified/corp_verified/fixture 声明；
    真实性只由持久化可信验证证据 forward_verification_evidence 决定。"""
    from . import forward_capture_validator as fcv
    try:
        return JSONResponse(fcv.validate_forward_oos(
            prediction_event_id, label_id, expected_symbol=expected_symbol,
            expected_horizon=expected_horizon))
    except Exception as e:  # noqa
        return JSONResponse({"status": "BLOCKED", "error": type(e).__name__}, status_code=200)


@router.get("/oos/forward/verification")
def oos_forward_verification(data_snapshot_id: str, symbol: str = None, content_hash: str = None):
    """只读查询持久化可信验证证据（不可变）。"""
    from .. import phase1_store as ps
    try:
        return JSONResponse({"verification": ps.get_forward_verification_evidence(
            symbol=symbol, data_snapshot_id=data_snapshot_id, content_hash=content_hash)})
    except Exception as e:  # noqa
        return JSONResponse({"verification": None, "error": type(e).__name__}, status_code=200)


@router.get("/oos/forward/audit")
def oos_forward_audit(prediction_event_id: str = None, label_id: str = None, limit: int = 200):
    from .. import phase1_store as ps
    try:
        return JSONResponse({"audit": ps.list_forward_oos_audit(
            prediction_event_id=prediction_event_id, label_id=label_id, limit=int(limit))})
    except Exception as e:  # noqa
        return JSONResponse({"audit": [], "error": type(e).__name__}, status_code=200)
