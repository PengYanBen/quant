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
