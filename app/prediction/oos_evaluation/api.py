"""增量13.8 · OOS Evaluation 只读查询路由（挂载到 /api/prediction/oos）。

仅只读；无真实样本时如实返回 OOS_STATUS=BLOCKED、计数 0，绝不返回虚假有效评分。
"""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from . import aggregation_service as agg

router = APIRouter(prefix="/api/prediction/oos", tags=["oos-evaluation"])


@router.get("/overview")
def oos_overview():
    try:
        return JSONResponse(agg.overview())
    except Exception as e:  # noqa
        return JSONResponse({"OOS_STATUS": "BLOCKED", "error": type(e).__name__}, status_code=200)


@router.get("/aggregate")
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


@router.get("/groups")
def oos_groups():
    try:
        return JSONResponse({"groups": agg.aggregate_grouped()})
    except Exception as e:  # noqa
        return JSONResponse({"groups": [], "error": type(e).__name__}, status_code=200)
