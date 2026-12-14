"""预测模块 HTTP 路由（/api/prediction）。仅在 PREDICTION_ENABLED=1 时由 main 挂载。

训练/回测/批量预测走后台任务（写 tasks 表），不阻塞 FastAPI 主线程。
"""
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import config, service, repository, models as models_mod

router = APIRouter(prefix="/api/prediction", tags=["prediction"])

try:
    repository.init_db()
except Exception:
    pass


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
        return b if isinstance(b, dict) else {}
    except Exception:
        return {}


def _validate_codes(codes):
    codes = [str(c).strip() for c in (codes or []) if str(c).strip()]
    if not codes:
        return None, "codes 不能为空"
    if len(codes) > config.PREDICTION_MAX_STOCKS:
        return None, "股票数量超过上限 %d" % config.PREDICTION_MAX_STOCKS
    return codes, None


@router.get("/health")
def health():
    return {"ok": True, "enabled": config.PREDICTION_ENABLED, **config.summary()}


@router.get("/models")
def list_models():
    return {"ok": True, "models": models_mod.models_status()}


@router.post("/run")
async def run(request: Request):
    body = await _body(request)
    codes, err = _validate_codes(body.get("codes"))
    if err:
        return JSONResponse(status_code=400, content={"ok": False, "error": err})
    tid = service.start_prediction_task(codes, body.get("history_days"))
    return {"ok": True, "task_id": tid, "codes": codes}


@router.get("/task/{tid}")
def task(tid: str):
    t = repository.get_task(tid)
    if not t:
        return JSONResponse(status_code=404, content={"ok": False, "error": "task 不存在"})
    return {"ok": True, **t}


@router.get("/results")
def results(limit: int = 50):
    return {"ok": True, "results": repository.list_predictions(limit)}


@router.get("/history")
def history(limit: int = 50):
    return {"ok": True, "history": repository.list_predictions(limit)}


@router.get("/result/{pid}")
def result(pid: str):
    p = repository.get_prediction(pid)
    if not p:
        return JSONResponse(status_code=404, content={"ok": False, "error": "prediction 不存在"})
    return {"ok": True, "prediction": p}


@router.get("/actuals")
def actuals(limit: int = 20):
    """次日真实值回填：对已存预测，用缓存行情取 asof 之后一个交易日真实 OHLC 与预测对比。"""
    from .. import services
    import pandas as pd
    preds = repository.list_predictions_full(limit)
    out = []
    for p in preds:
        code = p.get("code"); asof = p.get("asof"); tgt = p.get("targets") or {}
        if not code or not asof or not tgt:
            continue
        try:
            df = services.get_kline(code, days=60)
            if df is None or len(df) == 0:
                continue
            dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
            if asof not in dates:
                continue
            i = dates.index(asof)
            if i + 1 >= len(df):
                continue
            nxt = df.iloc[i + 1]
            actual = {"high": float(nxt["high"]), "low": float(nxt["low"]), "close": float(nxt["close"])}
            cc = tgt.get("close") or {}
            pred_close = cc.get("p50")
            lo80 = cc.get("interval_80") or [None, None]
            out.append({"code": code, "asof": asof, "actual_date": dates[i + 1],
                        "actual": actual, "pred_close_p50": pred_close,
                        "close_abs_err": round(abs(pred_close - actual["close"]), 3) if pred_close is not None else None,
                        "close_in_80_range": (lo80[0] is not None and lo80[0] <= actual["close"] <= lo80[1])})
        except Exception:
            continue
    return {"ok": True, "count": len(out), "actuals": out,
            "note": "仅对次日行情已可得的预测回填；命中率随预测累积统计"}


@router.post("/backtest/run")
async def backtest_run(request: Request):
    body = await _body(request)
    codes, err = _validate_codes(body.get("codes"))
    if err:
        return JSONResponse(status_code=400, content={"ok": False, "error": err})
    code = codes[0]
    mode = str(body.get("mode") or "standard")
    if mode == "compare":
        tid = service.start_compare_task(code, body.get("days"))
    else:
        tid = service.start_backtest_task(code, body.get("days"))
    return {"ok": True, "task_id": tid, "code": code, "mode": mode}


@router.get("/backtest/results")
def backtest_results(limit: int = 50):
    return {"ok": True, "backtests": repository.list_backtests(limit)}


@router.get("/metrics")
def metrics():
    return {"ok": True, "latest_backtests": repository.list_backtests(limit=5)}


@router.post("/models/train")
async def models_train(request: Request):
    return JSONResponse(status_code=501, content={
        "ok": False,
        "error": "模型训练接口尚未启用：第一版仅提供统计基准实时预测；"
                 "LightGBM/XGBoost/ARIMA/GARCH/HMM 训练将在后续阶段实现（不伪造结果）。",
    })
