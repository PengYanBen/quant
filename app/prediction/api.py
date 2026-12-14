"""预测模块 HTTP 路由（/api/prediction）。仅在 PREDICTION_ENABLED=1 时由 main 挂载。

训练/回测/批量预测走后台任务（写 tasks 表），不阻塞 FastAPI 主线程。
P2-07：股票代码/天数/limit 做格式与范围校验。
P1-07：区间统一标注为「名义 P10–P90」（未经共形校准），不宣称已校准 80% 覆盖。
P2-06：/actuals 计算后 upsert 到 actuals 表并返回持久化记录（按 code,asof 幂等）。
"""
import re

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import config, service, repository, models as models_mod

router = APIRouter(prefix="/api/prediction", tags=["prediction"])

try:
    repository.init_db()
    repository.mark_stale_tasks()  # P2-04：启动时把上次遗留的 pending/running 标为 interrupted
except Exception:
    pass

_CODE_RE = re.compile(r"^\d{6}$")


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
        return b if isinstance(b, dict) else {}
    except Exception:
        return {}


def _clamp_limit(limit, lo=1, hi=200):
    try:
        limit = int(limit)
    except Exception:
        return 50
    return max(lo, min(hi, limit))


def _validate_codes(codes):
    raw = codes or []
    if not isinstance(raw, (list, tuple)):
        return None, "codes 必须为数组"
    cleaned, seen, invalid = [], set(), []
    for c in raw:
        c = str(c).strip()
        if not c:
            continue
        if not _CODE_RE.match(c):
            invalid.append(c)
            continue
        if c not in seen:
            seen.add(c)
            cleaned.append(c)
    if invalid:
        return None, "非法股票代码（需 6 位数字）：%s" % ",".join(invalid[:5])
    if not cleaned:
        return None, "codes 不能为空"
    if len(cleaned) < config.PREDICTION_MIN_STOCKS:
        return None, "股票数量低于下限 %d" % config.PREDICTION_MIN_STOCKS
    if len(cleaned) > config.PREDICTION_MAX_STOCKS:
        return None, "股票数量超过上限 %d" % config.PREDICTION_MAX_STOCKS
    return cleaned, None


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
    history_days = body.get("history_days")
    if history_days is not None:
        try:
            history_days = int(history_days)
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": "history_days 必须为整数"})
        if history_days < config.PREDICTION_MIN_HISTORY or history_days > config.PREDICTION_MAX_HISTORY_DAYS:
            return JSONResponse(status_code=400, content={
                "ok": False, "error": "history_days 超出范围 [%d, %d]"
                % (config.PREDICTION_MIN_HISTORY, config.PREDICTION_MAX_HISTORY_DAYS)})
    tid = service.start_prediction_task(codes, history_days)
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
    """次日真实值回填（持久化）：用缓存行情取 asof 之后一交易日真实 OHLC，计算误差与
    是否落入「名义 P10–P90 区间」，upsert 到 actuals 表（按 code,asof 幂等）并返回。"""
    from .. import services
    import pandas as pd
    limit = _clamp_limit(limit)
    preds = repository.list_predictions_full(limit)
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
            close_err = round(abs(pred_close - actual["close"]), 3) if pred_close is not None else None
            in80 = bool(lo80[0] is not None and lo80[0] <= actual["close"] <= lo80[1])
            repository.upsert_actual(code, asof, p.get("id"), dates[i + 1], actual,
                                      pred_close, close_err, in80, interval_type="nominal_p10_p90")
        except Exception:
            continue
    rows = repository.list_actuals(limit)
    return {"ok": True, "count": len(rows), "actuals": rows,
            "interval_type": "nominal_p10_p90",
            "note": "区间为名义 P10–P90（尚未经共形校准为实证 80% 覆盖）；命中率为历史经验统计，非无条件保证"}


@router.post("/backtest/run")
async def backtest_run(request: Request):
    body = await _body(request)
    codes, err = _validate_codes(body.get("codes"))
    if err:
        return JSONResponse(status_code=400, content={"ok": False, "error": err})
    code = codes[0]
    days = body.get("days")
    if days is not None:
        try:
            days = int(days)
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": "days 必须为整数"})
        days = max(5, min(config.PREDICTION_MAX_BACKTEST_DAYS, days))
    mode = str(body.get("mode") or "standard")
    if mode == "compare":
        tid = service.start_compare_task(code, days)
    else:
        tid = service.start_backtest_task(code, days)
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
        "error": "模型训练接口尚未启用：第一版仅提供实时预测；独立训练/模型产物持久化流水线为后续阶段（不伪造结果）。",
    })
