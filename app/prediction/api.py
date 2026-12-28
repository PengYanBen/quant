"""预测模块 HTTP 路由（/api/prediction）。仅在 PREDICTION_ENABLED=1 时由 main 挂载。

训练/回测/批量预测走后台任务（写 tasks 表），不阻塞 FastAPI 主线程。
P2-07：股票代码/天数/limit 做格式与范围校验。
P1-07：区间统一标注为「名义 P10–P90」（未经共形校准），不宣称已校准 80% 覆盖。
P2-06：/actuals 计算后 upsert 到 actuals 表并返回持久化记录（按 code,asof 幂等）。
"""
import re

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import config, service, repository, models as models_mod, trading_calendar as tcal

router = APIRouter(prefix="/api/prediction", tags=["prediction"])

# 多周期（Multi-Horizon PIT）路由并入同一 /api/prediction 前缀，复用认证中间件
from . import multi_horizon_api as _mh_api  # noqa: E402
router.include_router(_mh_api.router)
from .research import walkforward_api as _wf_api
router.include_router(_wf_api.router)

# Phase 1：特征快照 / 六周期标签 / 数据质量 / PIT 校验路由（同一 /api/prediction 前缀）
from . import phase1_api as _p1_api  # noqa: E402
router.include_router(_p1_api.router)

# 增量13.8：OOS Evaluation 只读查询路由（同一 /api/prediction 前缀）
try:
    from .oos_evaluation import api as _oos_api  # noqa: E402
    router.include_router(_oos_api.router)
except Exception:
    pass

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
    try:
        tid = service.start_prediction_task(codes, history_days)
    except service.QueueFull as e:
        return JSONResponse(status_code=429, content={"ok": False, "error": str(e), "code": "queue_full"})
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
def history(limit: int = 50, horizon: str | None = None, symbol: str | None = None,
            base_date: str | None = None, mode: str | None = None,
            start_date: str | None = None, end_date: str | None = None,
            page: int = 1, page_size: int = 50):
    # 多周期历史查询：当带 horizon/mode/base_date/日期区间/分页时走 mh 快照表（不可覆盖的历史）
    if horizon or symbol or base_date or mode or start_date or end_date or page > 1:
        from . import mh_repository
        return {"ok": True, **mh_repository.list_mh_predictions(
            symbol=symbol, horizon=horizon, base_date=base_date, mode=mode,
            start_date=start_date, end_date=end_date, page=page, page_size=page_size)}
    return {"ok": True, "history": repository.list_predictions(limit)}


@router.get("/result/{pid}")
def result(pid: str):
    p = repository.get_prediction(pid)
    if not p:
        return JSONResponse(status_code=404, content={"ok": False, "error": "prediction 不存在"})
    return {"ok": True, "prediction": p}


@router.get("/actuals")
def actuals(limit: int = 20):
    """次日真实值回填（P2-07）：逐条记录 status/skip_reason/actual 来源与复权，
    对 high/low/close 三目标分别计算 MAE 与名义 P10–P90 覆盖率；兑现行情须可信（P1-01）。
    持久化仍写 close 子集到 actuals 表（按 code,asof 幂等），并返回逐条 records + summary。"""
    from .. import services
    import pandas as pd
    limit = _clamp_limit(limit)
    preds = repository.list_predictions_full(limit)
    records = []
    persisted = 0
    for p in preds:
        code = p.get("code"); asof = p.get("asof"); tgt = p.get("targets") or {}
        rec = {"code": code, "asof": asof, "status": "ok", "skip_reason": None,
               "actual_date": None, "actual": None, "actual_data_source": None,
               "actual_adjust": None, "actual_data_asof": None, "targets_eval": {}}
        if not code or not asof or not tgt:
            rec.update(status="skipped", skip_reason="缺少 code/asof/targets")
            records.append(rec); continue
        try:
            df = services.get_kline(code, days=60)
            if df is None or len(df) == 0:
                rec.update(status="skipped", skip_reason="无行情缓存"); records.append(rec); continue
            meta = dict(getattr(df, "attrs", {}) or {})
            src = str(meta.get("source") or "unknown"); adj = str(meta.get("adjust") or "unknown")
            fb = bool(meta.get("is_fallback", False))
            rec["actual_data_source"] = src; rec["actual_adjust"] = adj
            rec["actual_data_asof"] = meta.get("data_asof")
            dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
            if asof not in dates:
                rec.update(status="skipped", skip_reason="asof 不在行情日期内"); records.append(rec); continue
            i = dates.index(asof)
            # P1-03：用权威交易日历精确确定 T+1 目标交易日，不使用「下一条K线」替代
            target_date = tcal.next_trading_day(asof, 1)
            rec["target_date"] = target_date
            if target_date is None:
                rec.update(status="skipped", skip_reason="交易日历无法确定 T+1 目标交易日"); records.append(rec); continue
            # P1-01(5)：兑现行情也必须可信（东财前复权、非回退），否则拒绝写入
            if config.PREDICTION_REQUIRE_QFQ and (src not in ("eastmoney", "tushare", "tencent", "baostock") or adj != "qfq" or fb):
                rec.update(status="skipped",
                           skip_reason="实际行情来源不可信(%s/%s/fallback=%s)" % (src, adj, fb))
                records.append(rec); continue
            _date_to_idx = {d: _k for _k, d in enumerate(dates)}
            ti = _date_to_idx.get(target_date)
            if ti is None:
                # P1-03：目标交易日为交易日但个股无该日K线 → 停牌/缺行情，不用更晚日期替代
                _st = "suspended" if tcal.is_trading_day(target_date) else "missing_actual"
                rec.update(status=_st,
                           skip_reason="目标交易日 %s 无个股K线（停牌/缺行情），不使用更晚日期替代" % target_date)
                records.append(rec); continue
            nxt = df.iloc[ti]
            actual = {"high": float(nxt["high"]), "low": float(nxt["low"]), "close": float(nxt["close"])}
            rec["actual"] = actual; rec["actual_date"] = target_date
            teval = {}
            for t in ("high", "low", "close"):
                td = tgt.get(t) or {}
                p50 = td.get("p50")
                if p50 is None:
                    continue
                iv = td.get("interval_80") or [None, None]
                teval[t] = {"pred_p50": p50, "actual": actual[t],
                            "abs_err": round(abs(p50 - actual[t]), 3),
                            "in_80": bool(iv[0] is not None and iv[0] <= actual[t] <= iv[1])}
            rec["targets_eval"] = teval
            cc = tgt.get("close") or {}
            pred_close = cc.get("p50")
            lo80 = cc.get("interval_80") or [None, None]
            close_err = round(abs(pred_close - actual["close"]), 3) if pred_close is not None else None
            in80 = bool(lo80[0] is not None and lo80[0] <= actual["close"] <= lo80[1])
            repository.upsert_actual(code, asof, p.get("id"), target_date, actual,
                                      pred_close, close_err, in80, interval_type="nominal_p10_p90")
            persisted += 1
        except Exception as e:
            rec.update(status="skipped", skip_reason="异常: %s" % type(e).__name__)
        records.append(rec)
    rows = repository.list_actuals(limit)
    summary = {}
    for t in ("high", "low", "close"):
        errs = [r["targets_eval"][t]["abs_err"] for r in records if r.get("targets_eval", {}).get(t)]
        hits = [1 if r["targets_eval"][t]["in_80"] else 0 for r in records if r.get("targets_eval", {}).get(t)]
        summary[t] = {"n": len(errs), "mae": round(sum(errs) / len(errs), 3) if errs else None,
                      "coverage80": round(sum(hits) / len(hits), 4) if hits else None}
    return {"ok": True, "count": len(rows), "persisted": persisted,
            "records": records, "summary": summary, "actuals": rows,
            "interval_type": "nominal_p10_p90",
            "note": "区间为名义 P10–P90（尚未经共形校准）；兑现行情须为东财前复权非回退源，否则跳过并记录原因"}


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
    refit_interval = body.get("refit_interval")
    if refit_interval is not None:
        try:
            refit_interval = int(refit_interval)
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": "refit_interval 必须为整数"})
        if refit_interval < 1:
            return JSONResponse(status_code=400, content={"ok": False, "error": "refit_interval 必须 >= 1"})
    try:
        if mode == "compare":
            tid = service.start_compare_task(code, days, refit_interval=refit_interval)
        else:
            tid = service.start_backtest_task(code, days)
    except service.QueueFull as e:
        return JSONResponse(status_code=429, content={"ok": False, "error": str(e), "code": "queue_full"})
    return {"ok": True, "task_id": tid, "code": code, "mode": mode}


@router.get("/backtest/results")
def backtest_results(limit: int = 50):
    return {"ok": True, "backtests": repository.list_backtests(limit)}


@router.get("/metrics")
def metrics():
    return {"ok": True, "latest_backtests": repository.list_backtests(limit=5)}


@router.post("/models/train")
async def models_train(request: Request):
    """P2-08：提交训练任务，按(特征版本/data_asof/参数)版本化落盘模型产物，供后续预测复用。"""
    body = await _body(request)
    codes, err = _validate_codes(body.get("codes"))
    if err:
        return JSONResponse(status_code=400, content={"ok": False, "error": err})
    # P0-01：训练必须显式指定 training_cutoff（缺失/非法 → HTTP 400，不先收后台再失败）；校验真实日期
    training_cutoff = str(body.get("training_cutoff") or "").strip()
    if not training_cutoff:
        return JSONResponse(status_code=400, content={"ok": False, "error": "training_cutoff 必填（正式训练必须显式指定截止日期 YYYY-MM-DD）"})
    import re as _re
    import datetime as _dtm
    if not _re.match(r"^\d{4}-\d{2}-\d{2}$", training_cutoff):
        return JSONResponse(status_code=400, content={"ok": False, "error": "training_cutoff 必须为 YYYY-MM-DD 格式"})
    try:
        _dtm.date.fromisoformat(training_cutoff)
    except Exception:
        return JSONResponse(status_code=400, content={"ok": False, "error": "training_cutoff 不是有效日期"})
    horizon_id = str(body.get("horizon_id") or "T+1").strip() or "T+1"
    try:
        tid = service.start_train_task(codes, training_cutoff=training_cutoff, horizon_id=horizon_id)
    except service.QueueFull as e:
        return JSONResponse(status_code=429, content={"ok": False, "error": str(e), "code": "queue_full"})
    return {"ok": True, "task_id": tid, "codes": codes, "training_cutoff": training_cutoff,
            "horizon_id": horizon_id,
            "note": "训练任务已提交：必须显式指定 training_cutoff/horizon_id 且经 Strict PIT Gate 构建多目标训练矩阵，产物按用途隔离版本化落盘（P0-01/P2-08）"}


@router.get("/models/artifacts")
def models_artifacts(code: str = ""):
    """列出已持久化的模型产物清单（P2-08 可观测）。"""
    try:
        from .models import persistence
        items = persistence.list_models(code or None)
    except Exception as e:
        items = []
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "artifacts": items}
    return {"ok": True, "count": len(items), "artifacts": items}


@router.get("/production/multi-model-status")
def production_multi_model_status(symbol: str = None):
    """§六 P1：逐模型生产状态矩阵（只读，真实 SQLite 查询，缺失如实标注）。"""
    from ..production import status as _prod_status
    return _prod_status.multi_model_status(symbol=symbol)
