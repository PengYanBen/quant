"""Phase 1 API：Feature Snapshots / Multi-Horizon Labels / Data Quality / PIT 校验 / 训练样本。

挂载方式：由 api.py 的 `router`（prefix=/api/prediction）`include_router` 本 router，
因此最终路径为 /api/prediction/feature-snapshots 等（复用认证/feature-gate，符合现有架构）。

审查报告修复：
- P1-2：删除生产 API 的 `today` 入参（成熟度只依据系统时间 + 真实行情可用时间 + 数据版本）；
        `today` 注入仅保留在 label_engine.compute_labels 供内部测试使用。
- P1-1：标签构建时落库日历版本元数据，PIT 校验时闭环核验权威性/覆盖。
- P0-2：数据快照落库 content_hash/row_count/日期范围/schema 等（经 data_versioning）。
- P2-1：labels/build 返回 input/inserted/reused/rejected 计数（count 保留为已持久化条数，向后兼容）。
- P2-2：feature_version 只允许为空（取当前 schema）或已注册版本，禁止随意贴版本号。

错误码：400 输入错误；422 数据不足/未成熟；404 不存在；500 内部错误(已脱敏)。
分页：page>=1, page_size 1..200。幂等：快照/标签按唯一键幂等。
"""
from __future__ import annotations

import re

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import (config, data_adapter, data_versioning as dv, feature_snapshot, label_engine,
               phase1_store, phase1_training, pit_validation)
from . import horizons as horizons_mod
from . import trading_calendar as tcal

router = APIRouter(tags=["prediction-phase1"])


def _err(code, msg):
    return JSONResponse(status_code=code, content={"ok": False, "error": msg})


def _load_df(symbol):
    """加载并校验历史行情；返回 (df, dq)。数据不可用返回 (None, dq)。"""
    df, dq = data_adapter.load_history(str(symbol).strip())
    if df is None or not getattr(dq, "ok", False):
        return None, dq
    return df, dq


def _save_data_snapshot(df, symbol=""):
    """Gate C P1-04：落库不可变行情快照（完整 OHLCV 内容 + 全精度 hash + 来源/复权版本）。"""
    fields = dv.data_snapshot_fields(df)
    return phase1_store.save_data_snapshot_metadata(
        str(symbol), fields["source"], fields["adjust"], fields["data_asof"],
        fields["content_hash"], content_hash=fields["content_hash"], row_count=fields["row_count"],
        date_min=fields["date_min"], date_max=fields["date_max"],
        schema_version=fields["schema_version"], fetched_at=fields["fetched_at"],
        content_json=fields.get("content_json"), source_version=fields.get("source_version"),
        adjust_method=fields.get("adjust_method"), adjust_factor_version=fields.get("adjust_factor_version"))


# ---------------- Feature Snapshots ----------------
class FeatureSnapshotReq(BaseModel):
    symbol: str = Field(..., description="6 位股票代码")
    anchor_date: str | None = None
    feature_version: str | None = None


@router.post("/feature-snapshots")
async def build_feature_snapshot(body: FeatureSnapshotReq):
    if not re.match(r"^\d{6}$", body.symbol.strip()):
        return _err(400, "symbol 需为 6 位数字代码")
    # P2-2：feature_version 只能为空或已注册版本
    if body.feature_version is not None and body.feature_version not in feature_snapshot.registered_feature_versions():
        return _err(400, "feature_version 未注册：%s（可选 %s）"
                    % (body.feature_version, ",".join(sorted(feature_snapshot.registered_feature_versions()))))
    try:
        df, dq = _load_df(body.symbol)
        if df is None:
            return JSONResponse(status_code=422, content={
                "ok": False, "error": "DATA_UNAVAILABLE", "detail": getattr(dq, "reason", "数据不可用")})
        snap = feature_snapshot.build_snapshot(body.symbol, df, anchor_date=body.anchor_date,
                                               feature_version=body.feature_version)
        sid = phase1_store.save_feature_snapshot(snap)
        _save_data_snapshot(df, body.symbol)
        return {"ok": True, "snapshot_id": sid, "snapshot": snap}
    except ValueError as e:
        return _err(400, str(e))
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)


@router.get("/feature-snapshots")
def list_feature_snapshots(symbol: str | None = None, page: int = 1, page_size: int = 50):
    return {"ok": True, **phase1_store.list_feature_snapshots(symbol=symbol, page=page, page_size=page_size)}


@router.get("/feature-snapshots/{snapshot_id}")
def get_feature_snapshot(snapshot_id: str):
    s = phase1_store.get_feature_snapshot(snapshot_id)
    if not s:
        return JSONResponse(status_code=404, content={"ok": False, "error": "snapshot 不存在"})
    return {"ok": True, "snapshot": s}


# ---------------- Multi-Horizon Labels ----------------
class LabelBuildReq(BaseModel):
    symbol: str
    anchor_dates: list[str] | None = None
    horizon_ids: list[str] | None = None
    n_anchors: int = 15
    # P1-2：生产 API 不再接受 today（成熟度由系统时间 + 真实行情 + 数据版本决定）


@router.post("/labels/build")
async def build_labels(body: LabelBuildReq):
    if not re.match(r"^\d{6}$", body.symbol.strip()):
        return _err(400, "symbol 需为 6 位数字代码")
    try:
        df, dq = _load_df(body.symbol)
        if df is None:
            return JSONResponse(status_code=422, content={
                "ok": False, "error": "DATA_UNAVAILABLE", "detail": getattr(dq, "reason", "数据不可用")})
        d = df.copy().reset_index(drop=True)
        d["date"] = __import__("pandas").to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        anchors = body.anchor_dates
        if not anchors:
            n = max(1, min(int(body.n_anchors or 15), max(1, len(d) - 1)))
            anchors = d["date"].tolist()[-n:]
        # P1-1：落库日历版本元数据，供后续 Strict PIT 闭环核验
        phase1_store.save_calendar_version(tcal.calendar_info())
        labels = label_engine.compute_labels(body.symbol, df, anchors, horizon_ids=body.horizon_ids)
        # P0-2 / P0-03：落库不可变数据快照（内容级），并捕获 snapshot_id 向下传递
        dsid = _save_data_snapshot(df, body.symbol)
        counts = phase1_store.save_labels(labels)
        by_status = {}
        for l in labels:
            by_status[l["label_status"]] = by_status.get(l["label_status"], 0) + 1
        persisted = counts.get("inserted_count", 0) + counts.get("reused_count", 0)
        # ---- P1-01（增量11）：Feature Snapshot 创建/保存不得静默吞；结果如实回报 ----
        attrs = dict(getattr(df, "attrs", {}) or {})
        provider = attrs.get("source") or "unknown"
        data_vintage_id = attrs.get("data_vintage_id")
        vendor_evidence_id = attrs.get("vendor_evidence_id")
        src_avail = attrs.get("fetched_at") or attrs.get("data_asof")
        feat_ok, feat_failed, feat_items = 0, 0, []
        for anc in anchors:
            try:
                snap = feature_snapshot.build_snapshot(
                    body.symbol, df, anchor_date=anc,
                    source_data_available_at=(src_avail or None),
                    source_data_snapshot_id=dsid)
                fsid = phase1_store.save_feature_snapshot(snap)
                feat_ok += 1
                feat_items.append({"anchor_date": anc, "status": "ok", "snapshot_id": fsid})
            except Exception as fe:  # noqa  记录而非静默吞
                feat_failed += 1
                feat_items.append({"anchor_date": anc, "status": "failed",
                                   "error": "%s: %s" % (type(fe).__name__, fe)})
        feat_status = "ok" if feat_failed == 0 else ("partial" if feat_ok > 0 else "failed")
        feature_snapshot_results = {"status": feat_status, "ok_count": feat_ok,
                                    "failed_count": feat_failed, "items": feat_items}

        # ---- P1-02（增量11）：多目标标签保存结果如实反映 complete/partial/failed ----
        mt_result = {"status": "failed", "counts": None, "by_status": {}, "error": None}
        try:
            mt_labels = label_engine.compute_multitarget_labels(
                body.symbol, df, anchors, horizon_ids=body.horizon_ids, snapshot_id=dsid,
                provider=provider, dataset="ohlcv",
                data_vintage_id=data_vintage_id, vendor_evidence_id=vendor_evidence_id)
            mt_counts = phase1_store.save_multitarget_labels(mt_labels)
            for l in mt_labels:
                mt_result["by_status"][l["label_status"]] = mt_result["by_status"].get(l["label_status"], 0) + 1
            mt_result["counts"] = mt_counts
            ins = int(mt_counts.get("inserted_count", 0) or 0)
            reu = int(mt_counts.get("reused_count", 0) or 0)
            rej = int(mt_counts.get("rejected_count", 0) or 0)
            if rej == 0 and ins > 0:
                mt_result["status"] = "complete"
            elif ins > 0 or reu > 0:
                mt_result["status"] = "partial"
            else:
                mt_result["status"] = "failed"
            if rej > 0:
                mt_result["error"] = "multitarget_rejected_count=%d" % rej
        except Exception as e:  # noqa
            mt_result["status"] = "failed"
            mt_result["error"] = "%s: %s" % (type(e).__name__, e)

        # 整体 ok：只有「快照全成功 + 多目标完整 + close 标签无拒绝」才算完整成功
        close_rej = int(counts.get("rejected_count", 0) or 0)
        overall_ok = (feat_status == "ok") and (mt_result["status"] == "complete") and close_rej == 0
        if overall_ok:
            overall_status = "complete"
        elif (feat_status in ("ok", "partial") and mt_result["status"] in ("complete", "partial")):
            overall_status = "partial"
        else:
            overall_status = "failed"
        return {"ok": overall_ok, "status": overall_status, "symbol": body.symbol,
                "count": persisted, "counts": counts, "by_status": by_status, "labels": labels,
                "data_snapshot_id": dsid,
                "feature_snapshot_results": feature_snapshot_results,
                "multitarget": mt_result}
    except ValueError as e:
        return _err(400, str(e))
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)


@router.get("/labels")
def list_labels(symbol: str | None = None, horizon: str | None = None, status: str | None = None,
                page: int = 1, page_size: int = 100):
    return {"ok": True, **phase1_store.list_labels(symbol=symbol, horizon=horizon, status=status,
                                                    page=page, page_size=page_size)}


@router.get("/labels/maturity")
def labels_maturity(symbol: str | None = None):
    return {"ok": True, **phase1_store.label_maturity_summary(symbol=symbol)}


@router.get("/labels/{symbol}/{anchor_date}")
def labels_for_anchor(symbol: str, anchor_date: str):
    rows = phase1_store.get_labels(symbol, anchor_date=anchor_date)
    return {"ok": True, "symbol": symbol, "anchor_date": anchor_date, "count": len(rows), "labels": rows}


# ---------------- Training Samples (P0-1 强制执行入口) ----------------
class TrainingSamplesReq(BaseModel):
    symbol: str
    prediction_cutoff: str
    horizon: str | None = None
    expected_feature_version: str | None = None


@router.post("/training-samples")
async def training_samples(body: TrainingSamplesReq):
    """返回在 prediction_cutoff 时点 PIT 合格的训练样本 + 逐条排除原因。

    这是模型训练数据的统一入口：Phase 2 模型必须经此（或内部同等 builder）取样本，
    不得自读 SQLite 后自行过滤，避免未来标签泄漏。
    """
    if not re.match(r"^\d{6}$", body.symbol.strip()):
        return _err(400, "symbol 需为 6 位数字代码")
    try:
        res = phase1_training.build_training_dataset_from_store(
            body.symbol, prediction_cutoff=body.prediction_cutoff, horizon=body.horizon,
            expected_feature_version=body.expected_feature_version)
        # 不回传完整 samples 明细以外的东西；保留可读结构
        return {"ok": True, **res}
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)


# ---------------- Data Quality / PIT ----------------
@router.get("/data-quality/snapshots")
def data_quality_snapshots(symbol: str | None = None, limit: int = 200):
    return {"ok": True, "data_snapshots": phase1_store.list_data_snapshots(symbol=symbol, limit=limit),
            "feature_snapshots": phase1_store.list_feature_snapshots(symbol=symbol, page=1, page_size=50)["items"]}


@router.get("/pit/validation")
def pit_validation_endpoint(symbol: str | None = None, anchor_date: str | None = None,
                            prediction_cutoff: str | None = None, mode: str = pit_validation.STRICT_MODE,
                            snapshot_id: str | None = None, expected_feature_version: str | None = None):
    snap = None
    if snapshot_id:
        snap = phase1_store.get_feature_snapshot(snapshot_id)
    elif symbol and anchor_date:
        items = phase1_store.list_feature_snapshots(symbol=symbol, page=1, page_size=200)["items"]
        cand = [s for s in items if s.get("anchor_date") == anchor_date]
        snap = cand[0] if cand else None
    labels = phase1_store.get_labels(symbol, anchor_date=anchor_date) if (symbol and anchor_date) else None
    if snap is None and labels is None and symbol is None:
        return _err(400, "需提供 snapshot_id 或 symbol+anchor_date")
    cutoff = prediction_cutoff or anchor_date
    pdv = (labels[0].get("price_data_version") if labels else (snap.get("source_data_version") if snap else None))
    # P1-1：闭环核验交易日历权威性/覆盖
    cal_info = tcal.calendar_info()
    cal_versions = phase1_store.calendar_versions_map()
    result = pit_validation.strict_pit_eligible(
        mode=mode, snapshot=snap, labels=labels, prediction_cutoff=cutoff,
        expected_feature_version=expected_feature_version, price_data_version=pdv,
        calendar_info=cal_info, calendar_versions=cal_versions)
    return {"ok": True, "snapshot_id": (snap or {}).get("snapshot_id"),
            "label_count": (len(labels) if labels else 0),
            "prediction_cutoff": cutoff, **result}


# ---------------- 增量11 Task C：采集与数据质量状态面板（真实 DB 查询） ----------------
@router.get("/collector/status")
def collector_status(symbol: str | None = None):
    try:
        from .collector import status_service
        return {"ok": True, **status_service.quality_status(symbol=symbol)}
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)


@router.get("/collector/runs")
def collector_runs(limit: int = 20):
    try:
        from .collector import collection_repository as _cr
        return {"ok": True, "runs": _cr.list_runs(limit=limit)}
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)


# ---------------- 增量12：采集调度器健康 / 手动运行 / 失败重试 ----------------
@router.get("/collector/scheduler/health")
def collector_scheduler_health():
    try:
        from .collector import scheduler as _sch
        return {"ok": True, **_sch.health()}
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)


@router.post("/collector/run")
def collector_run(trade_date: str | None = None, force: bool = False, symbols: str | None = None):
    try:
        import os as _os
        from .collector import scheduler as _sch
        syms = [x.strip() for x in (symbols or _os.getenv("COLLECTOR_SYMBOLS", "")).split(",") if x.strip()]
        if not syms:
            return _err(400, "无 symbols：请在请求参数或 COLLECTOR_SYMBOLS 中提供")
        res = _sch.run_once(syms, trade_date=trade_date, force=force)
        return {"ok": res.get("status") not in ("failed", "error", "locked"), **res}
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)


@router.post("/collector/retry")
def collector_retry(trade_date: str | None = None):
    try:
        from .collector import collector_service as _cs
        return {"ok": True, **_cs.retry_failed(trade_date=trade_date)}
    except Exception as e:  # noqa
        return _err(500, "内部错误：%s" % type(e).__name__)
