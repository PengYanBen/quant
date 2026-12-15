"""Phase 1 API：Feature Snapshots / Multi-Horizon Labels / Data Quality / PIT 校验。

挂载方式：由 api.py 的 `router`（prefix=/api/prediction）`include_router` 本 router，
因此最终路径为 /api/prediction/feature-snapshots 等（复用认证/feature-gate，符合现有架构）。

错误码：400 输入错误；422 数据不足/未成熟；404 不存在；500 内部错误(已脱敏)。
分页：page>=1, page_size 1..200。幂等：快照/标签按唯一键幂等。
"""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import config, data_adapter, feature_snapshot, label_engine, phase1_store, pit_validation
from . import horizons as horizons_mod

router = APIRouter(tags=["prediction-phase1"])


def _err(code, msg):
    return JSONResponse(status_code=code, content={"ok": False, "error": msg})


def _load_df(symbol):
    """加载并校验历史行情；返回 (df, dq)。数据不可用返回 (None, dq)。"""
    df, dq = data_adapter.load_history(str(symbol).strip())
    if df is None or not getattr(dq, "ok", False):
        return None, dq
    return df, dq


# ---------------- Feature Snapshots ----------------
class FeatureSnapshotReq(BaseModel):
    symbol: str = Field(..., description="6 位股票代码")
    anchor_date: str | None = None
    feature_version: str | None = None


@router.post("/feature-snapshots")
async def build_feature_snapshot(body: FeatureSnapshotReq):
    import re
    if not re.match(r"^\d{6}$", body.symbol.strip()):
        return _err(400, "symbol 需为 6 位数字代码")
    try:
        df, dq = _load_df(body.symbol)
        if df is None:
            return JSONResponse(status_code=422, content={
                "ok": False, "error": "DATA_UNAVAILABLE", "detail": getattr(dq, "reason", "数据不可用")})
        snap = feature_snapshot.build_snapshot(body.symbol, df, anchor_date=body.anchor_date,
                                               feature_version=body.feature_version)
        sid = phase1_store.save_feature_snapshot(snap)
        phase1_store.save_data_snapshot_metadata(
            body.symbol, getattr(dq, "source", None), getattr(dq, "adjust", None),
            getattr(dq, "data_asof", None), snap.get("source_data_version"))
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
    today: str | None = None


@router.post("/labels/build")
async def build_labels(body: LabelBuildReq):
    import re
    if not re.match(r"^\d{6}$", body.symbol.strip()):
        return _err(400, "symbol 需为 6 位数字代码")
    try:
        df, dq = _load_df(body.symbol)
        if df is None:
            return JSONResponse(status_code=422, content={
                "ok": False, "error": "DATA_UNAVAILABLE", "detail": getattr(dq, "reason", "数据不可用")})
        import pandas as pd
        d = df.copy().reset_index(drop=True)
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        anchors = body.anchor_dates
        if not anchors:
            n = max(1, min(int(body.n_anchors or 15), max(1, len(d) - 1)))
            anchors = d["date"].tolist()[-n:]
        labels = label_engine.compute_labels(body.symbol, df, anchors, horizon_ids=body.horizon_ids,
                                             today=body.today)
        n_saved = phase1_store.save_labels(labels)
        by_status = {}
        for l in labels:
            by_status[l["label_status"]] = by_status.get(l["label_status"], 0) + 1
        return {"ok": True, "symbol": body.symbol, "count": n_saved,
                "by_status": by_status, "labels": labels}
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
    result = pit_validation.strict_pit_eligible(
        mode=mode, snapshot=snap, labels=labels, prediction_cutoff=cutoff,
        expected_feature_version=expected_feature_version, price_data_version=pdv)
    return {"ok": True, "snapshot_id": (snap or {}).get("snapshot_id"),
            "label_count": (len(labels) if labels else 0), **result}
