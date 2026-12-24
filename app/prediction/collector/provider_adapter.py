"""增量11 Task A：行情 provider 适配。

复用 data_adapter 的严格读取与校验；记录**真实系统首次观察时间**（first_observed_at）。
东财/akshare 不提供历史发布时刻 → vendor_published_at 明确为非真实值（None），绝不伪造。

增量29（Strict PIT 证据链修复）：
- P0-01 复权证据：采集时**真实抓取未复权(raw, VERIFIED_RAW)行情**并与已取得的前复权(qfq)行情交叉，
  以「raw/qfq 内容指纹 + 最新价复权因子合理性」构造可验证的 `adjust_factor_version`（形如
  `adj_ev:v1:raw=<src>/<hash16>:qfq=<src>/<hash16>`），**绝不写死虚构版本、绝不用当前因子冒充历史因子**。
  若 raw 不可得/未通过 VERIFIED_RAW 或因子不合理 → 返回 ok=False，**不写 adjust_factor_version**，
  该 data snapshot 的 local_capture 证据将保持 failed 并如实 BLOCKED。
- P0-02 交易日历：由 collector_service 在采集时持久化权威日历版本（见 collector_service）。
"""
from __future__ import annotations

from .. import data_adapter
from .. import timeutil


def _derive_adjust_evidence(symbol, qfq_df, days, qfq_source):
    """基于真实未复权(raw, VERIFIED_RAW)+前复权(qfq)行情构造可验证复权证据。

    返回 dict；任一真实性条件不满足 → {"ok": False, "reason": ...}（调用方不得据此写版本）。
    """
    try:
        from ..research import raw_data
        from .. import data_versioning as dv
        from .. import config as _cfg
    except Exception as e:  # noqa
        return {"ok": False, "reason": "import_error:%s" % e}
    days = int(days or getattr(_cfg, "PREDICTION_HISTORY_DAYS", 1500))
    try:
        raw_df, rq = raw_data.load_raw(str(symbol), days=days)
    except Exception as e:  # noqa
        return {"ok": False, "reason": "raw_fetch_error:%s" % type(e).__name__}
    if not (rq.get("ok") and rq.get("status") == "VERIFIED_RAW" and raw_df is not None and len(raw_df)):
        return {"ok": False, "reason": "raw_unverified:%s/%s" % (rq.get("status"), rq.get("reason"))}
    try:
        raw_chash = dv.content_hash(raw_df)
        qfq_chash = dv.content_hash(qfq_df)
    except Exception as e:  # noqa
        return {"ok": False, "reason": "content_hash_error:%s" % type(e).__name__}
    try:
        rl = float(raw_df["close"].iloc[-1]); ql = float(qfq_df["close"].iloc[-1])
        latest_factor = (ql / rl) if rl else None
    except Exception:
        latest_factor = None
    # 合理性门槛：前复权最新价应≈未复权最新价（因子≈1）；越界视为证据不可信，不构造
    if latest_factor is None or not (0.8 <= latest_factor <= 1.2):
        return {"ok": False, "reason": "latest_factor_implausible:%s" % latest_factor}
    raw_src = rq.get("source") or "?"
    ver = "adj_ev:v1:raw=%s/%s:qfq=%s/%s" % (
        raw_src, (raw_chash or "")[:16], qfq_source or "?", (qfq_chash or "")[:16])
    return {"ok": True, "adjust_factor_version": ver, "raw_source": raw_src,
            "raw_status": rq.get("status"), "raw_content_hash": raw_chash,
            "qfq_content_hash": qfq_chash, "latest_factor": round(latest_factor, 6),
            "raw_rows": int(len(raw_df)), "cross_vendor": (raw_src != (qfq_source or raw_src))}


def fetch_history(symbol, days=None):
    """抓取单只股票历史日线(qfq)。返回 (df, data_quality, meta)。

    meta: symbol/provider/first_observed_at(真实观察时间)/data_as_of/vendor_published_at(供应商无→None)/
          ok/reason，增量29 附 adjust_evidence / adjust_factor_version(仅当真实可证)。
    """
    df, q = data_adapter.load_history(str(symbol), days=days)
    first_observed_at = timeutil.now_iso()
    attrs = dict(getattr(df, "attrs", {}) or {}) if df is not None else {}
    qfq_source = getattr(q, "source", None) or attrs.get("source") or "unknown"
    meta = {
        "symbol": str(symbol),
        "provider": qfq_source,
        "first_observed_at": first_observed_at,
        "data_asof": getattr(q, "data_asof", None) or attrs.get("data_asof"),
        "vendor_published_at": None,   # 明确：供应商无历史发布时刻，不伪造
        "ok": bool(getattr(q, "ok", False)),
        "reason": getattr(q, "reason", None),
    }
    if meta["ok"] and df is not None and len(df):
        ev = _derive_adjust_evidence(symbol, df, days, qfq_source)
        meta["adjust_evidence"] = ev
        if ev.get("ok"):
            df.attrs["adjust_factor_version"] = ev["adjust_factor_version"]
            meta["adjust_factor_version"] = ev["adjust_factor_version"]
        else:
            meta["adjust_factor_version"] = None
    return df, q, meta
