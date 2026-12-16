"""六周期标签引擎（Phase 1 · Task A）+ 审查报告 P0-2 / P1-6 修复。

核心定义（严格按任务书 §3）：
- return_h = target_price / anchor_price - 1
- target_date 必须由**交易日历**确定（anchor_date 之后第 N 个交易日），不得用个股 DataFrame 行偏移。
- 停牌/缺失行情/未成熟必须分状态标记：pending / mature / unavailable / invalid，不得当作零收益。

P0-2：price_data_version 现由 data_versioning 计算（来源元数据 + 内容级 SHA-256），
      历史 K 线被修订即产生新版本，不会用 INSERT OR IGNORE 静默复用旧标签。
P1-6：label_available_at 由「日期」升级为「带时区时间戳（目标日收盘后 15:00）」。

本模块不写库；由 phase1_store 落库（幂等由唯一键保证）。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import horizons as horizons_mod
from . import trading_calendar as tcal
from . import data_versioning as dv

CALC_VERSION = "label_v1"
MARKET_CLOSE_SUFFIX = "T15:00:00+08:00"   # 日线收盘价在目标日 15:00 收盘后可用

PENDING = "pending"
MATURE = "mature"
UNAVAILABLE = "unavailable"
INVALID = "invalid"


def _det(parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
                          .encode("utf-8")).hexdigest()[:20]


def price_data_version(df) -> str:
    """行情数据版本（含内容级指纹，P0-2）：source|adjust|data_asof + content hash。"""
    return dv.price_data_version(df)


def _calendar_version(explicit=None) -> str:
    if explicit:
        return str(explicit)
    info = tcal.calendar_info()
    return str(info.get("version") or info.get("source") or "unknown")


def _norm_date(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def _close_ts(date_str) -> str:
    """目标日收盘后可用时刻（带时区时间戳，P1-6）。"""
    return "%s%s" % (date_str, MARKET_CLOSE_SUFFIX)


def compute_labels(symbol, df, anchor_dates, horizon_ids=None, today=None,
                   calc_version=CALC_VERSION, calendar_version=None) -> list:
    """计算若干 anchor_date 的六周期标签。返回 label dict 列表（含状态与原因）。

    today 可注入用于测试（默认系统当天 normalize）。成熟判定 = target_date <= today 且目标日行情存在。
    注意：today 只用于「当前是否成熟」判定；进入历史训练集还需 label_available_at <= prediction_cutoff
    （由 pit_validation / phase1_training 再次过滤，防未来泄漏）。
    """
    symbol = str(symbol).strip()
    hcfgs = (horizons_mod.resolve_horizons(horizon_ids) if horizon_ids
             else horizons_mod.list_horizons())
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.today().normalize()
    cal_ver = _calendar_version(calendar_version)
    cal_info = tcal.calendar_info()
    cal_id = str(cal_info.get("calendar_version_id") or "")
    pdv = price_data_version(df)

    d = df.copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    close_by_date = {}
    for _, row in d.iterrows():
        if pd.notna(row.get("close")):
            close_by_date[row["date"]] = float(row["close"])
    date_max = d["date"].max() if len(d) else None

    if not isinstance(anchor_dates, (list, tuple)):
        anchor_dates = [anchor_dates]

    out = []
    for anchor_raw in anchor_dates:
        anchor = _norm_date(anchor_raw)
        # anchor 合法性
        if not tcal.is_trading_day(anchor):
            for hcfg in hcfgs:
                out.append(_mk(symbol, anchor, hcfg, None, None, None, INVALID,
                               "anchor_not_trading_day", cal_ver, pdv, calc_version, cal_id))
            continue
        anchor_price = close_by_date.get(anchor)
        if anchor_price is None or anchor_price <= 0:
            for hcfg in hcfgs:
                out.append(_mk(symbol, anchor, hcfg, None, None, None, INVALID,
                               "anchor_bar_missing", cal_ver, pdv, calc_version, cal_id))
            continue

        for hcfg in hcfgs:
            N = int(hcfg["trading_days"])
            target = tcal.next_trading_day(anchor, N)
            if target is None:
                out.append(_mk(symbol, anchor, hcfg, None, anchor_price, None, INVALID,
                               "calendar_coverage_insufficient", cal_ver, pdv, calc_version, cal_id))
                continue
            rec = _mk(symbol, anchor, hcfg, target, anchor_price, None, None, None, cal_ver, pdv, calc_version, cal_id)
            if pd.Timestamp(target) > today:
                rec.update(label_status=PENDING, label_reason="target_not_reached",
                           label_available_at=_close_ts(target))  # 预期可用时点（目标日收盘后）
            else:
                tp = close_by_date.get(target)
                if tp is None:
                    if date_max is not None and target <= date_max:
                        reason = "target_bar_missing_suspension"      # 区间内但目标日无 K 线：停牌/缺失
                    else:
                        reason = "target_bar_missing_data_not_updated_or_delisted"
                    rec.update(label_status=UNAVAILABLE, label_reason=reason, label_available_at=None)
                elif tp <= 0:
                    rec.update(label_status=INVALID, label_reason="target_price_invalid", label_available_at=None)
                else:
                    ret = tp / anchor_price - 1.0
                    rec.update(label_status=MATURE, label_reason="ok", target_price=round(tp, 4),
                               raw_return=round(ret, 6), adjusted_return=round(ret, 6),
                               label_available_at=_close_ts(target))  # 目标日收盘后可用
            out.append(rec)
    return out


def _mk(symbol, anchor, hcfg, target, anchor_price, target_price, status, reason,
        cal_ver, pdv, calc_version, cal_id="") -> dict:
    hid = hcfg["horizon_id"]
    rec = {
        "label_id": _det(["mhl", symbol, anchor, hid, pdv, calc_version]),
        "symbol": symbol, "anchor_date": anchor, "horizon": hid, "target_date": target,
        "anchor_price": (round(anchor_price, 4) if anchor_price is not None else None),
        "target_price": target_price, "raw_return": None, "adjusted_return": None,
        "label_status": status, "label_reason": reason, "label_available_at": None,
        "trading_calendar_version": cal_ver, "price_data_version": pdv,
        "calculation_version": calc_version, "calendar_version_id": cal_id,
    }
    return rec


# ================= 增量9 Task A：多目标 OHLC + 持有期路径标签（交易日历 T+N） =================
MT_LABEL_SCHEMA_VERSION = "multitarget_label_v2"
MT_CALC_VERSION = "multitarget_label_v1"


def _mt_mk(symbol, anchor, hcfg, target, anchor_price, status, reason,
           cal_id, pdv, adj_ver, snapshot_id, calc_version,
           provider=None, dataset=None, data_vintage_id=None, vendor_evidence_id=None):
    hid = hcfg["horizon_id"]
    return {
        "label_id": _det(["mtl", symbol, anchor, hid, pdv or "", calc_version]),
        "symbol": symbol, "anchor_date": anchor, "horizon": hid, "target_date": target,
        "anchor_price": (round(float(anchor_price), 4) if anchor_price is not None else None),
        "target_open": None, "target_high": None, "target_low": None, "target_close": None,
        "target_return": None,
        "path_max_high": None, "path_min_low": None, "path_max_date": None, "path_min_date": None,
        "path_max_return": None, "path_min_return": None,
        "reference_return_from_anchor_close": None, "executable_return_from_next_open": None,
        "label_status": status, "label_reason": reason, "label_available_at": None,
        "price_data_version": pdv, "snapshot_id": snapshot_id, "adjustment_version": adj_ver,
        "calendar_version_id": cal_id, "calculation_version": calc_version,
        "label_schema_version": MT_LABEL_SCHEMA_VERSION,
        # P0-04（增量10）：Vendor Vintage 证据关联字段（真实关联由调用方传入，缺失即 None，绝不猜测）
        "provider": provider, "dataset": dataset,
        "data_vintage_id": data_vintage_id, "vendor_evidence_id": vendor_evidence_id,
    }


def _normalize_ohlcv(symbol, df):
    """Task F1（增量10）：标签计算前的行情标准化（不依赖输入 DataFrame 原始行顺序）。

    - 必需列检查（date/open/high/low/close）；
    - 按日期升序排序并重置索引（路径按日期位置计算，必须先排序）；
    - 重复日期拒绝（避免路径被重复行污染）；
    - OHLC 必须为有限数值、正数，且满足 high>=max(open,close)、low<=min(open,close)。
    任一项不满足 → 抛 ValueError（fail-closed，不用坏数据算标签）。
    返回标准化后的 DataFrame（date 为 YYYY-MM-DD 字符串）。
    """
    need = ["date", "open", "high", "low", "close"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError("ohlcv_required_columns_missing:%s" % ",".join(miss))
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].isna().any():
        raise ValueError("ohlcv_invalid_date_rows=%d" % int(d["date"].isna().sum()))
    d = d.sort_values("date").reset_index(drop=True)
    if d["date"].duplicated().any():
        dups = d["date"][d["date"].duplicated()].dt.strftime("%Y-%m-%d").unique().tolist()
        raise ValueError("ohlcv_duplicate_dates:%s" % ",".join(dups[:5]))
    for c in ("open", "high", "low", "close"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    finite = (np.isfinite(d["open"]) & np.isfinite(d["high"]) &
              np.isfinite(d["low"]) & np.isfinite(d["close"]))
    if (~finite).any():
        raise ValueError("ohlcv_nonfinite_rows=%d" % int((~finite).sum()))
    nonpos = (d[["open", "high", "low", "close"]] <= 0).any(axis=1)
    if nonpos.any():
        raise ValueError("ohlcv_nonpositive_price_rows=%d" % int(nonpos.sum()))
    hi_bad = d["high"] + 1e-9 < d[["open", "close"]].max(axis=1)
    lo_bad = d["low"] - 1e-9 > d[["open", "close"]].min(axis=1)
    if (hi_bad | lo_bad).any():
        raise ValueError("ohlcv_relation_violation_rows=%d" % int((hi_bad | lo_bad).sum()))
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d


def compute_multitarget_labels(symbol, df, anchor_dates, horizon_ids=None, today=None,
                               snapshot_id=None, calc_version=MT_CALC_VERSION, calendar_version=None,
                               provider=None, dataset=None, data_vintage_id=None, vendor_evidence_id=None):
    """生成多目标标签：目标日 OHLC（T+N，交易日历）+ 持有期路径 max/min。

    Task F（增量10）：
    - F1：先做行情标准化（排序/重复/必需列/有限正数/关系校验），不依赖输入行顺序；
    - F3：目标日缺 K 线不臆断停牌，标记 missing_bar_unverified / provider_data_gap_or_delisted；
    - F4：同时给出参考收益(reference_return_from_anchor_close)与可执行收益(executable_return_from_next_open)；
    - P0-04：携带 provider/dataset/data_vintage_id/vendor_evidence_id 证据关联字段。
    持有期路径区间 = (anchor_date, target_date]。
    """
    symbol = str(symbol).strip()
    hcfgs = (horizons_mod.resolve_horizons(horizon_ids) if horizon_ids
             else horizons_mod.list_horizons())
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.today().normalize()
    cal_info = tcal.calendar_info()
    cal_id = str(cal_info.get("calendar_version_id") or "")
    if calendar_version:
        cal_id = str(calendar_version)
    pdv = price_data_version(df)
    adj_ver = (dict(getattr(df, "attrs", {}) or {})).get("adjust_factor_version")
    d = _normalize_ohlcv(symbol, df)
    rows = {r["date"]: i for i, r in d.iterrows()}
    o = pd.to_numeric(d["open"], errors="coerce").tolist()
    hi = pd.to_numeric(d["high"], errors="coerce").tolist()
    lo = pd.to_numeric(d["low"], errors="coerce").tolist()
    cl = pd.to_numeric(d["close"], errors="coerce").tolist()
    date_max = d["date"].max() if len(d) else None
    if not isinstance(anchor_dates, (list, tuple)):
        anchor_dates = [anchor_dates]
    ev = dict(provider=provider, dataset=dataset, data_vintage_id=data_vintage_id,
              vendor_evidence_id=vendor_evidence_id)

    def _mk(*a, **k):
        r = _mt_mk(*a, **k)
        r.update(ev)
        return r

    out = []
    for anchor_raw in anchor_dates:
        anchor = _norm_date(anchor_raw)
        if not tcal.is_trading_day(anchor):
            for h in hcfgs:
                out.append(_mk(symbol, anchor, h, None, None, INVALID, "anchor_not_trading_day", cal_id, pdv, adj_ver, snapshot_id, calc_version))
            continue
        ai = rows.get(anchor)
        if ai is None or cl[ai] is None or pd.isna(cl[ai]) or cl[ai] <= 0:
            for h in hcfgs:
                out.append(_mk(symbol, anchor, h, None, None, INVALID, "anchor_bar_missing", cal_id, pdv, adj_ver, snapshot_id, calc_version))
            continue
        ap = float(cl[ai])
        for hcfg in hcfgs:
            N = int(hcfg["trading_days"])
            target = tcal.next_trading_day(anchor, N)
            if target is None:
                out.append(_mk(symbol, anchor, hcfg, None, ap, INVALID, "calendar_coverage_insufficient", cal_id, pdv, adj_ver, snapshot_id, calc_version))
                continue
            target = str(target)
            rec = _mk(symbol, anchor, hcfg, target, ap, None, None, cal_id, pdv, adj_ver, snapshot_id, calc_version)
            if pd.Timestamp(target) > today:
                rec.update(label_status=PENDING, label_reason="target_not_reached", label_available_at=_close_ts(target))
                out.append(rec); continue
            ti = rows.get(target)
            if ti is None:
                # F3：不臆断停牌；缺目标日 K 线即「未证实缺失」，区分区间内缺口与未更新/退市
                reason = ("missing_bar_unverified" if (date_max is not None and target <= date_max)
                          else "provider_data_gap_or_delisted")
                rec.update(label_status=UNAVAILABLE, label_reason=reason, label_available_at=None)
                out.append(rec); continue
            if ti <= ai:
                rec.update(label_status=INVALID, label_reason="target_before_anchor", label_available_at=None)
                out.append(rec); continue
            seg = list(range(ai + 1, ti + 1))
            highs = [hi[k] for k in seg]
            lows = [lo[k] for k in seg]
            if any(v is None or pd.isna(v) for v in highs) or any(v is None or pd.isna(v) for v in lows):
                rec.update(label_status=UNAVAILABLE, label_reason="path_incomplete", label_available_at=None)
                out.append(rec); continue
            tc = cl[ti]
            if tc is None or pd.isna(tc) or tc <= 0:
                rec.update(label_status=INVALID, label_reason="target_price_invalid", label_available_at=None)
                out.append(rec); continue
            maxh = max(highs); minl = min(lows)
            maxk = seg[highs.index(maxh)]; mink = seg[lows.index(minl)]
            # F4：参考收益(anchor 收盘买入) vs 可执行收益(anchor 后首个交易日开盘买入)
            ref_ret = round(float(tc) / ap - 1.0, 6)
            exec_ret = None
            nxt = ai + 1
            if nxt < len(d) and o[nxt] is not None and not pd.isna(o[nxt]) and o[nxt] > 0:
                exec_ret = round(float(tc) / float(o[nxt]) - 1.0, 6)
            rec.update(
                label_status=MATURE, label_reason="ok",
                target_open=round(float(o[ti]), 4), target_high=round(float(hi[ti]), 4),
                target_low=round(float(lo[ti]), 4), target_close=round(float(tc), 4),
                target_return=ref_ret,
                reference_return_from_anchor_close=ref_ret,
                executable_return_from_next_open=exec_ret,
                path_max_high=round(float(maxh), 4), path_min_low=round(float(minl), 4),
                path_max_date=d["date"].iloc[maxk], path_min_date=d["date"].iloc[mink],
                path_max_return=round(float(maxh) / ap - 1.0, 6),
                path_min_return=round(float(minl) / ap - 1.0, 6),
                label_available_at=_close_ts(target),
            )
            out.append(rec)
    return out
