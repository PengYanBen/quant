"""六周期标签引擎（Phase 1 · Task A）。

核心定义（严格按任务书 §3）：
- return_h = target_price / anchor_price - 1
- target_date 必须由**交易日历**确定（anchor_date 之后第 N 个交易日），不得用个股 DataFrame 行偏移。
- 停牌/缺失行情/未成熟必须分状态标记：pending / mature / unavailable / invalid，不得当作零收益。

状态含义：
- pending      : 目标交易日尚未到达（target_date > today），标签尚不可训练。
- mature       : 目标交易日已到达，且该股在目标日有有效收盘价，标签可用。
- unavailable  : 目标交易日已到达，但该股目标日无行情（停牌/缺失/数据未更新/退市），不可训练。
- invalid      : anchor 非法（非交易日/无 anchor 行情）或日历覆盖不足，无法定义标签。

本模块不写库；由 phase1_store 落库（幂等由唯一键保证）。
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from . import horizons as horizons_mod
from . import trading_calendar as tcal

CALC_VERSION = "label_v1"

PENDING = "pending"
MATURE = "mature"
UNAVAILABLE = "unavailable"
INVALID = "invalid"


def _det(parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str)
                          .encode("utf-8")).hexdigest()[:20]


def price_data_version(df) -> str:
    """行情数据版本：优先 attrs.data_asof，其次最后日期 + 来源 + 复权。"""
    attrs = dict(getattr(df, "attrs", {}) or {})
    asof = attrs.get("data_asof") or (str(df["date"].iloc[-1]) if len(df) else "na")
    return "%s|%s|%s" % (asof, attrs.get("source", "unknown"), attrs.get("adjust", "unknown"))


def _calendar_version(explicit=None) -> str:
    if explicit:
        return str(explicit)
    info = tcal.calendar_info()
    return str(info.get("version") or info.get("source") or "unknown")


def _norm_date(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def compute_labels(symbol, df, anchor_dates, horizon_ids=None, today=None,
                   calc_version=CALC_VERSION, calendar_version=None) -> list:
    """计算若干 anchor_date 的六周期标签。返回 label dict 列表（含状态与原因）。

    today 可注入用于测试（默认系统当天 normalize）。成熟判定 = target_date <= today 且目标日行情存在。
    """
    symbol = str(symbol).strip()
    hcfgs = (horizons_mod.resolve_horizons(horizon_ids) if horizon_ids
             else horizons_mod.list_horizons())
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.today().normalize()
    cal_ver = _calendar_version(calendar_version)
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
                               "anchor_not_trading_day", cal_ver, pdv, calc_version))
            continue
        anchor_price = close_by_date.get(anchor)
        if anchor_price is None or anchor_price <= 0:
            for hcfg in hcfgs:
                out.append(_mk(symbol, anchor, hcfg, None, None, None, INVALID,
                               "anchor_bar_missing", cal_ver, pdv, calc_version))
            continue

        for hcfg in hcfgs:
            N = int(hcfg["trading_days"])
            target = tcal.next_trading_day(anchor, N)
            if target is None:
                out.append(_mk(symbol, anchor, hcfg, None, anchor_price, None, INVALID,
                               "calendar_coverage_insufficient", cal_ver, pdv, calc_version))
                continue
            rec = _mk(symbol, anchor, hcfg, target, anchor_price, None, None, None, cal_ver, pdv, calc_version)
            if pd.Timestamp(target) > today:
                rec.update(label_status=PENDING, label_reason="target_not_reached",
                           label_available_at=target)  # 预期可用日（目标日收盘后）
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
                               label_available_at=target)  # 日线收盘价在目标日收盘后可用
            out.append(rec)
    return out


def _mk(symbol, anchor, hcfg, target, anchor_price, target_price, status, reason,
        cal_ver, pdv, calc_version) -> dict:
    hid = hcfg["horizon_id"]
    rec = {
        "label_id": _det(["mhl", symbol, anchor, hid, pdv, calc_version]),
        "symbol": symbol, "anchor_date": anchor, "horizon": hid, "target_date": target,
        "anchor_price": (round(anchor_price, 4) if anchor_price is not None else None),
        "target_price": target_price, "raw_return": None, "adjusted_return": None,
        "label_status": status, "label_reason": reason, "label_available_at": None,
        "trading_calendar_version": cal_ver, "price_data_version": pdv,
        "calculation_version": calc_version,
    }
    return rec
