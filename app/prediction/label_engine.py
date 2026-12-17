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
from . import timeutil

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
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp(timeutil.today_str())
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
           provider=None, dataset=None, data_vintage_id=None, vendor_evidence_id=None, local_capture_evidence_id=None):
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
        "data_vintage_id": data_vintage_id, "vendor_evidence_id": vendor_evidence_id, "local_capture_evidence_id": local_capture_evidence_id,
        "path_max_return_from_entry": None, "path_min_return_from_entry": None,
        "calculation_rule_version": None,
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
                               provider=None, dataset=None, data_vintage_id=None, vendor_evidence_id=None,
                               local_capture_evidence_id=None, vendor_published_at=None,
                               label_observed_at=None, label_availability_source=None,
                               content_hash=None, evidence_verification_status=None):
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
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp(timeutil.today_str())
    cal_info = tcal.calendar_info()
    cal_id = str(cal_info.get("calendar_version_id") or "")
    days = None
    if calendar_version:
        # P0-02（增量11）：必须用「指定版本」的历史交易日历内容计算 T+N，禁止用全局当前日历冒充历史版本
        cal_id = str(calendar_version)
        from . import phase1_store as _ps
        _rec = _ps.get_calendar_version_by_id(cal_id)
        if _rec is None:
            raise ValueError("calendar_version_not_recoverable:%s" % cal_id)
        days = _ps.reconstruct_calendar_days(cal_id)
        if not days:
            raise ValueError("calendar_version_days_missing:%s" % cal_id)
        import hashlib as _hl, json as _js
        _rh = _hl.sha256(_js.dumps(sorted(days), separators=(",", ":")).encode("utf-8")).hexdigest()
        _composite = _hl.sha256((_js.dumps(sorted(days)) + "|" + str(_rec.get("version")) + "|" + str(_rec.get("source"))).encode("utf-8")).hexdigest()
        _stored = str(_rec.get("content_hash") or "")
        if _stored and _stored not in (_rh, _composite):
            raise ValueError("calendar_content_hash_mismatch:%s" % cal_id)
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
              vendor_evidence_id=vendor_evidence_id, local_capture_evidence_id=local_capture_evidence_id)

    def _mk(*a, **k):
        r = _mt_mk(*a, **k)
        r.update(ev)
        return r

    # P0-02（增量11）：指定了历史日历版本 days 时用该 days 计算；否则回退全局当前日历（向后兼容）
    def _is_td(x):
        return tcal.is_trading_day_in(days, x) if days is not None else tcal.is_trading_day(x)

    def _next_td(x, n):
        return tcal.next_trading_day_in(days, x, n) if days is not None else tcal.next_trading_day(x, n)

    out = []
    for anchor_raw in anchor_dates:
        anchor = _norm_date(anchor_raw)
        if not _is_td(anchor):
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
            target = _next_td(anchor, N)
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
            _next_open = o[nxt] if (nxt < len(d) and o[nxt] is not None and not pd.isna(o[nxt])) else None
            if _next_open is not None and _next_open > 0:
                exec_ret = round(float(tc) / float(_next_open) - 1.0, 6)
            _pmax_ret = round(float(maxh) / ap - 1.0, 6)
            _pmin_ret = round(float(minl) / ap - 1.0, 6)
            # P1-05（增量12）：路径极值/止盈止损基于**真实入场价(next_open)**重算；entry 缺失则相关字段 NULL。
            # 同时保留 anchor 收盘参考收益(path_max_return/path_min_return) 与 next_open 可执行收益两套语义，不混用。
            _strat = derive_strategy_fields(_next_open, tc, maxh, minl, ti - ai)
            rec.update(
                label_status=MATURE, label_reason="ok",
                target_open=round(float(o[ti]), 4), target_high=round(float(hi[ti]), 4),
                target_low=round(float(lo[ti]), 4), target_close=round(float(tc), 4),
                target_return=ref_ret,
                reference_return_from_anchor_close=ref_ret,
                executable_return_from_next_open=exec_ret,
                path_max_high=round(float(maxh), 4), path_min_low=round(float(minl), 4),
                path_max_date=d["date"].iloc[maxk], path_min_date=d["date"].iloc[mink],
                path_max_return=_pmax_ret,
                path_min_return=_pmin_ret,
                entry_price=_strat["entry_price"], exit_price=_strat["exit_price"],
                holding_days=_strat["holding_days"], transaction_cost=_strat["transaction_cost"],
                executable_return=_strat["executable_return"],
                path_max_return_from_entry=_strat["path_max_return_from_entry"],
                path_min_return_from_entry=_strat["path_min_return_from_entry"],
                stop_loss_triggered=_strat["stop_loss_triggered"],
                take_profit_triggered=_strat["take_profit_triggered"],
                calculation_rule_version=_strat["calculation_rule_version"],
                label_available_at=_close_ts(target),
            )
            out.append(rec)
    # P0-02：若调用方提供了真实证据时间（vendor 发布时间 / 本地采集观测时间），
    # 以真实可用时间替代固定 15:00（仅 mature/pending），并写入证据关联字段（绝不臆造）。
    for _r in out:
        if _r.get("label_status") in (MATURE, PENDING):
            if vendor_published_at is not None:
                _r["vendor_published_at"] = vendor_published_at
            if label_observed_at is not None:
                _r["label_observed_at"] = label_observed_at
            if content_hash is not None:
                _r["content_hash"] = content_hash
            if evidence_verification_status is not None:
                _r["evidence_verification_status"] = evidence_verification_status
            if label_availability_source is not None:
                _r["label_availability_source"] = label_availability_source
                if label_availability_source == "vendor_published_at" and vendor_published_at is not None:
                    _r["label_available_at"] = vendor_published_at
                elif label_availability_source == "local_capture_observed" and label_observed_at is not None:
                    _r["label_available_at"] = label_observed_at
    return out


# ================= 增量11 Task D：持有期路径/交易策略字段（定义 + 派生 + 验证接口） =================
STRATEGY_COST_BPS = 15
STRATEGY_STOP_LOSS = -0.05
STRATEGY_TAKE_PROFIT = 0.10


STRATEGY_RULE_VERSION = "exec_entry_v2"


def derive_strategy_fields(entry_price, target_close, path_max_high, path_min_low, holding_days,
                           cost_bps=STRATEGY_COST_BPS, stop_loss=STRATEGY_STOP_LOSS, take_profit=STRATEGY_TAKE_PROFIT):
    """P1-05：策略字段派生。**所有依赖真实入场价的字段以 next_open(entry) 为基准**：
    - 路径最高/最低相对 entry 重算 path_max_return_from_entry / path_min_return_from_entry；
    - 止盈/止损触发基于 entry 相对路径极值（不做先后顺序推断，仅极值是否触及）；
    - entry 缺失（无次日开盘）→ 上述依赖字段与止盈止损一律 None（不用 anchor 收盘冒充）；
    - exit_price 记目标日收盘（参考），**不**据此判为止盈/止损退出价。
    """
    out = {"entry_price": None, "exit_price": None, "holding_days": None, "transaction_cost": None,
           "executable_return": None, "path_max_return_from_entry": None, "path_min_return_from_entry": None,
           "stop_loss_triggered": None, "take_profit_triggered": None,
           "calculation_rule_version": STRATEGY_RULE_VERSION}
    try:
        ep = float(entry_price) if entry_price is not None else None
        if ep is not None and ep <= 0:
            ep = None
        if ep is not None:
            out["entry_price"] = round(ep, 4)
        if target_close is not None and float(target_close) > 0:
            out["exit_price"] = round(float(target_close), 4)
        if holding_days is not None:
            out["holding_days"] = int(holding_days)
        if ep is not None:
            if out["exit_price"] is not None:
                gross = out["exit_price"] / ep - 1.0
                cost = 2.0 * (float(cost_bps) / 10000.0)
                out["transaction_cost"] = round(ep * cost, 6)
                out["executable_return"] = round(gross - cost, 6)
            if path_max_high is not None:
                out["path_max_return_from_entry"] = round(float(path_max_high) / ep - 1.0, 6)
            if path_min_low is not None:
                out["path_min_return_from_entry"] = round(float(path_min_low) / ep - 1.0, 6)
            if out["path_min_return_from_entry"] is not None:
                out["stop_loss_triggered"] = bool(out["path_min_return_from_entry"] <= float(stop_loss))
            if out["path_max_return_from_entry"] is not None:
                out["take_profit_triggered"] = bool(out["path_max_return_from_entry"] >= float(take_profit))
    except Exception:
        pass
    return out


def validate_strategy_fields(fields) -> dict:
    """Task D 数据验证接口：策略字段合法性（entry/exit>0、holding>=0、收益有限、布尔存在性）。"""
    reasons = []
    if not isinstance(fields, dict):
        return {"ok": False, "reasons": ["not_dict"]}
    ep = fields.get("entry_price"); xp = fields.get("exit_price")
    if ep is not None and (not isinstance(ep, (int, float)) or ep <= 0):
        reasons.append("entry_price_invalid")
    if xp is not None and (not isinstance(xp, (int, float)) or xp <= 0):
        reasons.append("exit_price_invalid")
    hd = fields.get("holding_days")
    if hd is not None and (not isinstance(hd, int) or hd < 0):
        reasons.append("holding_days_invalid")
    er = fields.get("executable_return")
    if er is not None and not isinstance(er, (int, float)):
        reasons.append("executable_return_invalid")
    # entry 缺失时，依赖 entry 的字段必须为 None（不得用 anchor close 冒充）
    if fields.get("entry_price") is None:
        for k in ("executable_return", "transaction_cost", "path_max_return_from_entry",
                  "path_min_return_from_entry", "stop_loss_triggered", "take_profit_triggered"):
            if fields.get(k) is not None:
                reasons.append("%s_should_be_null_without_entry" % k)
    return {"ok": len(reasons) == 0, "reasons": reasons}
