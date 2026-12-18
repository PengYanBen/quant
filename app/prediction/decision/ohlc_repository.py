"""增量15.4 · P0-02：正式回测专用历史 OHLC 证据仓库（fail-closed）。

只从「标签绑定并经内容哈希校验的不可变行情快照」(label.snapshot_id -> data_snapshot_metadata) 读取行情：
- 强制 label.snapshot_id 非空、快照记录存在；
- 由 content_json 重建 DataFrame 后**重算 content_hash** 与快照存储值比对（内容被篡改即 BLOCKED）；
- 校验 symbol 与 Label/Event 一致；provider/dataset/data_vintage/adjustment 与 Vendor Evidence 一致；
- 时间边界：不得包含晚于快照 data_asof / 今日的未来数据；
- 输出每条 bar 的 snapshot_id/content_hash/provider/dataset/data_vintage_id/adjustment_version/
  price_data_version/evidence_id，供逐笔交易追溯。

禁止把任意 Python 字典/测试数组当作正式行情；fixture 必须走隔离入口（本仓库仅供正式路径）。
"""
from __future__ import annotations

import datetime as _dt
import math

from .. import phase1_store as ps
from .. import data_versioning as dv


def _norm_date(x):
    s = str(x or "").strip()
    return s[:10] if len(s) >= 10 else s


def _fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _is_iso_date(s):
    try:
        _dt.datetime.strptime(str(s)[:10], "%Y-%m-%d")
        return True
    except Exception:
        return False


def load_verified_ohlc_for_label(label, event=None, date_from=None, date_to=None):
    """读取并校验标签绑定的不可变 OHLC 快照。返回 {ok, bars, evidence, block_reasons}。"""
    label = label or {}
    event = event or {}
    block, evidence = [], {}
    sym_label = str(label.get("symbol") or "")
    sym_event = str(event.get("symbol") or "") if event else sym_label

    snap_id = str(label.get("snapshot_id") or "").strip()
    if not snap_id:
        return {"ok": False, "bars": [], "evidence": {}, "block_reasons": ["label_snapshot_id_missing"]}
    try:
        meta = ps.get_data_snapshot(snap_id)
    except Exception:
        meta = None
    if meta is None:
        return {"ok": False, "bars": [], "evidence": {},
                "block_reasons": ["ohlc_snapshot_missing(%s)" % snap_id]}

    meta_sym = str(meta.get("symbol") or "")
    if meta_sym != sym_label:
        block.append("ohlc_snapshot_symbol_mismatch(meta=%s,label=%s)" % (meta_sym, sym_label))
    if event and sym_event and meta_sym != sym_event:
        block.append("ohlc_snapshot_symbol_vs_event_mismatch(meta=%s,event=%s)" % (meta_sym, sym_event))

    # 内容 + 哈希重算
    df = None
    stored_hash = str(meta.get("content_hash") or "").strip()
    try:
        content = ps.get_data_snapshot_content(snap_id)
    except Exception:
        content = None
    if not content or not content.get("content_json"):
        block.append("ohlc_snapshot_content_missing")
    else:
        try:
            df = dv.df_from_content_json(content["content_json"])
        except Exception as e:  # noqa
            block.append("ohlc_content_unparseable(%s)" % type(e).__name__)
        if not stored_hash:
            block.append("ohlc_snapshot_content_hash_missing")
        elif df is not None:
            recomputed = dv.content_hash(df)
            evidence["recomputed_content_hash"] = recomputed
            if recomputed != stored_hash:
                block.append("ohlc_content_hash_mismatch(recomputed=%s..,stored=%s..)"
                             % (recomputed[:8], stored_hash[:8]))

    # provider / dataset / vintage / adjustment 一致性（对照 Vendor Evidence）
    label_provider = str(label.get("provider") or "")
    label_dataset = str(label.get("dataset") or "")
    label_vintage = str(label.get("data_vintage_id") or "").strip()
    label_adjust = str(label.get("adjustment_version") or "")
    snap_provider = str(meta.get("source") or "")
    snap_adjust_ver = str(meta.get("adjust_factor_version") or "")
    # P0-02(15.6)：来源字段完整性 —— Snapshot source / Label provider / Label dataset / Data Vintage 缺失即 BLOCKED
    if not snap_provider:
        block.append("ohlc_snapshot_source_missing")
    if not label_provider:
        block.append("label_provider_missing")
    if not label_dataset:
        block.append("label_dataset_missing")
    if not label_vintage:
        block.append("label_data_vintage_missing")

    v_evid = str(label.get("vendor_evidence_id") or "").strip()
    vv = None
    if not v_evid:
        block.append("ohlc_vendor_evidence_missing")
    else:
        try:
            if label_provider and label_dataset and sym_label and label_vintage:
                vv = ps.get_vendor_vintage_evidence(label_provider, label_dataset, sym_label, label_vintage)
        except Exception:
            vv = None
        if not vv:
            block.append("ohlc_vendor_evidence_db_missing")
        else:
            if str(vv.get("evidence_id") or "") != v_evid:
                block.append("ohlc_vendor_evidence_id_mismatch")
            if str(vv.get("verification_status") or "").lower() != "verified":
                block.append("ohlc_vendor_evidence_not_verified")
            vhash = str(vv.get("content_hash") or "").strip()
            if not vhash:
                block.append("ohlc_vendor_content_hash_missing")
            elif stored_hash and vhash != stored_hash:
                block.append("ohlc_vendor_content_hash_vs_snapshot_mismatch")
            if label_provider and str(vv.get("provider") or "") != label_provider:
                block.append("ohlc_vendor_provider_mismatch")
            if label_dataset and str(vv.get("dataset") or "") != label_dataset:
                block.append("ohlc_vendor_dataset_mismatch")
            if label_vintage and str(vv.get("data_vintage_id") or "") != label_vintage:
                block.append("ohlc_vendor_data_vintage_mismatch")
            # P0-02(15.6)：Vendor Provider/Dataset 必存在；Snapshot Provider 与 Vendor Provider 必须完全一致；
            #   Label Provider 与 Vendor Provider 必须完全一致（绝不因一侧为空而跳过）。
            vv_provider = str(vv.get("provider") or "")
            if not vv_provider:
                block.append("ohlc_vendor_provider_missing")
            if not str(vv.get("dataset") or "").strip():
                block.append("ohlc_vendor_dataset_missing")
            if snap_provider and vv_provider and snap_provider != vv_provider:
                block.append("ohlc_snapshot_vs_vendor_provider_mismatch")
            if label_provider and vv_provider and label_provider != vv_provider:
                block.append("ohlc_label_vs_vendor_provider_mismatch")
            vadjust = str(vv.get("adjust_factor_version") or "")
            if label_adjust and vadjust and label_adjust != vadjust:
                block.append("ohlc_vendor_adjustment_mismatch")
            # P0-02：无论 label adjustment 是否存在，都必须直接比较 Vendor 与 Snapshot 的 adjustment_factor_version；
            #   任一方缺失即 BLOCKED，绝不因一侧为空而跳过验证。
            if not snap_adjust_ver:
                block.append("ohlc_snapshot_adjustment_version_missing")
            if not vadjust:
                block.append("ohlc_vendor_adjustment_version_missing")
            if snap_adjust_ver and vadjust and snap_adjust_ver != vadjust:
                block.append("ohlc_snapshot_vs_vendor_adjustment_mismatch")
    if label_provider and snap_provider and label_provider != snap_provider:
        block.append("ohlc_snapshot_provider_mismatch")
    if label_adjust and snap_adjust_ver and label_adjust != snap_adjust_ver:
        block.append("ohlc_snapshot_adjustment_mismatch")

    if block or df is None:
        return {"ok": False, "bars": [], "evidence": evidence, "block_reasons": block}

    # 时间边界：不得晚于快照 data_asof / 今日（未来数据泄漏）
    # P0-02：data_asof 必须存在且格式有效；缺失/非法 → BLOCKED（不得仅凭系统当前日期判断未来数据）
    data_asof = _norm_date(meta.get("data_asof"))
    if not data_asof:
        block.append("ohlc_data_asof_missing")
    elif not _is_iso_date(data_asof):
        block.append("ohlc_data_asof_invalid(%s)" % data_asof)
    today = _dt.date.today().isoformat()
    dfd = df.copy()
    dfd["date"] = dfd["date"].astype(str).str.slice(0, 10)
    bars = []
    for _, r in dfd.iterrows():
        d = str(r.get("date"))[:10]
        bars.append({"date": d, "open": _fnum(r.get("open")), "high": _fnum(r.get("high")),
                     "low": _fnum(r.get("low")), "close": _fnum(r.get("close")),
                     "volume": _fnum(r.get("volume")),
                     "snapshot_id": snap_id, "content_hash": stored_hash,
                     "provider": snap_provider, "dataset": label_dataset,
                     "data_vintage_id": label_vintage,
                     "adjustment_version": label_adjust or snap_adjust_ver,
                     "price_data_version": label.get("price_data_version"),
                     "evidence_id": v_evid})
    # P0-02：日期序列无重复、无非法日期；价格合理性（有限正数 / high>=low / open·close 落在 high-low 区间）
    _dates = [b["date"] for b in bars]
    if len(_dates) != len(set(_dates)):
        block.append("ohlc_duplicate_dates")
    _bad_dates = [d for d in _dates if not _is_iso_date(d)]
    if _bad_dates:
        block.append("ohlc_illegal_dates(%s)" % _bad_dates[:3])
    _bad_px = []
    for _b in bars:
        _o, _h, _l, _c = _b.get("open"), _b.get("high"), _b.get("low"), _b.get("close")
        if (_o is None or _h is None or _l is None or _c is None
                or _o <= 0 or _h <= 0 or _l <= 0 or _c <= 0
                or _h < _l or not (_l <= _o <= _h) or not (_l <= _c <= _h)):
            _bad_px.append(_b["date"])
    if _bad_px:
        block.append("ohlc_price_invalid(%s)" % _bad_px[:3])
    if block:
        return {"ok": False, "bars": [], "evidence": evidence, "block_reasons": block}

    fut = [b["date"] for b in bars if data_asof and b["date"] > data_asof]
    if fut:
        return {"ok": False, "bars": [], "evidence": evidence,
                "block_reasons": ["ohlc_future_data_leak(after %s: %s)" % (data_asof, fut[:3])]}
    fut2 = [b["date"] for b in bars if b["date"] > today]
    if fut2:
        return {"ok": False, "bars": [], "evidence": evidence,
                "block_reasons": ["ohlc_data_after_today(%s)" % fut2[:3]]}

    if date_from:
        bars = [b for b in bars if b["date"] >= _norm_date(date_from)]
    if date_to:
        bars = [b for b in bars if b["date"] <= _norm_date(date_to)]

    evidence.update({"snapshot_id": snap_id, "content_hash": stored_hash, "provider": snap_provider,
                     "dataset": label_dataset, "data_vintage_id": label_vintage,
                     "adjustment_version": label_adjust or snap_adjust_ver,
                     "price_data_version": label.get("price_data_version"),
                     "evidence_id": v_evid, "symbol": meta_sym})
    return {"ok": True, "bars": bars, "evidence": evidence, "block_reasons": []}


def build_formal_bars_provider(labels_by_event_id, events_by_id=None):
    """构造【正式】bars_provider：按 prediction_event_id 从已验证 OHLC 快照取行情，绝不使用调用方行情。

    返回 (provider_fn, evidence_by_event, block_reasons_by_event)。provider_fn(ev)->bars（未通过验证则返回 []）。
    """
    events_by_id = events_by_id or {}
    evidence_by_event, blocks = {}, {}
    cache = {}

    def _load(eid):
        if eid in cache:
            return cache[eid]
        label = labels_by_event_id.get(eid) or {}
        event = events_by_id.get(eid) or {}
        res = load_verified_ohlc_for_label(label, event,
                                           date_from=_norm_date(label.get("anchor_date")) or None)
        # 只取买入日之后（T+1 起）：bar_date > anchor_date
        anchor = _norm_date(label.get("anchor_date"))
        bars = [b for b in (res.get("bars") or []) if (not anchor or b["date"] > anchor)]
        evidence_by_event[eid] = res.get("evidence") or {}
        if not res.get("ok"):
            blocks[eid] = res.get("block_reasons") or []
        cache[eid] = bars
        return bars

    def provider(ev):
        eid = ev.get("prediction_event_id") if isinstance(ev, dict) else str(ev)
        return _load(eid)

    return provider, evidence_by_event, blocks
