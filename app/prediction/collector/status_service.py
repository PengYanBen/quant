"""增量11 Task C：数据质量与生产训练状态面板。

所有统计均来自真实 SQLite 查询；明确区分 真实数据 / 历史非 PIT / Fixture / 合成测试数据。
strict_pit_pass/blocked/eligible 由逐 symbol 试跑 Strict Builder 得到（真实计算，不硬编码）。
"""
from __future__ import annotations

from . import collection_repository as crepo
from .. import phase1_store


def _vendor_count(symbol=None):
    try:
        with phase1_store._lock, phase1_store._conn() as c:
            if symbol:
                return int(c.execute("SELECT COUNT(*) FROM vendor_vintage_evidence WHERE symbol=?", (str(symbol),)).fetchone()[0])
            return int(c.execute("SELECT COUNT(*) FROM vendor_vintage_evidence").fetchone()[0])
    except Exception:
        return 0


def _strict_summary(symbols):
    """逐 symbol 试跑 Strict Builder，真实统计 strict pass/blocked/eligible（不硬编码）。"""
    from ..models import multitarget as _mt
    passed = blocked = eligible = 0
    for sym in symbols:
        try:
            # 用该 symbol 快照的最新日期作为 training_cutoff（无则跳过）
            states = [s for s in crepo.list_states() if s["symbol"] == sym and s.get("data_as_of")]
            if not states:
                continue
            cutoff = max(s["data_as_of"] for s in states)
            res = _mt.build_multitarget_dataset_from_store(sym, horizon_id="T+1", training_cutoff=cutoff)
            if res.get("trainable"):
                passed += 1
                eligible += int((res.get("dataset") or {}).get("n_train") or 0)
            else:
                blocked += 1
        except Exception:
            blocked += 1
    return passed, blocked, eligible


def quality_status(symbol=None):
    states = crepo.list_states()
    if symbol:
        states = [s for s in states if s["symbol"] == str(symbol)]
    total = len(states)
    real_pit = sum(1 for s in states if s.get("pit_class") == "real_pit_forward")
    hist_non_pit = sum(1 for s in states if s.get("pit_class") == "historical_non_pit")

    try:
        fsnaps = phase1_store.list_all_feature_snapshots(symbol=symbol)
        feature_snapshot_count = len(fsnaps)
    except Exception:
        feature_snapshot_count = 0

    mlabels = phase1_store.list_multitarget_labels(symbol=symbol)
    mature_label_count = sum(1 for l in mlabels if l.get("label_status") == "mature")
    blocked_label_count = sum(1 for l in mlabels if l.get("label_status") in ("invalid", "unavailable"))

    by_horizon = {}
    for l in mlabels:
        h = l.get("horizon") or "?"
        d = by_horizon.setdefault(h, {"total": 0, "mature": 0, "blocked": 0})
        d["total"] += 1
        if l.get("label_status") == "mature":
            d["mature"] += 1
        elif l.get("label_status") in ("invalid", "unavailable"):
            d["blocked"] += 1

    by_symbol = {}
    for s in states:
        d = by_symbol.setdefault(s["symbol"], {"snapshots": 0, "mature": 0})
        d["snapshots"] += 1
        if s.get("maturity_status") == "mature":
            d["mature"] += 1

    syms = sorted({s["symbol"] for s in states})
    sp_pass, sp_block, eligible = _strict_summary(syms) if syms else (0, 0, 0)

    latest = crepo.latest_run()
    return {
        "total_snapshots": total,
        "real_pit_snapshots": real_pit,
        "historical_non_pit_snapshots": hist_non_pit,
        "vendor_vintage_count": _vendor_count(symbol),
        "feature_snapshot_count": feature_snapshot_count,
        "mature_label_count": mature_label_count,
        "blocked_label_count": blocked_label_count,
        "strict_pit_pass_count": sp_pass,
        "strict_pit_blocked_count": sp_block,
        "eligible_training_samples": eligible,
        "latest_collection_time": (latest or {}).get("started_at"),
        "latest_successful_collection": (latest or {}).get("finished_at")
        if (latest or {}).get("status") in ("complete", "partial") else None,
        "latest_collection_error": (latest or {}).get("error"),
        "by_horizon": by_horizon,
        "by_symbol": by_symbol,
        "note": "统计全部来自真实 SQLite 查询；fixture/合成测试数据不计入 total_snapshots。"
                "东财无历史 Vendor Vintage，故 deep strict PIT 生产样本通常为 0。",
    }
