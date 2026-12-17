"""增量13.9 · Prediction Event 状态协议（统一枚举）。

目的：统一 runner 生成事件与 OOS validator 校验所用的 status 词汇，避免"produced vs ok/done"
不一致导致真实产出的预测事件被 OOS 误拒。

设计：
- 明确 created / produced / completed / failed 等状态语义；
- PRODUCIBLE_STATUSES 为"成功产出、其预测分布可评估"的集合（兼容历史 ok/done/valid/success/ready）；
- FAILED_STATUSES 为失败状态集合；
- 保留向后兼容：历史有效状态仍在 PRODUCIBLE 集合内。

注意：本模块只统一"状态字符串"协议；事件是否真正可评估，仍由 validator 另外检查预测分布、
快照、PIT 证据等，绝不因状态合法就放行。
"""
from __future__ import annotations

# 规范状态
CREATED = "created"
PRODUCED = "produced"
COMPLETED = "completed"
FAILED = "failed"

# 可评估的成功产出状态（含历史兼容值）
PRODUCIBLE_STATUSES = frozenset({
    "produced", "completed", "ok", "done", "valid", "success", "ready",
})
# 失败/无效状态
FAILED_STATUSES = frozenset({
    "failed", "error", "rejected", "aborted", "invalid", "cancelled", "canceled",
})

# runner 默认写库状态（唯一来源，避免各处硬编码）
DEFAULT_PRODUCED_STATUS = PRODUCED


def _norm(s):
    return str(s or "").strip().lower()


def is_producible_status(s) -> bool:
    """是否为"成功产出、预测分布可评估"的状态。"""
    return _norm(s) in PRODUCIBLE_STATUSES


def is_failed_status(s) -> bool:
    """是否为明确的失败状态。"""
    return _norm(s) in FAILED_STATUSES


def is_known_status(s) -> bool:
    return _norm(s) in PRODUCIBLE_STATUSES or _norm(s) in FAILED_STATUSES
