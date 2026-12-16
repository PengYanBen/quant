"""增量11 · 前向数据采集子系统（Task A/B）。

独立于 API 层：每日采集 → 不可变 Data/Feature Snapshot → 标签成熟 → 训练候选。
硬约束（对齐审核报告 §8）：
- 绝不伪造 vendor_published_at；东财/akshare 无历史发布时刻 → 明确 first_observed_at 与 vendor_published_at 分离；
- 历史回填行情标记 historical_non_pit，不得进入 Strict PIT Production；
- 采集幂等：同 (symbol, trade_date) 内容变化抛冲突，不静默覆盖旧快照；进程重启从 DB 状态恢复。
"""
from . import collection_repository, provider_adapter, snapshot_service, collector_service, maturity_service, scheduler, status_service

__all__ = [
    "collection_repository", "provider_adapter", "snapshot_service",
    "collector_service", "maturity_service", "scheduler", "status_service",
]
