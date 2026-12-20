"""Increment 14 · 真实预测事件生产 + OOS 数据积累闭环（production package）。

设计原则：
- 复用既有真实链路（collector.snapshot_service / collector_service / label_engine /
  maturity_service / oos_evaluation.pipeline / models.multitarget / prediction_events），
  不重造轮子、不绕过 Strict PIT、不伪造数据。
- 生产事件/标签/OOS 一律来自真实行情与真实 production 制品；缺失时如实 BLOCKED（不合成冒充）。
- 单元测试可注入 fixture provider，但 fixture 必须落在**隔离的临时库**并显式标记，绝不进入生产统计。
- 所有编排逻辑可注入依赖（data_provider / model_provider），便于确定性测试，同时默认走真实实现。

对外入口：
  producer.produce_events(...)      —— 生产真实 prediction_events
  pipeline.mature_labels(...)       —— 行情成熟后生成 OOS 标签
  pipeline.run_oos(...)             —— 自动 OOS 评价
  pipeline.build_calibration(...)   —— 时间隔离共形校准
  status.status_report(...)         —— 真实生产状态报告（全部来自 SQLite 查询）
  scheduler.run_daily(...)          —— 交易日调度入口（可手动/可 daemon）
"""

__all__ = ["store", "producer", "pipeline", "status", "scheduler"]
