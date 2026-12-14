"""Stage2 · T+1 次日价格概率预测模块（独立、可选、默认关闭）。

设计原则（对齐 docs/stage2/stage2.md）：
- 自包含于 app/prediction/；默认 PREDICTION_ENABLED=0，不挂载路由/不加载重依赖/不影响主系统。
- 复用现有 services.get_kline / indicators，不重写行情与技术指标。
- 只读分析；训练/回测/批量预测走后台任务，不阻塞 FastAPI 主线程。
- 数值全部来自真实数据/模型计算，禁止编造；数据不足时优雅降级并给出原因。

导入本包不应触发任何重依赖或副作用。子模块按需显式导入。
"""

__all__ = ["config"]
