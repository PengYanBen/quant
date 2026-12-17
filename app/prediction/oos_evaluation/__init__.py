"""增量13.8 · 独立 OOS Evaluation 证据体系。

目的：基于**真实历史样本外预测结果**（prediction_events）与**成熟且证据完整的标签**，
建立不可变、可追溯的 OOS 评估记录，并按模型/周期/版本严格聚合，供正式决策引用真实
MAE/MFE 证据。无真实数据时一律 BLOCKED / sample_count=0，绝不伪造。

模块：
- schemas           字段定义 / 状态枚举 / 记录构造
- repository        不可变持久化（oos_evaluations 表，幂等）
- validator         服务器端重读核验的准入验证器（不信任调用方状态）
- evaluation_service 评估计算（MAE / Pinball / 覆盖率 / 路径 MAE-MFE / 收益语义分离）
- aggregation_service 只聚合 ELIGIBLE 真实样本，按维度严格分组
- api               只读查询路由
"""
from __future__ import annotations

from . import schemas, repository, validator, evaluation_service, aggregation_service


def init_oos_evaluation():
    """幂等建表（在 PREDICTION_DB_PATH 指向的库中创建 oos_evaluations）。"""
    repository.init_oos_tables()


__all__ = [
    "schemas", "repository", "validator", "evaluation_service",
    "aggregation_service", "init_oos_evaluation",
]
