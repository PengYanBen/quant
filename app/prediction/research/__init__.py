"""Increment 16 — 历史 Walk-forward 预测验证与交易策略收益研究（RESEARCH / HISTORICAL_REPLAY）。

这是一个**与正式生产/OOS 完全隔离**的研究子系统：
  core      —— 严格 walk-forward 样本生成 + 预测准确性指标（复用生产 statistical_mc/naive）
  execution —— 真实成交模拟（T+1/涨跌停/停牌/整手/tick/滑点/双边成本）+ 策略 A/B/C/D + 基准
  store     —— 独立 research.db（run_id/sample_id/versions/快照隔离）
  runner    —— 编排 + 汇总报告

绝不写入 prediction.db 的 predictions/actuals/calibration/events，绝不升级为 STRICT_PRODUCTION/OOS/ELIGIBLE。
"""
from .core import (RESEARCH_TAG, HISTORICAL_REPLAY_TAG, RESEARCH_SCHEMA_VERSION, MODELS, HORIZONS)
from .execution import STRATEGY_VERSION

__all__ = ["RESEARCH_TAG", "HISTORICAL_REPLAY_TAG", "RESEARCH_SCHEMA_VERSION", "MODELS", "HORIZONS",
           "STRATEGY_VERSION", "core", "execution", "store", "runner"]
