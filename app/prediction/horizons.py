"""六周期预测配置（集中管理，禁止业务模块各自硬编码 trading_days）。

新增周期（如 T+60 / T+120）只需在 DEFAULT_HORIZONS 追加一项，无需改动预测引擎 / API / 前端。
每个周期独立：标签、样本下限、横盘阈值、评估与校准配置。
"""
from __future__ import annotations

# 说明：
# - trading_days：target_date = base_date 之后第 trading_days 个交易日（由 trading_calendar 计）。
# - flat_threshold：|N 日收益| <= 该值计为「横盘」；随周期放大（约 0.5% * sqrt(N)），并考虑交易成本。
# - minimum_training_samples：该周期可参与训练/统计的「已成熟」样本下限，不足则 insufficient_training_data。
DEFAULT_HORIZONS = [
    {"horizon_id": "T+1", "trading_days": 1, "display_name": "T+1", "enabled": True,
     "default_visible": True, "flat_threshold": 0.005, "minimum_training_samples": 120,
     "label_definition": "close_to_close_return", "evaluation_config": {"primary_metric": "mae"},
     "calibration_config": {"alpha": 0.20}},
    {"horizon_id": "T+2", "trading_days": 2, "display_name": "T+2", "enabled": True,
     "default_visible": False, "flat_threshold": 0.007, "minimum_training_samples": 120,
     "label_definition": "close_to_close_return", "evaluation_config": {"primary_metric": "mae"},
     "calibration_config": {"alpha": 0.20}},
    {"horizon_id": "T+3", "trading_days": 3, "display_name": "T+3", "enabled": True,
     "default_visible": True, "flat_threshold": 0.009, "minimum_training_samples": 110,
     "label_definition": "close_to_close_return", "evaluation_config": {"primary_metric": "mae"},
     "calibration_config": {"alpha": 0.20}},
    {"horizon_id": "T+5", "trading_days": 5, "display_name": "T+5", "enabled": True,
     "default_visible": True, "flat_threshold": 0.011, "minimum_training_samples": 100,
     "label_definition": "close_to_close_return", "evaluation_config": {"primary_metric": "mae"},
     "calibration_config": {"alpha": 0.20}},
    {"horizon_id": "T+10", "trading_days": 10, "display_name": "T+10", "enabled": True,
     "default_visible": False, "flat_threshold": 0.016, "minimum_training_samples": 80,
     "label_definition": "close_to_close_return", "evaluation_config": {"primary_metric": "mae"},
     "calibration_config": {"alpha": 0.20}},
    {"horizon_id": "T+20", "trading_days": 20, "display_name": "T+20", "enabled": True,
     "default_visible": False, "flat_threshold": 0.022, "minimum_training_samples": 60,
     "label_definition": "close_to_close_return", "evaluation_config": {"primary_metric": "mae"},
     "calibration_config": {"alpha": 0.20}},
]


def horizon_registry() -> dict:
    return {h["horizon_id"]: dict(h) for h in DEFAULT_HORIZONS}


def list_horizons(enabled_only: bool = True) -> list:
    out = [dict(h) for h in DEFAULT_HORIZONS if (h["enabled"] or not enabled_only)]
    return out


def get_horizon(horizon_id: str):
    reg = horizon_registry()
    return reg.get(str(horizon_id).strip().upper())


def resolve_horizons(horizon_ids) -> list:
    """按请求的周期 id 列表解析为配置列表；非法 id 抛 ValueError。"""
    if not horizon_ids:
        # 默认返回 default_visible 的周期
        return [h for h in list_horizons() if h.get("default_visible")]
    reg = horizon_registry()
    out = []
    for hid in horizon_ids:
        key = str(hid).strip().upper()
        if key not in reg:
            raise ValueError("未知预测周期: %s（可选 %s）" % (hid, ",".join(reg.keys())))
        if not reg[key]["enabled"]:
            raise ValueError("预测周期 %s 未启用" % key)
        out.append(reg[key])
    # 去重保序
    seen, dedup = set(), []
    for h in out:
        if h["horizon_id"] not in seen:
            seen.add(h["horizon_id"]); dedup.append(h)
    return dedup


def all_horizon_ids() -> list:
    return [h["horizon_id"] for h in DEFAULT_HORIZONS]
