"""预测模块输入 / 输出结构（dataclass，轻量、不引入额外依赖）。

用于在 service/api/repository 之间传递，避免裸 dict 造成的字段漂移。
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any


@dataclass
class DataQuality:
    """数据质量与来源报告（训练/预测前必产出）。

    P1-02：补充来源/复权/新鲜度元数据（由 services.get_kline 的 attrs 传入）。
    issues   = 致命问题（任一存在即 ok=False，拒绝预测）
    warnings = 提示性问题（不阻断）
    """
    code: str
    ok: bool
    n_days: int = 0
    date_min: Optional[str] = None
    date_max: Optional[str] = None
    source: str = "unknown"
    adjust: str = "unknown"
    is_fallback: bool = False
    cache_age_seconds: Optional[float] = None
    data_asof: Optional[str] = None
    issues: List[str] = field(default_factory=list)      # 严重问题（可导致拒绝）
    warnings: List[str] = field(default_factory=list)    # 提示性问题
    reason: Optional[str] = None                          # 不可用时的原因

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PriceTarget:
    """单一价格目标（high/low/close）的分位数区间。"""
    target: str
    p10: Optional[float] = None
    p25: Optional[float] = None
    p50: Optional[float] = None
    p75: Optional[float] = None
    p90: Optional[float] = None
    interval_80: Optional[List[float]] = None   # [p10, p90] —— 名义 P10–P90（未经共形校准）
    interval_50: Optional[List[float]] = None   # [p25, p75]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PredictionResult:
    code: str
    name: str
    asof: str                         # 数据截止日（最新交易日）
    current_close: float
    model: str                        # 产出主结果的模型（statistical_mc / ensemble）
    targets: Dict[str, PriceTarget]   # high/low/close -> PriceTarget
    probabilities: Dict[str, float]   # up/down/flat
    baselines: Dict[str, Any]         # 其他基线（atr/naive）的点估计，用于对比
    data_quality: Dict[str, Any]
    consistency: Dict[str, Any]       # 价格一致性/涨跌停修正记录
    meta: Dict[str, Any]
    created: Optional[float] = None
    id: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class TaskInfo:
    id: str
    type: str
    status: str                       # pending / running / done / error / interrupted
    created: float
    updated: float
    error: Optional[str] = None
    result: Optional[Any] = None
