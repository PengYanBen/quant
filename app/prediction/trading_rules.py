"""交易规则服务（P1-03）：按证券代码 + 交易日 + 证券状态返回当日有效涨跌幅规则。

v1 为「代码板块 + 可选状态标志」实现：
  - 生产环境应由独立的 security_status 服务提供当日真实的 ST / 上市初期 / 退市整理 / 除权
    等状态，通过关键字参数（is_st / is_ipo / is_delisting / reference_price）传入；
  - 规则按 rule_id 版本化，所有模型统一经 models/_common.finalize_targets 施加同一约束，
    避免「统计模型截断、ML/融合不截断」的不一致；
  - 无法确认状态时按板块基准规则处理并在 note 中标注（不臆造特殊状态）。

已知限制（诚实）：静态前缀 + 状态标志不是权威的交易所逐日规则；真实 ST 判定需外部状态源。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class TradeRule:
    code: str
    trade_date: Optional[str]
    applies_limit: bool
    limit_up_pct: float
    limit_down_pct: float
    rule_id: str
    reference_price: Optional[float] = None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def board_limit(code: str):
    """返回 (涨跌幅上限, rule_id)。仅按板块，不含 ST/IPO 等状态。"""
    c = str(code).strip()
    if c.startswith(("300", "301")):
        return 0.20, "board_chinext_20"      # 创业板
    if c.startswith(("688", "689")):
        return 0.20, "board_star_20"         # 科创板
    if c.startswith(("8", "4", "920")):
        return 0.30, "board_bse_30"          # 北交所
    return 0.10, "board_main_10"             # 主板


def get_rule(code, trade_date=None, *, is_st: bool = False, is_ipo: bool = False,
             is_delisting: bool = False, reference_price=None) -> TradeRule:
    """返回该证券在该交易日的涨跌幅规则（v1：板块 + 状态标志）。"""
    code = str(code).strip()
    limit, rule_id = board_limit(code)
    applies = True
    note = ""

    if is_st:
        if rule_id in ("board_chinext_20", "board_star_20"):
            note = "风险警示 ST（创业板/科创板 20%）"
            rule_id = "status_st_growth_20"
        else:
            limit = 0.05
            rule_id = "status_st_main_05"
            note = "风险警示 ST（主板 5%）"
    if is_ipo:
        applies = False
        rule_id = "status_ipo_no_limit"
        note = "上市初期无涨跌幅限制"
    if is_delisting:
        limit = 0.10
        rule_id = "status_delisting_10"
        note = "退市整理期 10%"

    return TradeRule(code=code, trade_date=str(trade_date) if trade_date else None,
                     applies_limit=applies, limit_up_pct=limit, limit_down_pct=limit,
                     rule_id=rule_id, reference_price=reference_price, note=note)


def price_band(cur_close, rule: Optional[TradeRule]):
    """返回 (下轨, 上轨)；无涨跌幅限制或无法确定时返回 (None, None)。"""
    if cur_close is None or rule is None or not rule.applies_limit:
        return None, None
    return (cur_close * (1.0 - rule.limit_down_pct),
            cur_close * (1.0 + rule.limit_up_pct))
