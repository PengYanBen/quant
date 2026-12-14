"""交易规则服务（P1-02 / P1-03）：按证券代码 + 交易日 + 证券状态返回当日有效涨跌幅规则。

v2 变化（P1-02）：
  - get_rule() 现在真正使用 trade_date 选择「历史制度版本」的涨跌幅上限
    （例如创业板 2020-08-24 前 10% / 之后 20%；北交所 2021-11-15 开市 30%），
    回测每个预测日会得到当时适用的规则，而不是当前静态板块规则。
  - 接受 security_status 快照（board / is_st / is_ipo / is_delisting / reference_price），
    状态未知时在 note 中明确标注，避免静默按普通主板套用。
  - 所有模型统一经 models/_common.finalize_targets 施加同一约束（见 runner.predict_equity_bundle）。

已知限制（诚实）：ST/IPO/退市整理/除权参考价无权威逐日数据源，历史交易日状态多为未知，
按板块 + 历史制度版本给出，并在 note 标注；真实逐日状态需外部 security_status 数据源接入。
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
    board: str = ""
    status_uncertain: bool = False
    status_unknown_fields: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# 历史制度版本切换点（YYYY-MM-DD）
_CHINEXT_20PCT_SINCE = "2020-08-24"   # 创业板注册制：20% 涨跌幅
_BSE_SINCE = "2021-11-15"            # 北交所开市：30% 涨跌幅


def board_limit(code: str):
    """返回 (涨跌幅上限, rule_id)。仅按板块（当前制度版本），不含 ST/IPO 等状态。

    保留给旧调用方；get_rule 会按 trade_date 选择历史版本。
    """
    c = str(code).strip()
    if c.startswith(("300", "301")):
        return 0.20, "board_chinext_20"      # 创业板
    if c.startswith(("688", "689")):
        return 0.20, "board_star_20"         # 科创板
    if c.startswith(("8", "4", "920")):
        return 0.30, "board_bse_30"          # 北交所
    return 0.10, "board_main_10"             # 主板


def _board_of(code: str) -> str:
    c = str(code).strip()
    if c.startswith(("300", "301")):
        return "chinext"
    if c.startswith(("688", "689")):
        return "star"
    if c.startswith(("8", "4", "920")):
        return "bse"
    return "main"


def _era_limit(board: str, trade_date):
    """按交易日选择历史制度版本的涨跌幅上限，返回 (limit, rule_id)。"""
    ds = str(trade_date)[:10] if trade_date else None
    if board == "chinext":
        if ds and ds < _CHINEXT_20PCT_SINCE:
            return 0.10, "board_chinext_10_pre_20200824"
        return 0.20, "board_chinext_20"
    if board == "star":
        return 0.20, "board_star_20"
    if board == "bse":
        if ds and ds < _BSE_SINCE:
            return 0.10, "board_bse_10_pre_20211115"
        return 0.30, "board_bse_30"
    return 0.10, "board_main_10"


def get_rule(code, trade_date=None, *, is_st: bool = False, is_ipo: bool = False,
             is_delisting: bool = False, reference_price=None, status: dict | None = None) -> TradeRule:
    """返回该证券在该交易日的涨跌幅规则（板块 + 历史制度版本 + 状态标志）。"""
    code = str(code).strip()
    board = _board_of(code)
    if status:
        board = status.get("board") or board
        is_st = bool(status.get("is_st", is_st))
        is_ipo = bool(status.get("is_ipo", is_ipo))
        is_delisting = bool(status.get("is_delisting", is_delisting))
        if reference_price is None:
            reference_price = status.get("reference_price")

    limit, rule_id = _era_limit(board, trade_date)
    applies = True
    note = ""

    if is_st:
        if board in ("chinext", "star"):
            note = "风险警示 ST（创业板/科创板 20%）"
            rule_id = rule_id + "_st20"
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

    # P1-02：状态未知显式标注（不静默套用普通规则）；检查 ST / IPO / 退市 三类 known 标志
    status_uncertain = False
    unknown_fields = []
    if status:
        for fld, known_key in (("is_st", "is_st_known"),
                               ("is_ipo", "is_ipo_known"),
                               ("is_delisting", "is_delisting_known")):
            if not status.get(known_key, True):
                unknown_fields.append(fld)
        status_uncertain = bool(unknown_fields)
    if unknown_fields:
        note = (note + "；" if note else "") + "状态未知: " + ",".join(unknown_fields)

    return TradeRule(code=code, trade_date=str(trade_date)[:10] if trade_date else None,
                     applies_limit=applies, limit_up_pct=limit, limit_down_pct=limit,
                     rule_id=rule_id, reference_price=reference_price, note=note, board=board,
                     status_uncertain=status_uncertain,
                     status_unknown_fields=",".join(unknown_fields))


def price_band(cur_close, rule: Optional[TradeRule]):
    """返回 (下轨, 上轨)；无涨跌幅限制或无法确定时返回 (None, None)。"""
    ref = cur_close
    if rule is not None and getattr(rule, "reference_price", None):
        ref = rule.reference_price
    if ref is None or rule is None or not rule.applies_limit:
        return None, None
    return (ref * (1.0 - rule.limit_down_pct),
            ref * (1.0 + rule.limit_up_pct))
