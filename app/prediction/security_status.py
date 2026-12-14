"""证券状态适配层（P1-02）。

目标：为交易规则提供「指定证券、指定交易日」的状态快照（板块 / ST / 上市初期 / 退市整理 /
除权参考价），并明确标注哪些状态是「已知」还是「未知」，避免静默套用普通主板规则。

数据现状（诚实）：
  - 板块：由证券代码前缀可靠判定（main/chinext/star/bse）。
  - ST：可由「当前名称」近似识别（名称含 ST/*ST）；但**历史交易日的 ST 状态需权威逐日快照**，
    本适配层无该数据源，历史调用一律标记 is_st_known=False（近似/未知）。
  - 上市初期(IPO)/退市整理/除权除息参考价：无权威逐日数据源，is_*_known=False（不臆造）。

调用方约定：
  - 实时预测(path=runner)：可传入当前名称(name，来自已缓存的 spot)，得到 ST 近似识别；
  - 历史回测(compare/walk_forward)：用 get_status(code)（不查网络），状态未知如实标注，
    规则按「板块 + 历史制度版本」给出，并在 rule.note 标注 ST 未知，便于复核。
"""
from __future__ import annotations


def board_of(code: str) -> str:
    c = str(code).strip()
    if c.startswith("920"):       # 优先识别北交所 920，防止被主板 9 错误分类
        return "bse"
    if c.startswith(("300", "301")):
        return "chinext"          # 创业板
    if c.startswith(("688", "689")):
        return "star"             # 科创板
    if c.startswith(("8", "4")):
        return "bse"              # 北交所
    return "main"                 # 主板（沪深）


def get_status(code: str, trade_date=None, name: str | None = None) -> dict:
    """返回状态快照 dict。name 为当前证券名称（可选，用于 ST 近似识别）。"""
    code = str(code).strip()
    board = board_of(code)
    nm = name
    if nm is not None and str(nm).strip() == code:
        nm = None  # stock_name 未知时回退为代码，视为无名称
    is_st = ("ST" in str(nm).upper()) if nm else False
    return {
        "board": board,
        "is_st": bool(is_st),
        "is_st_known": bool(nm),
        "is_ipo": False,
        "is_ipo_known": False,
        "is_delisting": False,
        "is_delisting_known": False,
        "reference_price": None,
        "trade_date": str(trade_date)[:10] if trade_date else None,
        "status_source": ("spot_name" if nm else "unknown"),
        "note": "ST 由名称近似；IPO/退市整理/除权参考价暂无权威逐日源，标记为未知",
    }


def get_status_with_name(code: str, trade_date=None) -> dict:
    """便捷方法：查一次当前名称（services.stock_name，可能触达 spot 缓存/网络）再取状态。
    仅实时预测路径使用；历史回测请直接 get_status 以避免未来信息/网络耦合。"""
    nm = None
    try:
        from .. import services
        nm = services.stock_name(code)
    except Exception:
        nm = None
    return get_status(code, trade_date=trade_date, name=nm)


def status_is_uncertain(status: dict) -> bool:
    """P1-02：任一 (ST/IPO/退市) 状态未知即视为不确定。"""
    if not status:
        return True
    return not (status.get("is_st_known", False)
                and status.get("is_ipo_known", False)
                and status.get("is_delisting_known", False))
