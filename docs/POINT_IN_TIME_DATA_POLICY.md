# POINT_IN_TIME_DATA_POLICY · 历史时点数据政策

本文件说明系统在「严格历史模拟（模式 B）」下对各类数据的历史可用性判断，以及数据源不具备 PIT 能力时的降级与标记策略。

## 1. 数据分级

| 数据 | PIT 可用性 | 严格模式处理 |
|---|---|---|
| 前复权日线 OHLCV | ✅ 可用（历史收盘不变；前复权口径随除权轻微修订，属已知局限） | 允许，`data_vintage_status=price_only_qfq` |
| 涨跌停/交易规则 | 部分（按板块 + 历史制度版本；ST/IPO/退市逐日状态无权威源） | 近似，标注 `status_uncertain` |
| 基本面财务 | ❌ 无历史版本（akshare 仅当前快照；无公告日） | **严格模式禁用** |
| 新闻/公告 | ❌ 无历史版本 | **禁用** |
| 行业/概念分类 | ❌ 无历史变更 | **禁用** |
| 指数成分 | ❌ 无历史成分 | **禁用** |
| ST 历史 / 停牌 / 退市整理 | ❌ 无逐日快照 | 近似，标注 |
| 新股/退市（幸存者偏差） | ❌ 现存股票池 | 已知局限，文档标注 |

## 2. 降级与标记（fail-honest）

- 严格模拟只用价格类特征 → `data_vintage_status = "price_only_qfq"`。
- 输入中若混入无 PIT 能力的数据，必须降级为**受限模式**并标注，不得宣称已通过严格历史回测。
- 训练样本未成熟（`target_date > base_date`）→ 不进入训练集；样本不足 → `insufficient_training_data`。
- 复用 `data_adapter.load_history` 的硬门禁：非 qfq / 未知来源 / 坏 OHLC / 陈旧 → 直接拒绝（fail-closed）。

## 3. 能力边界（诚实）

- 本系统的「严格历史模拟」**仅对价格类模型成立**。含基本面/新闻的严格回测需要外部 PIT 数据源（本仓库未接入）。
- 长期回测存在**幸存者偏差**（股票池为现存标的），未在数据层解决，仅在文档标注。
- 前复权数据随分红送转调整，极端历史跳变可能导致轻微口径漂移（`data_adapter` 会告警 |日收益|>25%）。

## 4. 如何判定「本次模拟是否严格」

后端返回：`prediction_mode / is_strict_backtest / future_leakage_guard / data_vintage_status / training_cutoff_date / feature_cutoff_date / calibration_cutoff_date`。仅当：模式 B + 样本成熟度满足 + 价格类 qfq + 无未来特征 → `is_strict_backtest=True`。任一不满足 → `False` 且给出原因，**不得伪造**。
