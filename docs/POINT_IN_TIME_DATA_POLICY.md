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


---

## 增量 12.2 更新：统一预测事件时间模型与本地采集证据（2026-12-16）

### 事件时间字段（必须分别记录、互不混用）
| 字段 | 含义 | 落库位置 |
|---|---|---|
| `vendor_published_at` | 供应商实际发布时间；东财/akshare 无 → 保持 NULL | collection_state / data_snapshot_metadata |
| `first_observed_at` | 系统首次观察到数据的真实时间（带时区） | collection_state |
| `fetched_at` | 本次采集完成时间（带时区，真实采集完成） | data_snapshot_metadata |
| `feature_computed_at` | 特征实际计算完成时间 | feature_snapshot / collection_state |
| `feature_available_at` | 特征最早可被预测系统使用的时间（`max(source_data_available_at, feature_computed_at)`） | feature_snapshot.feature_quality |
| `prediction_at` | 该次预测实际生成（可用）时间 = `max(fetched_at, feature_computed_at)` | **collection_state.prediction_at** |
| `training_cutoff` | 训练允许使用的标签截止时间 | 数据集构建入参 |
| `label_available_at` | 训练标签真实可用时间 | multi/multitarget_labels |

### 硬约束
- `feature_available_at <= prediction_at`；原始行情实际可用时间 <= `prediction_at`。
- **默认预测信号时刻 `PREDICTION_SIGNAL_TIME` 默认 15:05**（收盘后采集完成），不再固定 15:00——修复「15:05 才拿到数据却要求证明 15:00 已可用」的自相矛盾。
- 生产训练**优先使用每条样本持久化的真实 `prediction_at`**，历史回填样本无持久化值仍按信号时刻推导。
- **区分历史预测 vs 前瞻预测**：历史须有真实 Vendor Vintage 或其他可验证历史可用性；前瞻只能用系统真实采集的本地证据，且**只能证明采集之后**的数据可用性，不能反向证明过去已拥有数据。
- 不得通过修改时间戳为历史回测伪造 PIT 资格。

### 本地采集证据（local_capture_evidence）
- 新增表 `local_capture_evidence`（`evidence_type=local_capture`），与 `vendor_vintage_evidence` **明确区分、不混用**。
- 字段：`evidence_id/evidence_type/provider/dataset/symbol/data_snapshot_id/data_vintage_id/content_hash/source_version/adjust_method/adjust_factor_version/schema_version/captured_at/fetched_at/verification_status/verified_at`。
- 必须满足：来自真实采集；内容哈希可重算验证（`verify_local_capture_evidence`）；股票/数据源/数据集/复权/Schema 匹配；采集时间真实；与 Data Snapshot 精确关联；**创建记录不等于 verified**；不把采集时间冒充供应商发布时间（`vendor_published_at` 保持 NULL）。
- 只允许「采集时间之后」生成的预测样本使用该证据；历史回填不能因此获得历史 Strict PIT。

### PIT 分类（五类，`forward_observed != strict_pit_pass`）
`historical_non_pit / forward_observed / strict_pit_pass / unknown / blocked`。只有数据、特征、来源证据、预测时间、标签**全部通过**，才允许训练数据集认定样本合格。初步时间分类不等于完整训练资格。
