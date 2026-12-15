# Gate A–C 整改 · 任务清单 / 风险清单 / 进度

基线 Commit: 7b7826b23e18f6f15281b317248bba5f8453651c（main）

## 任务清单
### Gate A（最高优先级，P0-01）
- [x] A1 phase1_store 增加「逐样本匹配」查询：find_feature_snapshots / list_all_*（绕过200分页）/ find_data_snapshot
- [x] A2 phase1_training 重写 build_training_dataset_from_store：逐 (symbol,anchor,horizon,feature_snapshot_id,feature_version,source_data_version,label_id,label_version) 匹配；强制 PIT（即使未给 expected_feature_version）；默认版本选择；缺失/歧义排除并给原因
- [x] A3 训练样本可追溯字段 + 数据集汇总（总数/合格/排除/按原因/按horizon/按数据版本）
- [x] A4 新增 test_phase1_gate_a.py（12 场景）

### Gate B
- [x] B1 P1-01 buy_low 仅在可靠入场依据时输出，否则 null + entry_range_status="insufficient_evidence"；不再用 P10 当 buy_low
- [x] B2 P1-03 去掉 P10=P50*0.9 伪造；分位数缺失→null+missing_quantile；校验 P10<=P25<=P50<=P75<=P90 顺序；区分 model_prediction vs assumption
- [x] B3 P1-02 订单级成本贯穿 solve_buy_range（资金/股数、整手、tick、涨跌停、买卖双边费用、最低佣金）；calculation_mode
- [x] B4 P2-01 buy_high 求解改进（有界求解 + tick/整手/涨跌停 + 求解轨迹 + 原因）；独立验证
- [x] B5 新增 Gate B 测试

### Gate C
- [x] C1 P1-04 不可变行情快照：保存完整 OHLCV 内容(content_json)，full-precision hash（不用 round6 掩盖），fetched_at 真实(未知=null)，历史重建
- [x] C2 P1-05 交易日历版本：calendar_version_id 含 content_hash、不可变新增（禁 INSERT OR REPLACE）、历史重建
- [x] C3 PIT 日历校验加强（coverage/version 可证可获得）
- [x] C4 新增 Gate C 测试

### 收尾
- [x] 全量 pytest 通过（保留 148 + 新增）
- [x] 数据库迁移/兼容测试（空库初始化、旧库升级、重复迁移）
- [x] 报告 docs/stage2/quant_phase1_gate_abc_fix_report.md（15 章节）
- [x] 提交并 push，提供 SHA

## 风险清单
- R1 现有 148 测试不能删/弱化；改动需向后兼容。→ 保留纯函数 build_training_samples 标签级逻辑；新匹配逻辑放 matched 层 + store。
- R2 逐样本匹配依赖 label.price_data_version == snapshot.source_data_version 的内容级一致性（同 df 计算）。
- R3 数据快照与标签的 linkage 依赖 content_hash 前缀匹配（截断32位）；需保证同源。
- R4 交易成本统一重构易破坏既有 test_buy_decision_math。→ 保留 legacy 比例函数，新订单级路径独立；报告如实标注 PARTIALLY_FIXED。
- R5 SQLite ALTER TABLE 迁移需幂等、可回滚。
- R6 会话上下文会被刷新 → 本文件持续更新进度。

## 进度更新
- Gate A 完成：phase1_training 逐样本匹配 + phase1_store 查询 + test_phase1_gate_a.py 12 passed。

## 最终进度
- Gate A/B/C 代码与测试完成；全量 pytest 199 passed。
- 报告：docs/stage2/quant_phase1_gate_abc_fix_report.md
