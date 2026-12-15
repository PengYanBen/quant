# 第三轮定向整改 · 计划与进度

基线 Commit: a511cfb3cacd671c4e1ab7afa9a190790b26b314 (main)

## 任务清单
- [x] Item1 P0-01 PIT 强制（pit_validation.py, phase1_training.py）：cutoff=None 拒绝；available_at 缺失拒绝；逐特征证据缺失拒绝；时间/时区严格比较；解析失败不忽略；训练入口拒绝空 cutoff；旧 label-level 入口不得作为正式训练入口（区分 strict/replay/preview）；每样本保存 PIT 证据。
- [x] Item2 行情快照唯一匹配（phase1_training.py, phase1_store.py, data_versioning.py）：禁前缀取首条；优先完整 content_hash；唯一匹配/显式 id；多候选歧义拒绝；校验 symbol/source/adjust/adjust_factor_version/schema_version；版本闭环。
- [x] Item3 P1-02 订单级成本统一（formulas.py）：legacy 比例函数迁到独立 legacy_costs.py（生产不导入）；每笔 cost_config_version；estimate_only；订单输入校验（小数股/负/零/NaN/Inf/负固定费/非法滑点费率/非法证券类型）；全链路一致。
- [x] Item4 P2-01 buy_high 求解（formulas.py）：单调→二分/解析；非单调→可靠有界；独立复算；真实涨跌停（前收/板块/ST/tick）；资金模式不超支/整手/剩余现金。
- [x] Item5 P1-05 日历可获得性（trading_calendar.py, phase1_store.py, pit_validation.py）：真实 fetched_at；存 fetched_at；不可覆盖；Strict PIT 要求 fetched_at<=cutoff；缺失拒绝；当前日历不替代历史；版本+内容 hash 一致。
- [x] 全量 pytest 通过（不删/弱化旧测试）；新增测试。
- [x] 报告 docs/stage2/quant_phase1_third_review_fix_report.md
- [x] 提交推送，提供 SHA + CI 链接。

## 风险
- R1 现有 195 测试不能删/弱化；更严格 PIT 会改变部分测试预期 → 更新为新（更严）语义，并补反例。
- R2 改 dv.price_data_version 为全 64 hash → 影响 label/snapshot id；相对断言测试应仍过；需跑全量。
- R3 legacy 函数迁出 formulas 后 test_buy_decision_math 旧用例需改 import。
- R4 buy_high 资金模式价格相关股数 → 影响 gate_b 部分断言，需按新语义更新。
- R5 日历 fetched_at 强制 → gate_a store 用例/test 需注入 fetched_at<=cutoff。
- R6 上下文会被刷新 → 本文件持续更新。

## 完成
- 全量 pytest 239 passed；报告 docs/stage2/quant_phase1_third_review_fix_report.md。
