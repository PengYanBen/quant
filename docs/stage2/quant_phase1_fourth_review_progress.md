# 第四轮整改 · 计划与进度

基线 Commit: 4407d813c87cf6001a5f0a8004fffa828c15c873

## 计划
- [ ] P0-01 原始行情快照进入 Strict PIT（data_asof/fetched_at/available_at 三义；content/hash/版本一致；fetched_at<=cutoff 或 vendor vintage 证明；fail-closed）
- [ ] P0-02 正式训练全量标签读取（分页/无静默截断/完整性校验/审计字段）
- [ ] P0-03 订单规模与成本真实性分离（order_size_status/cost_status/executable 门禁/小数股校验/成本字段）
- [ ] P1-01 日历 calendar_version_id 绑定（label/sample 保存 id；PIT 按 id 取记录；旧标签无 id 标记证据不足）
- [ ] P1-02 求解器 fail-closed（verified=False→feasible=False；resolution_limit_exceeded）
- [ ] DB 迁移（新增列：multi_horizon_labels.calendar_version_id；幂等；旧库升级；空库）
- [ ] 全量 pytest 通过；新增针对性测试
- [ ] 报告 docs/stage2/quant_phase1_fourth_review_fix_report.md
- [ ] 提交推送，提供 SHA + CI

## 风险
- R1 严格化会改变既有测试预期 → 按更严/正确口径更新（不弱化）。
- R2 calendar_version_id 波及 gate_a/gate_c/third_review 测试的 label 构造 → 统一补 calendar_version_id + by_id 记录。
- R3 P0-01 需 data_snapshot 提供 fetched_at/content_json；纯函数测试注入 dict。
- R4 大标签量测试性能 → 用可注入 count/page 函数模拟规模，真实 DB 测中小规模。
- R5 上下文刷新 → 本文件持续更新。
