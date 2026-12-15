# 第四轮整改 · 计划与进度

基线 Commit: 4407d813c87cf6001a5f0a8004fffa828c15c873
核验时 HEAD: 7a7c9dd539ed1a5415f2a004e33485fd22a1902e（v_1216，为基线的直接子提交）

## 计划
- [x] P0-01 原始行情快照进入 Strict PIT（data_asof/fetched_at/available_at 三义；content/hash/版本一致；fetched_at<=cutoff 或 vendor vintage 证明；fail-closed）
- [x] P0-02 正式训练全量标签读取（分页/无静默截断/完整性校验/审计字段）
- [x] P0-03 订单规模与成本真实性分离（order_size_status/cost_status/executable 门禁/小数股校验/成本字段）
- [x] P1-01 日历 calendar_version_id 绑定（label/sample 保存 id；PIT 按 id 取记录；旧标签无 id 标记证据不足）
- [x] P1-02 求解器 fail-closed（verified=False→feasible=False；resolution_limit_exceeded）
- [x] DB 迁移（新增列：multi_horizon_labels.calendar_version_id；幂等；旧库升级；空库）
- [x] 全量 pytest 通过；新增针对性测试
- [x] 报告 docs/stage2/quant_phase1_fourth_review_fix_report.md
- [ ] 提交推送，提供 SHA + CI

## 核验状态
- 上述代码与测试已包含在提交 7a7c9dd（基线的直接子提交）。
- 全量测试：`python3 -m pytest tests/ -q` → 268 passed；第四轮专项：29 passed。
- 既有测试改动经逐行审查为“收紧”，未弱化。
- 详细逐项核验结论见 `docs/stage2/quant_phase1_fourth_review_fix_report.md`。

## 风险
- R1 严格化会改变既有测试预期 → 按更严/正确口径更新（不弱化）。【已落实：见 fix report §1】
- R2 calendar_version_id 波及 gate_a/gate_c/third_review 测试的 label 构造 → 统一补 calendar_version_id + by_id 记录。【已落实】
- R3 P0-01 需 data_snapshot 提供 fetched_at/content_json；纯函数测试注入 dict。【已落实】
- R4 大标签量测试性能 → 用可注入 count/page 函数模拟规模，真实 DB 测中小规模。【已落实】
- R5 上下文刷新 → 本文件持续更新。
