# Increment 19.1 — Tushare 公司行为补充核验闭环与限流整改（验收记录）

## 一、本轮变更
- `app/prediction/research/tushare_source.py`
  - **P0 严格一对一匹配**：`strict_match_events()` / `verify_corp_via_tushare()` —— 每个 Tushare 事件只能匹配一个
    Baostock 事件、每个 Baostock 事件最多匹配一个；先精确日期，容差日期仅在**双方字段一致且候选唯一**时采纳
    （不允许仅凭日期接近）；比较 cash_div/stk_div/stk_bo_rate/stk_co_rate/事件类型；未实施预案不作已发生事件；
    去重不重复计数；输出 matched/unmatched/conflict/ambiguous；状态 VERIFIED / PARTIAL / UNVERIFIED。
    字段不足（如 Baostock adjust_factor 无 cash/stock）时保守不给 VERIFIED。
  - **P1 限流整改**：进程内**跨 Session 共享**节流状态（`_RATE_STATE`）；保守默认（dividend/adj_factor=60s）；
    支持 `TUSHARE_MIN_INTERVAL` / `TUSHARE_MIN_INTERVAL_<EP>` 环境变量；频次错误**长退避**、鉴权/积分/权限错误
    **停止重试**；**可注入 clock/sleep**（离线测试不真等）；保留请求耗时与失败原因，**不含 Token**。
- `app/prediction/research/baostock_verify.py`
  - 新增 `supplement_corp_with_tushare()` 补充核验入口：Baostock 原始验证**先执行并原样保留**；仅未通过且有明确
    `only_in_af` 缺口时才**按需**请求 Tushare 第二来源；合并保留双方原始数据（不覆盖/不伪造/不冒充）；
    **不因 Tushare 调用成功自动升级**；`PARTIAL`/`UNVERIFIED` 一律 `can_enter_corp_gate=False`；
    每个公司行为事件产出可追溯 evidence（source/date/type/cash/stock/match_method/reason/data_version…）。
- `tests/test_increment19_tushare.py`：27 例离线 mock 测试（覆盖 §八 全部条目，注入时钟不真等）。

## 二、真实数据补充核验结果（2026-12-21；Baostock 缓存 + Tushare 实请求，遵守限流）
| 股票 | Baostock corp | only_in_af 缺口 | Tushare 补充 | 最终状态 | 进入 CORP 门禁 |
|---|---|---|---|---|---|
| 600519 | UNVERIFIED | 2022-12-27, 2023-12-20（特别分红） | **RATE_LIMITED** | **PARTIAL** | 否（BLOCKED） |
| 000002 | UNVERIFIED | 2019-07-19, 2020-11-16/19/20, 2025-01-09 | 未请求（限流预算保护） | — | 否（BLOCKED） |
| 688981 | UNVERIFIED | 2020-07-16 | 未请求（限流预算保护） | — | 否（BLOCKED） |

- **BLOCKED 原因**：Tushare `dividend` 接口当前实测 **1 次/小时**频次限制（比早期 ~1 次/分钟更严），
  无法在合理时间内取得第二来源证据；程序**长退避后停止**、如实报 `RATE_LIMITED`，未强行重试、未降低限流要求。
- 即便取到 Tushare 事件：Baostock `adjust_factor` 事件本身**不含 cash/stock 字段**，只能做**日期级第二来源佐证**
  → 最高 `PARTIAL`，**不会**因 Tushare 调用成功而置 `VERIFIED`（符合"宁愿 BLOCKED，不造假"）。

## 三、结论与后续
- 匹配器与公司行为门禁逻辑已就绪且**严格、可追溯、不会重复匹配、不会错误放行**；
  本轮真实数据因 **Tushare 限流 → BLOCKED**，公司行为/raw/复权/PIT 未全部通过 → **不进入正式 LightGBM 研究**（符合 §十 停止条件）。
- 建议补齐路径（三选一）：① 升级 Tushare 积分档；② 用批量导出/本地文件替代逐股 `dividend` 调用；
  ③ 正式研究**限定在公司行为已验证**的股票上。
- 验证：全量 pytest **957 passed**；`compileall` OK；`prediction_selftest` **PASS=79**（=基线，无回归）。
