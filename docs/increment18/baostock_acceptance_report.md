# Increment 18 · Baostock 数据源真实性验收报告

- baostock 版本: `00.9.40` ｜ 区间: 2019-01-01 ~ 2026-12-21 ｜ 耗时: 244.3s
- 股票池(8只): adjust VERIFIED=8 ｜ corp VERIFIED=2 ｜ raw VERIFIED_RAW=2 ｜ 可用于正式研究=2
- 隔离: {"tags": ["RESEARCH", "HISTORICAL_REPLAY"], "writes_production": false}

## 一、逐股票结果

| 代码 | 板块 | adjust | corp | raw | cov | raw行 | 送转/分红事件 | 可用 |
|---|---|---|---|---|---|---|---|---|
| 600000 | 沪市主板 | VERIFIED | VERIFIED | VERIFIED_RAW | 1.0 | 1933 | 现金9/送转0/同时0 | True |
| 000001 | 深市主板 | VERIFIED | UNVERIFIED | UNVERIFIED_RAW | 1.0 | 1933 | 现金12/送转0/同时0 | False |
| 000002 | 深市主板 | VERIFIED | UNVERIFIED | UNVERIFIED_RAW | 1.0 | 1933 | 现金6/送转0/同时0 | False |
| 600036 | 沪市主板 | VERIFIED | VERIFIED | VERIFIED_RAW | 1.0 | 1933 | 现金10/送转0/同时0 | True |
| 600519 | 沪市主板(高分红) | VERIFIED | UNVERIFIED | UNVERIFIED_RAW | 1.0 | 1933 | 现金12/送转0/同时0 | False |
| 300750 | 创业板 | VERIFIED | UNVERIFIED | UNVERIFIED_RAW | 1.0 | 1933 | 现金9/送转0/同时1 | False |
| 688981 | 科创板 | VERIFIED | UNVERIFIED | UNVERIFIED_RAW | 1.0 | 1561 | 现金0/送转0/同时0 | False |
| 002415 | 深市主板 | VERIFIED | UNVERIFIED | UNVERIFIED_RAW | 1.0 | 1933 | 现金11/送转0/同时0 | False |

## 二、交叉对比（与 AkShare，统一复权口径）

| 代码 | qfq vs tencent(最大相对差) | raw vs sina(最大相对差) |
|---|---|---|
| 600000 | 0.046467 | 0.0 |
| 000001 | 0.034951 | 0.0 |
| 000002 | 0.0 | 0.0 |
| 600036 | 0.047311 | 0.0 |
| 600519 | 0.018236 | 0.0 |
| 300750 | 0.044985 | 0.0 |
| 688981 | 0.0 | 0.0 |
| 002415 | 0.025198 | 0.0 |

## 三、十章问题逐条回答（PASS/FAIL/BLOCKED/NOT RUN，均含实际证据）

1. Baostock 独立于东财 push2：**PASS** — is_available=True(ok); 全部 8 只股票数据均由 baostock 自身服务器提供，未使用东财 push2
2. 板块/股票/年份覆盖：**PASS** — 加载 8/8；覆盖 2019-01-01~最新交易日；科创板 688981 自 2019-07 上市，起始日相应靠后（属正常）。
3. raw 满足 VERIFIED_RAW：**FAIL** — 2/8；不复权数据经 OHLC 合法性/正价/成交量/重复/交易日历覆盖/来源追溯/公司行为 全量校验；非仅凭 adjustflag=3。
4. qfq/raw/复权因子关系验证：**PASS** — 8/8；公式: hfq = raw × backAdjustFactor；qfq = raw × foreAdjustFactor（治理因子行=dividOperateDate≤交易日的最新一行），实测残差≈0
5. 分红送转足以支持公司行为验证：**FAIL** — 2/8；含送转/同时事件股票: ['300750']；adjust_factor 的除权除息日与分红送转 dividOperateDate 交叉核对；报告年度≠生效日，按 operate date 使用。
6. 与 AkShare 差异：qfq vs tencent 最大差 {'n': 8, 'max': 0.047311, 'median': 0.030075}；raw vs sina 最大差 {'n': 8, 'max': 0.0, 'median': 0.0}；已统一复权口径比较（qfq↔qfq、raw↔raw）；差异明细如上，不自动择优。
7. Baostock 适合作历史研究主源：**FAIL** — 可用 2/8
8. AkShare 继续作备用源：**PASS** — 保留 AkShare(Sina/Tencent) 作为备用源（Baostock 不可用时回退；默认路径未改动，已由单测覆盖）。
9. 具备执行真实 LightGBM Walk-forward 条件：**FAIL**（条件满足=False）；LightGBM 运行状态=**NOT RUN** — 数据源条件若全部满足即可执行正式 LightGBM Walk-forward；**本轮聚焦数据源验收，LightGBM 正式研究未在本轮运行**（不在数据未全面验收前跑，避免用未验收数据生成研究报告）。
10. P0 问题：无；P1 问题：
    - baostock query_adjust_factor 的 adjustFactor 字段语义不稳定（部分行=backAdjustFactor，部分行=foreAdjustFactor）；本适配器改用明确的 fore/backAdjustFactor 字段，不依赖 adjustFactor。
    - 东财 push2 仍被限流（baostock 已独立于此），AkShare qfq 依赖腾讯回退、raw 依赖新浪回退，作为备用源存在数据源差异（见 q6）。
    - 样本为当前上市股票（幸存者偏差）；本轮仅 8 只降规模验证，不代表全市场。

> 本报告由真实数据实际运行生成；mock 单测不代表真实行情。区间对比均先统一复权口径；不一致只报差异不择优。
