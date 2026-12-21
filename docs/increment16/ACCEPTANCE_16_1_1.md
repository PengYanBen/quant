# Increment 16.1.1 · 回测成交门禁修正 + 匹配入场基准 + 研究可信度验收 —— 交付报告

> 分支 `increment13.9b-calibration-oos-closedloop`（PR #5 保持 **Open**，未合并、未改 base、未 force push、未动 main）
> 起点 HEAD `abae92b` → 本次交付 HEAD `099e388`。全部产物标记 **RESEARCH / HISTORICAL_REPLAY**，与正式 production / OOS / ELIGIBLE 隔离，未写正式库。
> 本轮**只修正真实问题**，不重建研究系统、不新增 ML 模型、不做前端。

## 0. 一句话结论

修正了四项真实问题——**raw 未复权行情身份验证不严**、**公司行为失败却仍可成交**、**一字跌停止损被错误按止损价成交**——并新增 **MATCHED_ENTRY_HOLD 匹配入场基准** 与 **跨股票区间评价**；真实数据重跑（15 股 × T+1/3/5 × 60 预测日，5190 样本）显示：**入场过滤与止盈止损在本样本均未带来正贡献，被动买入持有反而更好；statistical_mc 点误差不优于 naive、仅区间覆盖与方向占优；尚不能证明可盈利，Q6 就绪度 PRELIMINARY_ONLY**。

## 1. 真实修复问题（P0/P1）

- **P0-01 raw 行情严格身份验证**（`raw_data.py`）：不再把 adjust 缺失/空串当未复权。以「数据源 source」为主键判定：`sina`(天然未复权)/`eastmoney fqt=0` → `VERIFIED_RAW`；`tencent(qfq)`/返回 qfq/hfq → `RAW_UNAVAILABLE`；源未知/adjust 元数据缺失/请求非未复权 → `UNVERIFIED_RAW`。**仅 VERIFIED_RAW 进入成交模拟**；逐条记录 source / requested_adjust / returned_adjust / request_params / 验证依据。拒绝通过填充 `adjust="none"` 绕过。
- **P0-02 公司行为 Fail-Closed**（`raw_data.py` + `runner_v2.py`）：区分「成功空列表(VERIFIED,n=0)」与「接口/解析失败(UNVERIFIED)」。除权日缺失、schema 缺失、覆盖区间不完整、接口异常均判 `CORPORATE_ACTIONS_UNVERIFIED`，**阻断该股成交模拟**（保留 qfq 准确性评价）；记录来源/获取时间/覆盖/条数/内容哈希。绝不把接口失败当作"没有分红"。
- **P0-03 一字跌停/停牌不可卖**（`portfolio.py`）：`_eval_exit_day` 对所有卖出触发统一检查可成交性（不再只在到期日检查）。一字跌停或停牌**不得按止损价成交**，保留持仓并顺延到复牌/开板，按当日**真实开盘价 + 滑点**退出；到期不可卖继续持有、不提前记现金；记录 `STOP_FILLED / STOP_FILLED_DELAYED / STOP_BLOCKED_LIMITDOWN / STOP_BLOCKED_SUSPENSION` 及延迟天数；每日权益仍按现金+持仓市值 MTM。时间轴向后延展 grace 交易日以允许顺延退出。
- **P1-04 MATCHED_ENTRY_HOLD 匹配入场基准**（`runner_v2.py`）：完全复用 `statistical_mc_path` 的入场候选与过滤（同 code/预测日/入场日/入场 open/entry_ok/资金/持仓上限/整手/成本/停牌涨跌停 T+1/公司行为），**无止损止盈、持有到同 deadline**。用于分别回答 A（入场过滤价值 = matched vs buy_and_hold）与 B（止盈止损价值 = path vs matched）。
- **P1-05 跨股票区间评价**（`metrics_v2.py`）：新增股票等权 Coverage80/50、区间宽度、**相对价格宽度(width/price)**、Pinball、每股票区间校准指标、时间区块分组；保留非独立样本警告；Bootstrap 按股票重采样。
- **P1-06 重跑研究 + 新报告**：新报告独立 `run_id/snapshot`，旧 `increment16_1_report.*`、`research_report.*` 均保留未覆盖。

## 2. 修改文件清单（commit 099e388）

| 文件 | 类型 | 说明 |
|---|---|---|
| `app/prediction/research/raw_data.py` | 改 | P0-01 身份验证 + P0-02 公司行为 fail-closed |
| `app/prediction/research/portfolio.py` | 改 | P0-03 跌停/停牌统一不可卖 + 顺延 + STOP_* 状态 + grace 时间轴 |
| `app/prediction/research/runner_v2.py` | 改 | P0-02 阻断接线 + P1-04 MATCHED_ENTRY_HOLD + A/B 汇总 + 版本 v3 |
| `app/prediction/research/metrics_v2.py` | 改 | P1-05 股票等权区间指标 + 时间区块 |
| `scripts/research_walkforward_v2.py` | 改 | 报告生成：四策略 + A/B + 成交率/未成交原因/平均持仓/资金利用率/回撤持续 |
| `tests/test_increment16_1.py` | 改 | 适配新签名/版本（2 行） |
| `tests/test_increment16_1_1.py` | 新 | 10 类针对性测试（离线合成数据） |
| `docs/increment16/increment16_1_1_report.md/.json` | 新 | 本轮真实研究结果 |

## 3. 本次真实研究运行

- run_id `rsrch_32b213bb817141fa` | 快照 `snap_03fedce079cbb8152464` | schema `inc16_1_1_research_v3`
- 股票池 15 | qfq 可用 15 | **raw 可成交(VERIFIED_RAW) 15** | **公司行为可验证 13**（2 只被阻断）
- 周期 T+1/3/5 | mc_sims 500 | 预测日 60 | 资金 1万/3万/5万 | 持仓上限 5 | 样本 5190
- raw 来源：sina(未复权) 与 eastmoney(fqt=0) 混合，均 `VERIFIED_RAW`；验证依据逐条记录。

### 成交阻断统计（fail-closed 生效）
| 代码 | 阶段 | 原因 |
|---|---|---|
| 600036 | execution | corporate_actions_unverified: parse_errors:1（除权日缺失） |
| 600030 | execution | corporate_actions_unverified: parse_errors:1（除权日缺失） |

→ **2/15 只因公司行为无法验证被阻断成交**（仅保留 qfq 预测准确性），符合 P0-02 预期。

## 4. 四种策略对比（cash=30000，累计净收益 / 最大回撤% / 成交笔）

| 策略 | T+1 | T+3 | T+5 |
|---|---|---|---|
| statistical_mc_path（预测区间入场 + 路径止盈止损） | −9.03% / 11.1% / 111 | −4.83% / 8.4% / 133 | −4.14% / 10.0% / 129 |
| MATCHED_ENTRY_HOLD（同入场，无止损止盈，持有到期） | +1.62% / 7.2% / 111 | +4.73% / 6.9% / 108 | −4.60% / 14.2% / 65 |
| statistical_mc_heuristic_unvalidated（终点 P10/P75 启发式） | −9.80% / 11.6% / 111 | −2.81% / 9.7% / 124 | −1.31% / 9.2% / 92 |
| buy_and_hold（无条件入场，持有到期） | **+9.75%** / 7.7% / 295 | **+8.63%** / 5.3% / 145 | **+7.51%** / 4.0% / 70 |

- **Q-A 入场过滤价值（matched vs buy_and_hold，同持有到期）**：T+1 −8.13%、T+3 −3.90%、T+5 −12.11%（matched 均差于无条件持有）→ **入场过滤未体现正贡献**。
- **Q-B 止盈止损价值（path vs matched，相同入场）**：T+1 −10.65%、T+3 −9.55%、T+5 +0.47% → **止盈止损在 T+1/T+3 明显拖累，T+5 基本持平**。

### 新旧对比（口径不同，仅定性）
- 旧 `increment16_1`（20 股×120 日·qfq逐笔）曾报 statistical_mc T+1 −7.5%、T+3 +5.9%、T+5 +21.1%。
- 新 16.1.1（15 股×60 日·raw 组合权益·含匹配基准）：statistical_mc_path 三周期**均为负**；关键新增是**用 MATCHED_ENTRY_HOLD 把"入场择时"与"止盈止损"拆开**——两者在本样本都未证明有正贡献。**二者口径/样本不同，不能直接比大小**，但"策略不稳跑赢被动"的结论一致且更严格。

## 5. 测试与 CI

- 新增 `tests/test_increment16_1_1.py` → **10 passed**（raw 身份6类 + 公司行为阻断 + 跌停止损不可成交 + 连续跌停延迟 + 停牌复牌 + matched 入场一致 + matched 成本一致 + 股票等权区间 + 版本隔离 + 不污染正式 OOS）。
- 相关模块：`test_increment16_1.py`+`test_increment16_research.py` → **28 passed**。
- 全量 `PREDICTION_ENABLED=1 pytest tests/ -q` → **876 passed**；`compileall app/prediction scripts` → **OK**；`prediction_selftest.py` → **PASS=79 FAIL=0 SKIP=0**。
- CI：`.github/workflows/ci.yml` 在 push 到本分支时触发（core 语法检查 + prediction_selftest + 全量 pytest，ubuntu py3.12）。本地等价检查全部通过（py3.11 arm64）。**GitHub 托管 runner 的实际结果本沙箱无法直接观测**；PR `mergeable_state=unstable` 通常表示 CI 仍在排队/运行。

## 6. 剩余数据缺口

- raw 仅能"身份级"证明未复权（数据源+请求+返回元数据三要素），**未做与第二独立源的逐值交叉核对**；sina/eastmoney 单源数值正确性未独立验证。
- 公司行为来自 akshare `stock_fhps_detail_em`，红利税按短期 20% 近似；无法逐笔核对到账/拆并股复杂情形。本轮有 2 只因除权日缺失被阻断。
- 样本仅 15 股 × 60 预测日、近端单一市场（多为上涨），非全市场、未覆盖多制度多状态；重叠窗口样本非独立。
- 一字跌停/停牌顺延逻辑本轮真实样本触发 0 次（近端多头），其正确性由单元测试证明、非真实频次证据。

## 7. 七个必答问题（诚实）

1. **raw 行情能否被可靠证明为未复权？** —— **能（身份级）**：本轮 15/15 均为 `VERIFIED_RAW`（sina 未复权 / 东财 fqt=0），逐条记录来源与验证依据；缺失/未知/tencent/请求非未复权一律拒收。**但**仅"身份可证"，未与第二独立源逐值核对，"数值绝对正确"未证明。
2. **公司行为不完整时是否阻断交易模拟？** —— **是**：本轮 600036、600030 因除权日缺失判 `CORPORATE_ACTIONS_UNVERIFIED`，成交模拟被阻断（仅留 qfq 准确性）。接口失败/解析失败/除权日缺失/覆盖不足均阻断。
3. **一字跌停期间触发止损是否仍会错误成交？** —— **不会**：所有卖出触发统一先判可成交性，跌停/停牌不成交、保留顺延、开板按真实开盘价+滑点退出。有单元测试覆盖。（真实样本本轮触发 0 次，正确性由测试而非真实频次证明。）
4. **statistical_mc_path 是否优于 MATCHED_ENTRY_HOLD？** —— **不优于**：cash=30000 下 T+1 −9.03% vs +1.62%、T+3 −4.83% vs +4.73%、T+5 −4.14% vs −4.60%。
5. **模型优势是否只是入场过滤而非止盈止损？** —— **两者在本样本都未证明为正**：入场过滤 Q-A 三周期 −8.13%/−3.90%/−12.11%；止盈止损 Q-B −10.65%/−9.55%/+0.47%。**不能证明模型有择时或择股优势**，被动持有反而更好。
6. **T+1/T+3/T+5 哪个周期证据更可靠？** —— 三个周期都**未显示正收益或跑赢被动**。相对最"不坏"的是 T+3（matched +4.73%、回撤 6.9%、方向 0.42、覆盖 0.85），但仍跑输同口径 buy_and_hold(+8.63%)。**无一个周期可证明可靠盈利。**
7. **是否已具备进入 LightGBM/XGBoost 同口径公平对比的条件？** —— **尚不具备（PRELIMINARY_ONLY）**：口径/门禁已统一（raw 身份、公司行为 fail-closed、跌停成交、匹配基准、跨股票区间、四策略同口径）是"必要条件"已满足；但样本/区间小、单一上涨市场、方向<50%、点 MAE 不优于 naive、策略未跑赢被动、未做严格 OOS 选参——**充分条件未满足，不能声称已具备可下结论的公平对比条件**。可作为受控初步实验的基础。

> 免责：历史回放研究，样本/区间有限；测试通过仅证明逻辑符合预期，不代表模型准确或策略盈利；不构成投资建议。
