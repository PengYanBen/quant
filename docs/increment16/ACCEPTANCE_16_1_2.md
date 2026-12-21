# Increment 16.1.2 · 回测最终成交一致性 + 公司行为 Fail-Closed + 策略归因 —— 交付/验收报告

> 分支 `increment13.9b-calibration-oos-closedloop`（PR #5 保持 **Open**，未合并、未改 base、未 force push、未动 main）
> 起点 `9837603`（16.1.1 交付）→ 本次新增提交（见对话最终 SHA）。全部产物 **RESEARCH / HISTORICAL_REPLAY** 隔离，不写正式 production/OOS/ELIGIBLE。
> 本轮**只修正真实问题**，不重建系统、不加 ML、不做前端。研究配置沿用 16.1.1（15 股 × T+1/3/5 × 60 预测日 × mc 500 × 1万/3万/5万），便于修正前后可比。

## 0. 一句话结论

已修正四类仍影响回测可信度的问题——**公司行为解析不严会静默把缺失/异常当"无分红"**、**期末强制裁剪切绕过停牌/跌停可成交检查**、**T+1 预测目标日与实际退出日混用**、**把组合再投资效应误当纯止盈止损贡献**——并补齐匹配入场配对归因、真正被动基准、provenance 与股票等权汇总。真实重跑显示：**statistical_mc_path 三周期累计 −4.34%/+0.22%/−1.02%（cash=30000），仍未跑赢滚动无条件持有与被动基准；配对单笔口径下止盈止损净收益为负贡献（胜率降 15~22pp），仅单笔最大亏损略降**。结论仍属 PRELIMINARY_ONLY。

## 1. 真实修复问题（本轮）

- **P0-01 公司行为解析严格化（fail-closed）**（`raw_data.py`）：新增字段级严格解析 `_cell`，区分 {存在且为零 / 存在且合法 / 字段不存在 / 非空不可解析 / 空且业务含义不明}。**非空不可解析绝不静默转 0**；必需列缺失 → `CORPORATE_ACTIONS_UNVERIFIED`；有分配但缺除权日 → UNVERIFIED；**无分配但有字段为空（业务含义不明）→ UNVERIFIED**（不再默认 0）；空 DataFrame 不再仅凭 `len==0` 认定无记录（需 schema + 覆盖证据）。记录 `field_audit` 与 `content_hash`。**不完整公司行为的股票继续阻断成交模拟，仅保留预测准确性评价**。
- **P0-02 禁止期末强制假成交**（`portfolio.py`）：删除无条件期末强平；未退出持仓统一记 `OPEN_AT_END`，以最后可得价 MTM 计入最终权益；**已实现/未实现收益分列**（`total_realized_pnl`/`total_unrealized_pnl`/`open_positions_value`）。可选期末清算（`liquidate_at_end`，默认关）必须经停牌/跌停/可成交检查 + 完整卖出成本，并追加清算后权益记录。`resolve_order_exit` 的末日兜底由 `FILLED/TIME_EOD` 改为 `OPEN_AT_END`（仅估值，不冒充成交）。
- **P0-03 统一预测周期与可执行退出周期**（`runner_v2.py`）：逐单记录 `prediction_label_date`(t+h) / `entry_date`(t+1) / `earliest_exit_date` / `deadline_date`(max(t+h,t+2))；**T+1 目标日==入场日不可卖→顺延 t+2，标 `NOT_DIRECTLY_COMPARABLE`，不冒充 T+1 预测收益**；T+3/T+5 退出于预测目标日 t+h（报告注明"自成交日 t+1 起持有 h-1 交易日，与预测窗口差 1 日"）。各策略同一时间定义。
- **P1-04 真正配对策略归因**（`runner_v2.py` + `_paired_trade_eval`）：新增**配对单笔评价**（相同股票/预测日/入场日/入场价/股数/入场成本，不重分配资金；仅计双方都成交样本→**样本数必然一致**），比较"路径止盈止损"vs"持有到目标日"；与**组合策略评价**（共享现金、提前退出释放资金再投资，明确标注为组合整体、非纯止盈止损贡献）分别展示。
- **P1-05 修正买入持有基准**：原 `buy_and_hold` **更名 `rolling_unconditional_hold`**（滚动无条件持有，逐样本无条件入场）；新增**真正被动基准 `passive_buy_and_hold`**（研究起点等权建仓全部可执行股票、持有至期末、真实成本+公司行为+MTM）。报告分列四种策略 + 被动基准。
- **P1-06 provenance 补齐**：`snapshot_id` 纳入**公司行为内容哈希 `ch=`**（数量相同内容不同→改号）；交易明细 `model`/`algorithm_version`（不再空串）/`strategy_version`/`cost_version`/`data_snapshot_id` 正确落库；不写大型行情 DataFrame 入 DB；旧报告不覆盖。
- **P1-07 股票等权汇总**：`build_summary_v2` 的 q5 改用 `stock_equal_weight_coverage80/50`、`stock_equal_weight_width80/relwidth80/pinball` 等股票等权字段，池化 coverage 单列。
- **§九 止盈止损概率口径**：取消 `pred_tp_prob=0.5` 冒充校准概率，改为 `pred_tp_prob=None` + `prob_status=UNVALIDATED`（路径 P50 极值≠成交概率）。

## 2. 修改文件清单（新增提交）

| 文件 | 类型 | 说明 |
|---|---|---|
| `app/prediction/research/raw_data.py` | 改 | P0-01 字段级严格公司行为解析 + fail-closed |
| `app/prediction/research/portfolio.py` | 改 | P0-02 去期末强平 / OPEN_AT_END / 已实现未实现分列 / 可选清算 |
| `app/prediction/research/runner_v2.py` | 改 | P0-03 日期语义 + P1-04 配对/组合分离 + P1-05 更名&被动 + P1-06 溯源 + P1-07 等权 + §九 |
| `scripts/research_walkforward_v2.py` | 改 | 报告生成：四策略+被动+配对+时间口径+UNVALIDATED |
| `tests/test_increment16_1.py` | 改 | 适配 pred_tp_prob UNVALIDATED |
| `tests/test_increment16_1_1.py` | 改 | 适配更名 rolling_unconditional_hold / passive 策略集 |
| `tests/test_increment16_1_2.py` | 新 | 16 类针对性测试 |
| `docs/increment16/increment16_1_2_report.md/.json` | 新 | 本轮真实研究结果（旧报告保留未覆盖） |

## 3. 数据质量与成交阻断（fail-closed 生效）

本轮研究配置：15 股请求，qfq 15/15 可用，**raw 15/15 VERIFIED_RAW**，**公司行为可验证 11/15**。
**成交被阻断 4/15**：`600036、600519、600030、601899` —— 原因均为 `corporate_actions_unverified: parse_errors:1`（某分配字段为空/不可判定其业务含义，按 P0-01 从严判 UNVERIFIED）。→ 阻断其成交模拟，仅保留 qfq 预测准确性。**这是本轮严格化后比 16.1.1（13/15）更保守的 fail-closed（宁可少执行，不为凑数把空字段当 0）。**

## 4. 四种策略 + 被动基准对比（cash=30000，累计净收益，含期末未平仓 OPEN_AT_END）

| 策略 | T+1 | T+3 | T+5 |
|---|---|---|---|
| statistical_mc_path（预测区间入场 + 路径止盈止损） | −4.34% | +0.22% | −1.02% |
| MATCHED_ENTRY_HOLD（同入场，无止损止盈，持有到期） | +6.08% | +11.54% | −0.24% |
| statistical_mc_heuristic_unvalidated（终点 P10/P75） | −5.03% | +2.25% | +3.49% |
| rolling_unconditional_hold（滚动无条件持有，原 buy_and_hold） | **+9.75%** | **+8.63%** | **+7.51%** |
| passive_buy_and_hold（真正被动，研究起点等权建仓至期末） | — | — | +3.74%（单一基准，cash=30000） |

> 末列 passive 为区间独立基准（非按周期）。注意：被动基准在 cash=10000/30000 下因整手与高价股（如贵州茅台~1500/股，1 手>单仓预算）无法足额等权建仓，仅能买部分股票，其收益随资金显著变化（1万 +14.97% / 3万 +3.74% / 5万 +10.23%），属已知局限（见 §7）。

## 5. 配对单笔评价（P1-04：相同入场/股数/成本，不重分配资金；样本数两边一致）

| 周期 | 配对数 | path均净收益 | 持有均净收益 | 均差(path−持有) | path胜率 | 持有胜率 | 胜率变化 | path最大亏损 | 持有最大亏损 | path持有日 | 持有持有日 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T+1 | 91 | −0.219% | +0.489% | **−0.708%** | 35.2% | 53.9% | −18.7pp | −7.73% | −5.90% | 1.00 | 1.00 |
| T+3 | 123 | −0.026% | +0.724% | **−0.750%** | 39.0% | 61.0% | −22.0pp | −7.73% | −9.89% | 1.22 | 2.00 |
| T+5 | 155 | +0.091% | +0.710% | **−0.618%** | 43.9% | 59.4% | −15.5pp | −7.83% | −15.55% | 1.82 | 4.00 |

**诚实结论**：配对口径下，路径止盈止损**平均每笔净收益更低、胜率更低**（−0.62%~−0.75%、胜率 −15~22pp）；其唯一正面作用是**压低单笔最大亏损**（path −7.7% vs 持有 −5.9%~−15.6%），即"降波动/降尾部风险，但不增收益"。

## 6. 组合策略评价与归因（含再投资效应，勿当纯止盈止损贡献）

- **Q-A 入场过滤价值**（MATCHED vs rolling_unconditional，均持有到期，组合口径）：T+1 −3.67%、T+3 +2.91%、T+5 −7.75% → 入场过滤**贡献不稳定**（仅 T+3 为正）。
- **Q-B 止盈止损组合口径**（path vs MATCHED）：T+1 −10.43%、T+3 −11.31%、T+5 −0.78%。此差异**混入了"止盈止损提前退出→释放资金→再投资其他信号"的组合效应**，不能当纯止盈止损贡献；纯贡献见 §5 配对评价（同样为负）。

## 7. 测试与 CI

- 新增 `tests/test_increment16_1_2.py` → **16 passed**（公司行为必需字段缺失/格式错误/空 vs 异常、期末跌停/停牌不强制成交、期末未平仓权益、期末清算成本、T+1 日期语义、配对样本数一致、组合评价单独输出、更名定义、corp 哈希改 snapshot、交易 algorithm_version 非空、等权 Coverage 字段、UNVALIDATED 概率、OOS 隔离）。
- 相关模块 `test_increment16_1.py`+`test_increment16_research.py`+`test_increment16_1_1.py` → **38 passed**（含适配更名/UNVALIDATED 的维护改动）。
- 全量 `PREDICTION_ENABLED=1 pytest tests/ -q` → **892 passed**；`compileall app/prediction scripts` → **OK**；`prediction_selftest.py` → **PASS=79 FAIL=0 SKIP=0**。
- CI：`.github/workflows/ci.yml` 在 push 到本分支时触发（core 语法检查 + prediction_selftest + 全量 pytest，ubuntu py3.12）。本地等价检查全绿（py3.11 arm64）；**GitHub 托管 runner 的实际结果本沙箱无法直接观测**（PR mergeable_state=unstable 通常=CI 排队/运行中）。

## 8. 剩余数据缺口（诚实）

- 公司行为字段级从严后，**4/15 因"空/不可判定"被阻断**——若上游 akshare 对"无分配报告期"返回 NaN 而非显式 0，会被判 UNVERIFIED（本轮即因此多拦 2 股）。这是从严的代价：**宁可少执行，不冒错把异常当无分红**；后续可接入更权威的除权除息源或明确 NaN 语义以降低误拦。
- 真正被动基准在小资金（1万/3万）下因整手 + 高价股无法足额等权建仓，收益随资金波动大，代表性受限；建议更大资金或等金额/可拆股模型。
- raw 仍仅"身份级"证明未复权（无第二独立源逐值核对）；公司行为红利税 20% 近似。
- 样本 15 股 × 60 预测日、近端单一上涨市、重叠窗口非独立；止盈止损/跌停顺延的真实触发频次低。

## 9. 九个必答问题（诚实，以真实研究结果为准）

1. **公司行为缺字段/解析失败是否确定性阻断成交？** —— **是**。本轮 4/15（600036/600519/600030/601899）因分配字段空/不可判定判 UNVERIFIED，成交模拟被阻断，仅留准确性评价。非空不可解析绝不静默转 0。
2. **期末无法成交的股票是否还会被错误计为卖出？** —— **不会**。未平仓记 `OPEN_AT_END`，以 MTM 计入最终权益，已实现/未实现分列，不假造成交；期末跌停/停牌有专项测试。
3. **T+1 预测和实际可卖日期是否一致？** —— **已明确区分并标注**：T+1 目标日 t+1 == 入场日不可卖 → 退出顺延 t+2，标 `NOT_DIRECTLY_COMPARABLE`（不冒充 T+1 预测收益）；逐单记录 4 个日期；T+3/T+5 退出于预测目标日 t+h。
4. **配对评价下止盈止损是否真的改善单笔收益？** —— **否**。均差 T+1 −0.71% / T+3 −0.75% / T+5 −0.62%，胜率下降 15~22pp。唯一正面是压低单笔最大亏损（降风险不增收益）。
5. **组合中资金提前释放和再投资带来多少影响？** —— 组合口径 path vs MATCHED 差 −10.4%/−11.3%/−0.8%，其中混入"提前退出→释放资金→再入场"效应，**不等于纯止盈止损贡献**；纯单笔贡献见 §5（同样为负）。两者已分开展示。
6. **真正被动买入持有 vs 滚动无条件持有收益？** —— 真正被动(cash=30000) **+3.74%**（受小资金/整手致部分建仓局限，1万/3万/5万 分别 +14.97%/+3.74%/+10.23%，代表性受限）；滚动无条件(cash=30000) T+1/T+3/T+5 **+9.75%/+8.63%/+7.51%**。
7. **新 snapshot_id 是否对公司行为内容变化敏感？** —— **是**。`snap_parts` 纳入 `ch={corp_content_hash}`；单测 `test_corp_hash_changes_snapshot` 证明不同 corp 内容→不同 snapshot_id。
8. **每笔交易是否具备正确算法和模型身份？** —— **是**。交易明细落库 `model`/`algorithm_version`(非空)/`strategy_version`/`cost_version`/`data_snapshot_id`；单测 `test_trade_algorithm_version_present` 验证。
9. **修复后 statistical_mc 是否仍未跑赢基准？** —— **是**。`statistical_mc_path` 三周期累计 −4.34%/+0.22%/−1.02%（cash=30000），**未跑赢** rolling_unconditional_hold(+9.75%/+8.63%/+7.51%)、MATCHED_ENTRY_HOLD(T+1/T+3 为正) 与被动基准；配对单笔止盈止损为负贡献。**仍不能证明 statistical_mc 的择时与止盈止损优势。**

> 免责：历史回放研究，样本/区间有限；测试通过仅证明逻辑符合预期，不代表模型准确或策略盈利；不构成投资建议。
