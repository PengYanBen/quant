# Increment 16 · 历史 Walk-forward 预测验证与交易策略收益研究 —— 交付与验收

> 分支：`increment13.9b-calibration-oos-closedloop`（PR #5 保持 Open，未合并、未改 base、未动 main）
> 全部产物标记 **RESEARCH / HISTORICAL_REPLAY**，与正式 production / OOS / ELIGIBLE 隔离。

## 0. 一句话结论

复用了现有 `statistical_mc`（多步路径模拟）与 `naive` 基线，新增**隔离的历史 Walk-forward 研究闭环**（严格 PIT → 准确性评价 → 真实成交模拟 → 成本 → 策略 A/B/C/D → 基准对比 → 隔离入库）。
在 40 只票 × 120 预测日 × T+1/3/5（28240 样本）上实跑：**statistical_mc 在点预测上不优于 naive；扣除成本后 T+1 为负、T+3/T+5 微正但均不优于买入持有；方向准确率 <50%**。**当前数据与证据不足以支持把结论用于真实交易决策。**

## 1. 本轮发现的真实问题

1. **数据来源 provenance 缺失 + 东财间歇不可达**：`seed_data.py` 写缓存未带来源/复权元数据，`data_adapter` 严格 qfq 门禁拒绝缓存数据；东财 push2his 间歇 `RemoteDisconnected`，回退到新浪「未复权(none)」会被门禁正确拒绝，回退腾讯 qfq 才放行。→ 研究前需用可信源重写 provenance（已处理，未改门禁）。
2. **statistical_mc 方向预测弱**：方向准确率 T+1 0.38 / T+3 0.46 / T+5 0.45，**低于 50%**，方向几乎无优势。
3. **点误差不优于 naive**：naive（预测「不变」）close MAE 反而略低（因为价格本身波动即为误差下界的近似）。statistical_mc 的价值只在**区间不确定性**（覆盖率 0.84~0.89），而非点/方向。
4. **策略不优于被动**：statistical_mc 策略 T+1 负收益，T+3/T+5 微正但均低于 buy-and-hold；入场过滤偏严（仅 ~13%~18% 窗口入场）。
5. **回撤指标口径**：`max_drawdown` 目前是「按时间排序的逐笔独立满仓交易累计净盈亏」的最大回撤，**不是真实组合权益曲线**（未做资金约束/并发持仓），仅作量级参考，不能当真实回撤。

## 2. 实际修改 / 新增文件

| 文件 | 功能 |
|---|---|
| `app/prediction/research/core.py` | 严格 walk-forward 样本生成（复用 statistical_mc/naive，仅用 ≤t 数据）+ 准确性指标（MAE/RMSE/方向/覆盖率/路径 MAE-MFE） |
| `app/prediction/research/execution.py` | 真实成交模拟（T+1/涨跌停/停牌/整手/tick/滑点/双边成本+最低佣金+印花税，复用 `decision.formulas`）+ 策略 A/B/C/D + 基准 |
| `app/prediction/research/store.py` | 独立 `data/research.db`（run_id/sample_id/strategy_version/algorithm_version/data_snapshot/cost_version，隔离） |
| `app/prediction/research/runner.py` | 编排 + 汇总 + 四问自动汇总 + 隔离入库 |
| `app/prediction/research/__init__.py` | 包入口 / 常量 |
| `scripts/research_walkforward.py` | 研究运行 CLI（控制台摘要 + JSON + Markdown 报告） |
| `tests/test_increment16_research.py` | 15 个针对性测试（覆盖验收 14 点） |
| `docs/increment16/research_report.md` / `.json` | 本轮 40 股实际运行报告 |

> 未修改任何现有生产模块、未改 `data_adapter` 严格门禁、未改 `main`、未动 PR #5 base。

## 3. Walk-forward 实际运行结果

- run_id `rsrch_632b8cf9f13c476b`，快照 `snap_453dc4d210951b91`，用时 245s，**28240 样本**，40/40 只票通过质量门禁。
- 数据区间：37 只 2020-10~2026-12（1500 根，eastmoney），3 只 2024-05~2026-12（641 根，tencent）。前复权 qfq。
- 严格 PIT：每个样本 `prediction_input_max_date == prediction_date`；篡改未来行情不改变任一预测（见测试 `test_walkforward_no_future_data`）。

## 4. 各模型 / 各周期预测准确性（close MAE / 方向 / 覆盖80）

| 模型 | T+1 | T+3 | T+5 |
|---|---|---|---|
| statistical_mc | MAE 1.166 / dir 0.380 / cov 0.840 | MAE 2.002 / dir 0.456 / cov 0.880 | MAE 2.629 / dir 0.455 / cov 0.891 |
| naive | MAE 1.156 / dir 0.275 / cov 0.018 | MAE 1.978 / dir 0.144 / cov 0.008 | MAE 2.567 / dir 0.114 / cov 0.006 |

## 5. 区间覆盖率与路径风险

- statistical_mc P10-P90 覆盖率 0.84/0.88/0.89（略高于名义 80%，轻度偏宽）；naive 近似 0（零宽点预测，不具备不确定性表达）。
- 路径 MAE/MFE 偏差（预测 vs 真实，负值表示预测波动偏小）：mc T+1 mae_bias −0.0024 / T+3 −0.0006 / T+5 +0.0004；naive 明显低估波动（−0.014~−0.030）。

## 6. 各策略扣成本后实际研究收益（cash=30000 代表性）

| 策略 | T+1 平均净收益率 / PF | T+3 | T+5 |
|---|---|---|---|
| statistical_mc | **−0.13% / 0.90**（负） | +0.21% / 1.20 | +0.19% / 1.15 |
| naive | 0 笔（无择时信号） | 0 笔 | 0 笔 |
| buy_and_hold | +0.11% / 1.13 | +0.16% / 1.16 | +0.26% / 1.20 |

## 7. 与 naive / 买入持有对比

- vs **naive（准确性）**：点 MAE 上 naive 略优；方向/区间上 statistical_mc 更优（naive 无区间）。**不能据此宣称 statistical_mc 更优。**
- vs **买入持有（策略收益）**：statistical_mc 策略在三个周期都**未能跑赢**同期买入持有；T+1 甚至为负。naive「策略」因无入场信号 0 笔（如实报告，非盈利）。

## 8. 当前不能得出的结论（诚实）

- 不能证明 statistical_mc 比 naive 更有（点/方向）预测价值。
- 不能证明基于预测的买卖策略扣成本后能稳定盈利或优于被动持有。
- 不能据此给出「合理买入价/止盈价/止损价/预期收益/最坏亏损」的可信交易建议用于真实交易。
- 测试通过仅证明**代码逻辑符合预期**，不代表模型准确或策略盈利。

## 9. 剩余 P0/P1 问题与解决方案

- **P1 前端展示页未实现**：本轮交付研究引擎 + 报告(JSON/Markdown) + `research.db` + `store.load_run()` 读取接口；`/research` 页与只读 API 待补（数据层已就绪）。
- **P1 方向准确率 <50%**：需引入特征工程 + ML 模型（已有 LightGBM/XGBoost 分位）参与 walk-forward 对比，而非仅统计 MC。
- **P1 策略未跑赢被动**：入场过滤/TP/SL/R_MIN 未调参；需参数扫描 + 严格 OOS 选参，避免过拟合。
- **P1 组合回撤口径**：需真实资金约束 + 并发持仓 + 权益曲线，替代逐笔满仓累计。
- **P1 数据面**：仅 40 只自选票、区间有限、单一市场环境；需扩池、加长历史、多市场状态。
- **P2 成本参数**：`cn_a_share_v2` 为 estimated_default，需接入券商真实费率。

## 10. 下一阶段建议

1. 先补前端 `/research` 展示页 + 只读 API（数据已就绪）。
2. 把 ML 分位模型纳入同一 walk-forward 评价口径与策略，和 statistical_mc/naive 同台对比。
3. 实现真实组合权益曲线与资金分配；做入场/止盈/止损参数扫描 + 严格 OOS 调参。
4. 扩股票池与历史长度、覆盖多市场状态；区间校准（conformal）。

## 四问明确回答

1. **statistical_mc 是否比 Naive 更有预测价值？** —— **尚不能证明。** 点预测 naive 略优；statistical_mc 仅在区间不确定性量化上有意义，方向准确率 <50%。
2. **基于预测的买卖策略扣成本后是否有正收益？** —— **不稳定、且不优于被动。** T+1 负，T+3/T+5 微正但均低于同期买入持有。
3. **哪些预测周期更好？** —— 相对而言 **T+3** 略优（方向/收益综合），T+5 接近，**T+1 最差（负收益）**；但差异在噪声范围，不能定论。
4. **当前数据是否足以支持真实交易决策？** —— **不足以（LIMITED_PRELIMINARY）。** 样本/区间/覆盖面有限，证据不支持直接用于真实交易。

## 复现 / 验证命令

```bash
cd /root/workspace/quant && source .venv/bin/activate
# 研究实跑（本次参数）
python scripts/research_walkforward.py --limit 40 --pred-dates 120 --mc-sims 800 \
    --out-md docs/increment16/research_report.md --out-json docs/increment16/research_report.json
# 针对性测试
PREDICTION_ENABLED=1 python -m pytest tests/test_increment16_research.py -q   # 15 passed
# 全量
PREDICTION_ENABLED=1 python -m pytest tests/ -q                               # 853 passed
python scripts/prediction_selftest.py                                         # PASS=79 FAIL=0 SKIP=0
python -m compileall -q app/prediction/research scripts/research_walkforward.py
```

> 免责：历史回放研究，样本/区间有限，非投资建议；结论仅供研究方法验证，不代表策略可盈利。
