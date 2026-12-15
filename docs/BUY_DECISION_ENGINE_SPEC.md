# 买入决策引擎规格（BUY DECISION ENGINE SPEC）

> 规划文档。审计基准 SHA `0dc3ff21cf55e49d40294fc20b11d0875c41c5d3`。定义 Layer 4「买入决策引擎」的数学公式、净收益、风险约束、止损参考、不确定性与 N/A 规则。
> **当前代码中该引擎完全缺失**（见 `CURRENT_SYSTEM_GAP_ANALYSIS.md` P0-1），本文为落地规格。

---

## 0. 输入 / 输出

**输入**：
- 分布对象 `dist`（来自 Layer3）：各周期 `P10/P25/P50/P75/P90`（价格）、`prob_up/down/flat`（标注是否校准）、`expected_return`（口径显式）、`mfe/mae`、`volatility`、`calibration_status`、`validation_status`、`sample_count`、`data_quality`。
- 现价 `P0`（行情时间 `asof`）。
- 交易成本参数：佣金率 `fee_buy/fee_sell`、印花税率 `stamp`（卖出单边）、滑点率 `slip`、最小交易单位/涨跌停规则。
- 用户约束：目标周期 `h`、最低净收益率 `r_min`、最大可承受回撤 `dd_max`、风险偏好。
- 模型一致性：各可用模型对该周期的方向/收益一致性。

**输出**（`buy_decision_snapshot`）：
合理买入区间 `[buy_low, buy_high]`、最高可接受买入价 `buy_max`、悲观/中位/乐观目标价、预期净收益、目标达成概率、最大不利波动、止损参考、风险收益比、模型意见一致性、计算依据与来源；门禁不满足 → `N/A` + 原因。

---

## 1. 交易成本模型（净收益口径）

统一综合成本率（按方向）：
```
c_buy  = fee_buy + slip
c_sell = fee_sell + stamp + slip          # 印花税仅卖出
```
买入实际成本 = `P_buy·(1 + c_buy)`；卖出实际到账 = `P_sell·(1 - c_sell)`。
**净收益率**：
```
net_return(P_buy, P_sell) = P_sell·(1 - c_sell) / [ P_buy·(1 + c_buy) ] - 1
```

---

## 2. 最高可接受买入价与合理买入区间

由「期望卖出价取 P50、要求净收益 ≥ r_min」反解 `P_buy`：
```
P_sell(=P50)·(1 - c_sell) / [ P_buy·(1 + c_buy) ] - 1 ≥ r_min
=> buy_max = P50·(1 - c_sell) / [ (1 + r_min)·(1 + c_buy) ]        (最高可接受买入价)
```
合理买入区间：
```
buy_high = min( buy_max, P0 )                      # 不高于当前价也不超过收益约束上限
buy_low  = max( P_stop_bound, buy_high - width )   # 下沿由风险约束反推
```
- `P_stop_bound`：由止损距离反推的下限（见 §4），保证买入区间内即便触发止损，亏损不超 `dd_max`。
- `width`：区间宽度 = `k·ATR` 或由分位宽度映射（可配置），**不得**用「当前价 × 固定折扣」硬凑。
- 必须给出可复现依据：`{P50, c_buy, c_sell, r_min, ATR/波动, dd_max, k}`。

## 3. 多情景目标价与目标达成概率

- 悲观目标价 = `P10`（标注：持有期终点收益分布 P10，非最低价）；保守悲观可用 `P25`。
- 中位目标价 = `P50`；乐观目标价 = `P75`（或 `P90`，显式标注）。
- **目标达成概率**（到价概率）：
  - 若概率已校准：`P(P_sell ≥ target)` 直接用校准后分布/概率；
  - 若未校准：仅报告「历史经验分布下终点≥target 的样本比例」并**标注为未校准的历史频率**，不作为条件概率。

## 4. 风险约束与止损参考（禁止把 P10 当止损价）

- **最大不利波动 MAE**：来自 `dist.expected_mae`（历史 T+N 窗口内平均最大不利变动）或风险模型条件波动。
- **止损参考**（建议区间，非承诺）：
```
stop_ref ≈ P_buy·(1 - max(dd_max, alpha·vol_h))     # vol_h 为持有期条件波动，alpha 可配
并结合历史路径 MAE：stop_ref ≥ P_buy - MAE_pctl
```
- 明确声明：`P10` 是**终点收益分位**，不等于持有期最低价；止损必须结合 MAE、价格路径与波动率，**不得**用 `P10` 直接充当止损价。
- **最大回撤约束**：买入需满足「触发止损时亏损 ≤ dd_max」。

## 5. 预期净收益与风险收益比

- 预期净收益（正常情景）：`E_net = net_return(buy_high, P50)`（以买入区间上沿/建议价买入，卖出取 P50）。
- 风险收益比：`RR = (P50 - P_buy) / (P_buy - stop_ref)`；要求 `RR ≥ rr_min`（用户约束）。
- 悲观情景压力测试：`net_return(buy_high, P10)`（甚至 P05）应给出并标注；若为强负，调低 `buy_high` 或返回 N/A。

## 6. 不确定性处理

- 区间宽度 `P90-P10` 过宽（超过阈值，按周期可配）→ 决策置信不足 → 缩小区间或 N/A。
- 模型意见分歧大（各模型方向不一致 / 收益分布重叠差）→ 降低置信或 N/A。
- `data_quality.ok=False`、样本 `< minimum_training_samples`、`validation_status != passed`、`calibration` 缺失且概率分支需概率 → 相应降级或 N/A。

## 7. N/A 规则（硬门禁，不满足即不给买入建议）

返回 `decision_status = "N/A"` 并给原因，当任一成立：
1. `data_quality.ok != True`（数据不可信/陈旧/复权不明）。
2. `sample_count < minimum_training_samples`（该周期样本不足）。
3. 该周期/模型 `validation_status` 未通过（未做 OOS 或失败）。
4. 预测区间过宽（`P90-P10` 超阈值）或模型分歧过大。
5. 概率分支需要校准概率但 `calibration_status` 非 calibrated。
6. 无法构建交易规则（`trading_rules` 缺/状态未知）导致无法约束价格。
7. 目标周期目标日已过或无行情。

> N/A 时仍可展示「预测分布」作为参考，但**明确不给买入价/买入区间**。

---

## 8. 数学示例（仅演示公式，不是任何真实股票预测）

参数：`P0=100, P50=108, P25=101, P10=95, P90=118, ATR=2.0, r_min=0.05, dd_max=0.08, alpha=1.5, vol_h=0.06, c_buy=0.0008, c_sell=0.0018, rr_min=1.5`

1) 最高可接受买入价：
`buy_max = 108·(1-0.0018)/[(1.05)(1+0.0008)] = 108·0.9982/1.05084 ≈ 102.60`

2) 买入区间上沿：`buy_high = min(102.60, 100) = 100`

3) 止损参考：`stop_ref ≈ 100·(1 - max(0.08, 1.5·0.06)) = 100·(1-0.09) = 91.0`；结合 MAE 约束取较紧者。

4) 风险收益比：`RR = (108-100)/(100-91.0) = 8/9 ≈ 0.89 < rr_min(1.5)` → **不满足风险收益约束** → 决策应返回「N/A：风险收益比不足（0.89<1.5）」或建议更低买入价。

5) 若 `buy_high` 下调至 96：`RR=(108-96)/(96-91)=12/5=2.4≥1.5`，`E_net=net_return(96,108)=108·0.9982/(96·1.0008)-1≈0.1209=12.1% ≥ r_min` → 可行区间约 `[91, 96]`。

> 该示例说明：**买入价由「成本+收益要求+风险约束+风险收益比」共同反解，而非拍脑袋折扣**；不达标必须 N/A。

---

## 9. 可复现与审计

- 每次决策落 `buy_decision_snapshots`：入参（成本/约束/周期）+ 采用的分布快照 ID + 公式版本 + 中间量 + 结果 + N/A 原因。
- 同一 `(symbol, base_date, horizon, params, data_snapshot_id)` 结果幂等一致。
- 决策不得引用测试集/未来数据；严格 PIT 下只用基准日前可得分布。

## 10. 验收标准

- 给定固定分布与参数，公式输出与手算一致（单元测试覆盖 §8 示例）。
- N/A 七条门禁各有触发用例。
- 买入区间/止损/风险收益比均可追溯计算依据；无「固定折扣」实现。
- 前端调整目标周期/最低净收益/成本/风险约束后**重新请求后端计算**（非仅改文字）。


---

## 11. Phase 1 修订：§9 净风险收益比 / 止损约束 / 买入区间（数学层，未实现引擎）

> 本节为对 §2–§5 数学规格的**修正**，并提供可执行纯函数与数学测试（`app/prediction/decision/formulas.py`、`tests/test_buy_decision_math.py`）。**不实现完整买入决策引擎。**

### 11.1 净风险收益比（修正 §2 的 gross RR）
不再使用 `(P50 - P_buy)/(P_buy - P_stop)` 的 **gross** 口径。改为基于净额：
```
buy_cost(b)   = b·(1 + fee_buy + transfer + slippage) + fixed_buy
sell_net(s)   = s·(1 - fee_sell - stamp_sell - slippage) - fixed_sell
gross_return(b,s) = s/b - 1
net_return(b,s)   = sell_net(s)/buy_cost(b) - 1
exp_net_profit(b,target) = sell_net(target) - buy_cost(b)
exp_net_loss(b,stop)     = buy_cost(b) - sell_net(fill(stop))
net_RR = exp_net_profit(b,target) / exp_net_loss(b,stop)
```
区分比例费用（佣金/印花税/过户费/滑点）与固定费用（fixed_buy/fixed_sell）。

### 11.2 止损约束（修正 §4 的 `max(dd, alpha·vol)` 逻辑风险）
旧式 `P_stop = P_buy·(1 - max(dd_max, alpha·vol))` 的问题：当 `alpha·vol > dd_max` 时，止损距离被波动放大，**亏损突破用户最大亏损约束**。修正：
- **用户最大亏损是硬上限**，不可被波动率估计覆盖。
- 止损距离 `d` 必须同时满足：`d ≥ min_stop_dist`（噪声/流动性下限）且 `d ≤ max_d_by_loss`（由用户最大亏损反解，含跳空与卖出成本）。
- 若 `min_stop_dist > max_d_by_loss` → **不可行**（返回 `feasible=False`，引擎应 N/A）。
- 止损可跳空成交：`fill = stop_ref·(1 - gap_ratio)`，不能假设一定在止损价成交。

### 11.3 买入区间（修正 §3，约束求解而非打折）
`solve_buy_range(p0,p50,p10,r_min,dd_max_ratio,vol_h,...)` 在 `[0.5·cap, cap]` 内搜索同时满足：
①`net_return(b,p50) ≥ r_min`；②`b ≤ p0`；③ 最大亏损（vs 买入额）`≤ dd_max_ratio`；④`net_RR ≥ rr_min`；⑤`stop_dist ≥ min_stop_dist`。
无解 → `feasible=False`（返回 N/A）。**禁止**用当前价打折、P10 当止损、P50 直接当卖出。

### 11.4 数学测试
`tests/test_buy_decision_math.py`（7 项）覆盖：gross vs net、最高买入价反解、净风险收益比、**波动大但最大亏损硬约束不被覆盖(§9.2)**、最小止损距离致不可行、跳空致不可行、买入区间可行/不可行。
