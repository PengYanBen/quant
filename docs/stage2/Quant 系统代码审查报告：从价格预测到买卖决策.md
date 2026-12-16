# Quant 系统代码审查报告：从价格预测到买卖决策

- 仓库：`PengYanBen/quant`
- 审查分支：`main`
- 审查基准：`e4cc283e83773eddad495ee0f8a88e692ed42fce`
- 审查日期：2026-12-16
- 审查范围：预测训练链、Strict PIT、多周期预测、GBDT、模型运行器、回测、买入价格求解器、交易成本、预测 API、前端预测页面。
- 审查方式：读取 GitHub 当前提交源码、提交差异、GitHub Actions 实际运行结果。没有将 Agent 的自述当作独立验证结果。

---

## 一、审查结论

### 1.1 当前系统状态

| 模块 | 当前判断 | 说明 |
|---|---|---|
| 行情数据和质量检查 | 基础可用 | 已有来源、复权和行情质量检查 |
| 统计预测模型 | 可运行 | Monte Carlo 等统计模型可以输出预测 |
| ARIMA/GARCH/HMM | 有可运行实现 | 仍需通过样本外表现验证实际价值 |
| LightGBM/XGBoost | 未完成生产闭环 | 严格训练矩阵与旧预测器结构不兼容 |
| Strict PIT | 部分完成 | 原始 DataFrame 训练旁路已封堵，但 Vintage 证据真实性仍不足 |
| 多周期预测 | 有历史分布基线 | 不能直接等同于当前市场条件下的预测 |
| 买入价格求解器 | 已有基础 | 能计算满足收益、风险和成本约束的买入上限 |
| 卖出价格决策 | 不完整 | 没有完整的推荐卖出区间和退出策略 |
| 交易成本 | 已有计算 | 证据真实性和配置一致性还需验证 |
| 样本外回测 | 有框架 | ML 集成 CI 失败，不能认为全部模型有效 |
| 最终交易决策 | 尚未闭环 | 买入、卖出、净收益、风险概率还未形成统一输出 |

### 1.2 当前最重要的问题

不是缺少预测算法，而是：

1. 严格训练数据还没有真正变成可供线上预测使用的模型。
2. 多周期历史统计结果容易被误解成当前条件预测。
3. 买入求解器没有完整的卖出价格和退出决策。
4. `executable` 证据对象还不能证明交易规则和费率的真实性。
5. 回测尚未证明这些买卖价格能够在扣除成本后持续产生正收益。

因此，当前系统不应宣称已经实现可靠的自动买卖价格决策。

---

## 二、P0 级问题：必须优先解决

### P0-01：Strict 训练矩阵和 GBDT 生产预测链没有接通

**涉及文件**

- `app/prediction/strict_training_matrix.py`
- `app/prediction/models/machine_learning/gbdt.py`
- `app/prediction/service.py`
- `app/prediction/backtest/compare.py`
- `app/prediction/models/runner.py`
- `app/prediction/api.py`

**发现的代码问题**

旧 GBDT 模型的结构是：

- high：P10/P25/P50/P75/P90
- low：P10/P25/P50/P75/P90
- close：P10/P25/P50/P75/P90

也就是三个预测目标、十五个分位数模型。

但新的 `strict_training_matrix.py` 目前只构建一个 `adjusted_return` 标签：

```python
yv = lab.get("adjusted_return", lab.get("raw_return"))
```

新的 `_train_matrix()` 也只训练一个回归模型：

```python
model.fit(Xa, ya)
```

训练后返回的是：

```python
{
    "available": True,
    "trained": True,
    "n_train": ...,
    "columns": ...,
    "matrix_fingerprint": ...
}
```

这里返回的是训练元数据，不是能够供预测器调用的模型对象。

更关键的是：

- `fit_models()` 现在拒绝原始 DataFrame。
- `compare.py` 仍然调用 `_gbdt.fit_models(sub, _kind)`，其中 `sub` 是原始 DataFrame。
- `runner.py` 的预测流程需要能够调用 `.predict()` 的模型对象，并且要求 high/low/close 三个目标及五个分位数。
- `train_and_persist()` 调用 `_train_matrix()`，但当前 `_train_matrix()` 没有完成模型持久化。
- `/models/train` API 没有向 `train_models()` 传入 `training_cutoff`，而 `train_models()` 在缺少该参数时会直接 fail-closed。

这意味着严格训练入口虽然封堵了旧旁路，但真正的训练、保存、加载、预测生命周期仍未闭合。

**影响**

这是目前最严重的功能问题之一。

系统可能出现：

- 统计模型正常运行；
- ML 模型始终不可用；
- Compare 无法正常训练 ML；
- 模型训练任务提交成功，但实际没有生成可供预测使用的模型；
- Dashboard 显示模型不可用，却没有可用的 ML 预测结果。

**解决方案**

不要简单地把旧 DataFrame 训练重新打开。

建议建立统一的多目标训练体系：

```text
Strict PIT Dataset
       ↓
Validated Training Matrix
       ↓
Feature Schema Validation
       ↓
Label Schema Validation
       ↓
Multi-Target Quantile Trainer
       ↓
15 个模型
       ↓
Model Artifact Registry
       ↓
Model Reload
       ↓
Online Prediction
       ↓
Quantile Validation
       ↓
Trading Decision
```

具体要求：

1. 重新设计严格标签结构，明确包含：
   - `y_high`
   - `y_low`
   - `y_close`
2. 每个目标生成五个分位数标签，确保标签定义、复权方式和持有期一致。
3. `_train_matrix()` 必须返回真正可预测的模型集合，而不是训练元数据。
4. 模型必须持久化，并能重新加载。
5. 模型产物必须保存：
   - artifact_id
   - matrix_fingerprint
   - training_cutoff
   - prediction_cutoff
   - feature_schema_version
   - label_schema_version
   - model_version
   - 参数
   - 训练样本数量
6. `compare.py` 每个 Fold 必须使用独立的 Strict Dataset。
7. `/models/train` API 必须允许明确指定 `training_cutoff`，不能忽略该参数。
8. 预测阶段只加载符合版本要求的模型，不能重新使用原始行情训练。

**验收标准**

- 严格数据集能够训练三个目标的十五个分位数模型。
- 模型保存后重启程序仍可正常加载。
- 加载模型后可以生成 high/low/close 的完整分位数。
- Compare 每个 Fold 使用自己的 PIT 训练矩阵。
- 原始 DataFrame 训练仍然被拒绝。
- 线上预测不再因 ML 模型结构不兼容而失败。

状态：`NOT_FIXED`

---

### P0-02：Strict Vintage 检查目前主要是字段存在性检查

**涉及文件**

`app/prediction/multi_horizon.py`

新增的 `_strict_vintage_evidence(dq)` 检查：

```python
for a in (
    "data_snapshot_id",
    "content_hash",
    "fetched_at",
    "adjust_factor_version",
    "calendar_version_id"
):
    if getattr(dq, a, None) in (None, ""):
        reasons.append("missing_%s" % a)
```

这里存在一个重要问题：

它检查字段是否存在，但没有真正验证字段对应的数据证据。

例如：

- `content_hash` 是否为完整 SHA-256？
- Hash 是否由真实行情内容计算？
- `fetched_at` 是否不晚于预测时点？
- `data_snapshot_id` 是否对应不可变快照？
- `adjust_factor_version` 是否有真实版本记录？
- `calendar_version_id` 是否对应真实交易日历内容？
- Vendor Vintage ID 是否真实存在？
- Vendor 发布日期是否不晚于预测时点？

目前这段函数没有完成上述验证。

尤其值得注意的是：函数注释声称需要供应商 Vintage ID 和发布时间，但实际循环中没有检查这两个字段。

另外：

```python
_data_fingerprint(dq, df)
```

目前主要使用：

- data_asof
- source
- adjust
- 行数
- model_version

生成一个截断后的 16 位指纹。

这不足以作为完整的历史数据身份凭证。

**当前实际风险**

当前普通行情适配器没有这些完整证据，所以 MODE_B 会被阻断。这是正确的 fail-closed 行为。

但如果以后某个调用方仅仅补上几个非空字段，就可能使 `_strict_vintage_evidence()` 返回通过，而不代表真实 Vintage 已经验证。

因此，这一问题不能标记为完全修复。

**解决方案**

建立真正的 Vendor Vintage Registry：

```text
Vendor Adapter
      ↓
Vendor Vintage ID
      ↓
Immutable Snapshot
      ↓
Canonical Content SHA256
      ↓
Fetch / Publish Timestamp Validation
      ↓
Adjustment Factor Version
      ↓
Calendar Version
      ↓
Strict PIT Gate
```

必须验证：

1. Snapshot ID 能在不可变快照库中找到。
2. Hash 必须从真实内容重新计算。
3. `fetched_at` 和 `vendor_published_at` 必须不晚于对应预测时点。
4. 复权因子必须有历史版本，不能使用当前版本冒充历史版本。
5. Calendar ID 必须与真实日历内容对应。
6. 不允许调用方自行传入几个字符串就获得 Strict PASS。

如果没有真实 Vendor Vintage，必须保持：

```text
strict_status = blocked
is_strict_backtest = false
```

**验收标准**

使用真实不可变快照和真实 Vintage 测试通过；伪造 ID、短 Hash、未来发布时间、内容被篡改、复权版本不匹配全部拒绝。

状态：`PARTIAL`

---

### P0-03：买入决策的市场规则和交易成本证据仍然不能证明真实性

**涉及文件**

`app/prediction/decision/formulas.py`

本轮新增：

- `MarketRuleEvidence`
- `TradingCostEvidence`
- `market_rule_confirmed()`
- `cost_evidence_confirmed()`

这是正确的改进方向，但仍有几个缺口。

**问题一：市场规则只验证字段非空**

当前：

```python
return all(
    str(d.get(k) or "").strip()
    for k in (
        "exchange",
        "board",
        "price_limit_rule_version",
        "effective_date",
        "data_source"
    )
)
```

这不能证明：

- 交易所和股票代码匹配；
- 证券板块与真实证券属性匹配；
- ST 状态真实；
- 上市日期真实；
- 规则在预测日期已经生效；
- 传入的 `board` 与证据对象中的 `board` 一致。

当前 `_limit_pct()` 仍使用调用方单独传入的 `board` 和 `is_st`，没有把这些字段与 MarketRuleEvidence 完整绑定。

这可能出现市场规则证据与实际计算规则不一致的问题。

**问题二：交易成本证据没有与实际计算配置完全绑定**

当前 `cost_evidence_confirmed()` 主要验证：

- confirmed_status
- config_version
- commission_rate
- stamp_tax_rate
- transfer_fee_rate

但没有完整验证：

- commission_min
- buy_slippage_rate
- sell_slippage_rate
- 证据来源是否真实
- effective_date 是否适用
- 证据费率是否与实际 `TradingCostConfig` 一致

也就是说，证据对象与真正参与订单计算的费率仍可能不一致。

**解决方案**

增加两个不可随意伪造的验证层：

`MarketRuleRegistry`

按股票代码、交易所、板块、ST 状态、上市日期、交易日期和规则版本，读取权威交易规则。

`TradingCostRegistry`

保存用户或券商确认的成本配置，包含：

- 佣金比例
- 最低佣金
- 印花税
- 过户费
- 买入滑点
- 卖出滑点
- 生效日期
- 配置版本
- 来源
- 确认状态

求解器不能分别使用一份成本证据和另一份成本配置。

必须做到：

```text
TradingCostEvidence
        ↓
Registry Validation
        ↓
Validated TradingCostConfig
        ↓
Buy / Sell Cost Calculation
        ↓
Independent Recalculation
        ↓
Decision Result
```

同样，市场规则也必须由 Registry 验证，而不是信任调用方传入的字符串。

**验收标准**

- 证据字段和实际计算配置不一致时拒绝。
- 板块和股票代码不匹配时拒绝。
- 规则生效日期不匹配时拒绝。
- 费率来源缺失时只能返回估算结果。
- 只有真实、匹配且有效的证据才能允许 `executable=True`。

状态：`PARTIAL`

---

### P0-04：买入求解器没有形成完整的卖出价格决策

**涉及文件**

`app/prediction/decision/formulas.py`

当前 `solve_buy_range()` 已经能够：

- 根据预测价格寻找买入上限；
- 计算订单股数；
- 计算买入成本；
- 计算预期净收益；
- 计算最大允许亏损；
- 计算止损参考价；
- 检查净收益风险比；
- 输出 P10/P50/P90 情景。

这是一个不错的基础。

但是它还没有完整回答：

**买入以后，应该在什么价格卖出？**

当前求解器使用 `p50` 计算收益和风险收益比，并计算卖出成本，但没有形成明确的：

- 推荐卖出价格；
- 推荐卖出区间；
- 第一止盈目标；
- 第二止盈目标；
- 持有期限内的退出条件；
- 预测失效时的退出条件。

此外：

`buy_low` 是从调用方提供的 `entry_rule["entry_lower_bound"]` 取得，并不是求解器根据当前预测和行情自动推导出来的下界。

所以目前的 `buy_low` 不能直接解释成模型预测出的合理买入下限。

**解决方案**

建立独立的 `TradePlanBuilder`，不要把买入、卖出、止损和收益全部塞进一个公式。

输入：

- 当前收盘价；
- 当前预测周期；
- high/low/close 的五个分位数；
- 波动率；
- MAE/MFE；
- 交易成本；
- 交易规则；
- 用户最大亏损金额；
- 可用资金。

输出：

```json
{
  "horizon": "T+3",
  "entry": {
    "buy_low": 0,
    "buy_high": 0,
    "preferred_buy_price": 0
  },
  "exit": {
    "take_profit_1": 0,
    "take_profit_2": 0,
    "preferred_sell_price": 0,
    "stop_loss_price": 0,
    "time_exit_date": null
  },
  "scenarios": {
    "bearish": {},
    "base": {},
    "bullish": {}
  },
  "expected_net_return": 0,
  "expected_net_pnl": 0,
  "max_loss": 0,
  "risk_reward_ratio": 0,
  "decision_status": "estimate_only"
}
```

这里的数字必须由实际预测数据和成本计算产生，不能使用固定假设填充。

尤其要区分：

- `P50`：预测终点价格的中位数，不自动等于最佳卖出价。
- `P75`：较乐观的终点情景，不自动等于止盈价。
- `P90`：高分位终点情景，不代表实际一定能成交。
- `MAE`：历史最大不利变动统计，不自动等于止损价。
- `MFE`：历史最大有利变动统计，不自动等于止盈价。

**验收标准**

每个周期必须返回买入区间、卖出目标、止损参考、持有期限、成本、净收益及其计算依据。

没有足够预测数据时，返回 `insufficient_evidence`，不能伪造推荐价格。

状态：`NOT_FIXED`

---

## 三、P1 级问题：影响预测可信度

### P1-01：多周期模型仍然是历史收益分布基线，不是当前市场条件预测

文件：

`app/prediction/multi_horizon.py`

当前：

```python
p10, p25, p50, p75, p90 = (
    float(np.quantile(rets, q)) for q in QL
)

expected_return = p50
prob_up = float(np.mean(rets > flat_th))
prob_down = float(np.mean(rets < -flat_th))
```

这意味着：

- expected_return 是历史 N 日收益分布的中位数；
- prob_up 是历史样本上涨频率；
- prob_down 是历史样本下跌频率。

代码也明确将其解释为：

```text
历史样本上涨频率（无条件，非当前状态条件概率）
```

这类结果可以作为统计基准，但不能直接说成：

“当前股票未来三天有 70% 的概率上涨。”

因为它没有证明当前市场状态、成交量、趋势、波动率、板块环境等条件与历史样本相同。

**解决方案**

把系统模型分为三层：

1. Historical Baseline：历史分布基线。
2. Conditional Statistical Model：结合当前波动率、趋势、市场状态的条件预测。
3. ML Quantile Model：利用严格 PIT 训练的机器学习预测。

最终由样本外回测决定是否融合。

UI 必须区分：

- 历史统计上涨频率；
- 当前模型上涨概率；
- 经过校准的预测概率。

不能把历史频率直接包装成模型概率。

状态：`NOT_FIXED`

### P1-02：多周期 Conformal 校准没有针对重叠标签进行 Purge / Embargo

文件：

`app/prediction/multi_horizon.py`

当前 `_conformal_interval()` 使用 train/calibration/test 三段划分。

但是多周期收益标签可能重叠。

例如：

- T+5 的一个样本覆盖未来五个交易日；
- 下一日生成的另一个 T+5 样本与它共享四个交易日。

因此，仅仅按照数组索引切成三段，不足以保证校准集和测试集真正独立。

当前结果中的：

```text
oos_validated = True
```

需要谨慎处理。

**解决方案**

按照预测日期和目标日期进行 Purge / Embargo：

- T+1：至少隔离对应的目标交易日。
- T+3：隔离重叠的三日标签区间。
- T+5：隔离重叠的五日标签区间。
- 其他周期按对应 horizon 处理。

输出：

- 原始样本数量；
- Purge 数量；
- Embargo 数量；
- 校准样本数量；
- 独立测试样本数量；
- 区间覆盖率；
- 覆盖率置信区间。

不能仅有一个 `oos_validated=True` 就认定区间有效。

状态：`NOT_FIXED`

### P1-03：Actuals 兑现仍然使用下一条 K 线

文件：

`app/prediction/api.py`

当前：

```python
i = dates.index(asof)
nxt = df.iloc[i + 1]
```

这会将下一条个股 K 线当作次日兑现数据。

但如果个股停牌、行情缺失或数据源不完整，下一条 K 线不一定是目标交易日。

**解决方案**

使用权威交易日历计算 T+1 目标日期，然后精确匹配：

- 找到目标交易日行情：正常兑现。
- 目标日停牌：标记 `suspended`。
- 目标日缺行情：标记 `missing_actual`。
- 不允许自动使用更晚日期替代。

状态：`NOT_FIXED`

### P1-04：目前缺少完整的交易路径回测

现在的模型误差、分位数误差和价格区间覆盖率，不能直接证明买入策略有盈利能力。

一个预测模型即使 close 的 MAE 很低，也可能出现：

- 买入价格过高；
- 目标卖出价无法触及；
- 先触发止损再上涨；
- 交易成本吃掉全部收益；
- 涨停、跌停或停牌导致无法成交。

**解决方案**

新增独立的 `TradePlanBacktest`：

每个历史预测日：

1. 只使用当时已经可获得的数据生成预测。
2. 生成买入区间。
3. 生成止盈、止损和时间退出规则。
4. 使用后续真实 OHLC 数据模拟订单成交。
5. 扣除佣金、印花税、过户费和滑点。
6. 记录实际净收益。
7. 统计交易成功率、盈亏比和最大回撤。

尤其要考虑同一根 K 线同时触及止盈和止损的情况。没有更细粒度数据时，必须采用保守成交假设，不能默认先止盈。

建议输出：

- 胜率；
- 平均盈利；
- 平均亏损；
- 盈亏比；
- 单笔期望净收益；
- 累计净收益；
- 最大回撤；
- Profit Factor；
- 手续费占比；
- 未成交率；
- 按 T+1/T+3/T+5 分组的表现。

状态：`NOT_FIXED`

---

## 四、下一阶段建议架构

不建议继续单纯增加算法，而应该把系统重构为以交易决策为中心的架构。

```text
                行情供应商
                    |
                    v
           不可变行情快照/Vintage
                    |
                    v
              Feature Builder
                    |
                    v
              Label Builder
                    |
                    v
            Strict PIT Dataset
                    |
                    v
           Multi-Target Quantile
                    |
                    v
              Model Registry
                    |
                    v
             Prediction Engine
                    |
           +--------+--------+
           |                 |
           v                 v
       T+1预测            T+3预测
           |                 |
           +--------+--------+
                    |
                    v
             Prediction Fusion
                    |
                    v
              TradePlanBuilder
                    |
        +-----------+-----------+
        |           |           |
        v           v           v
      买入区间     卖出目标     止损参考
        |           |           |
        +-----------+-----------+
                    |
                    v
             Trading Cost Engine
                    |
                    v
              Net Return Engine
                    |
                    v
             TradePlanBacktest
                    |
                    v
                Dashboard
```

## 五、Dashboard 最终应该回答什么

不要再把 Dashboard 重点放在展示 LightGBM、XGBoost、ARIMA、GARCH、HMM 的名称和分数上。

模型只是计算工具，最终应该把它们的输出转化为实际交易决策信息。

建议每只股票的卡片按以下结构设计。

### 5.1 交易决策摘要

| 项目 | 展示内容 |
|---|---|
| 当前价格 | 最新可信收盘价 |
| 预测周期 | T+1 / T+3 / T+5 |
| 推荐买入区间 | 价格下界—上界 |
| 优先买入参考价 | 满足约束的参考价格 |
| 目标卖出区间 | 第一止盈—第二止盈 |
| 建议止损价 | 基于风险预算和历史不利变动 |
| 预测目标价 | P50 |
| 悲观目标价 | P10 |
| 乐观目标价 | P90 |
| 预计净收益率 | 扣除双边成本后的收益 |
| 预计净利润 | 根据实际投入资金计算 |
| 最大允许亏损 | 根据风险预算计算 |
| 风险收益比 | 净盈利与净亏损之比 |
| 决策状态 | READY / ESTIMATE_ONLY / BLOCKED |

### 5.2 预测价格图

建议使用 ECharts 展示：

- 当前价格；
- 买入价格区间；
- P10；
- P25；
- P50；
- P75；
- P90；
- 第一止盈；
- 第二止盈；
- 止损参考线。

不同周期使用不同颜色或切换标签。

注意：终点价格分位数与持有期间的价格路径不是同一概念，图表不能把 P10/P90 误画成持有期间的最低价和最高价。

### 5.3 预期收益情景

| 情景 | 预测依据 | 展示结果 |
|---|---|---|
| 悲观 | P10 / 不利价格路径 | 净收益、净亏损 |
| 基准 | P50 | 预期净收益 |
| 乐观 | P90 / 有利价格路径 | 净收益 |
| 风险预算 | 用户最大亏损 | 允许买入股数、最大亏损 |

每个情景都必须使用同一份有效交易成本配置计算。

### 5.4 决策依据

每个买卖价格都应该能点击查看来源：

- 使用了哪些模型；
- 模型权重；
- 训练样本数量；
- 预测周期；
- 预测时间；
- 数据快照版本；
- P10/P50/P90；
- 波动率；
- MAE/MFE；
- 交易规则版本；
- 成本配置版本；
- 历史回测结果。

这样用户看到的不是一个孤立的价格，而是一个可以追溯、复算的决策。

---

## 六、整改优先级

| 顺序 | 任务 | 优先级 |
|---|---|---|
| 1 | Strict Matrix → 三目标十五分位模型 → 持久化 → Reload → Predict | P0 |
| 2 | 修复 Compare 使用 Strict Dataset 的逐 Fold 训练链 | P0 |
| 3 | Vintage 证据真实验证，不再只检查字段存在 | P0 |
| 4 | MarketRuleRegistry / TradingCostRegistry | P0 |
| 5 | TradePlanBuilder：买入、卖出、止损、时间退出 | P0 |
| 6 | 历史统计基线与条件预测明确区分 | P1 |
| 7 | Conformal Purge / Embargo | P1 |
| 8 | Actuals 按权威交易日历兑现 | P1 |
| 9 | TradePlanBacktest 完整交易路径回测 | P1 |
| 10 | Dashboard 交易决策视图 | P1 |

## 七、GitHub Actions 实际核验

当前最新提交对应 GitHub Actions：

- Run #23：整体失败。
- Core Syntax & Selftest：SUCCESS。
- Core Pytest：SUCCESS。
- ML Integration：FAILURE。
- ML Selftest WITH ML：PASS=77、FAIL=2、SKIP=0。
- Full pytest WITH ML：SKIPPED。

失败项目：

```text
FAIL optional lightgbm 可用
FAIL optional xgboost 可用
```

失败原因：旧自检流程仍尝试通过原始 DataFrame 训练，遭到 Strict PIT Gate 拒绝。

因此，提交说明中的 `347 passed` 不能代表最新提交在完整 ML CI 中通过。

GitHub Actions：

https://github.com/PengYanBen/quant/actions/runs/49625997240

## 八、下一轮开发的最终验收目标

下一阶段不以“新增多少文件、多少算法、多少测试”为完成标准。

而是必须真正完成以下流程：

```text
指定股票
    ↓
指定预测日期
    ↓
指定持有周期
    ↓
读取严格合格的数据
    ↓
模型预测未来价格分布
    ↓
计算买入区间
    ↓
计算止盈和止损
    ↓
扣除交易成本
    ↓
计算悲观/基准/乐观净收益
    ↓
历史样本外交易回测
    ↓
展示决策依据和可信程度
```

验收时必须能拿出一只股票的完整结果：

1. 当前价格是多少？
2. 推荐买入区间是多少？
3. 为什么这个区间合理？
4. 优先买入参考价是多少？
5. 推荐卖出区间是多少？
6. 什么情况下应该止损？
7. 如果投入 10,000 元，预计买多少股？
8. 悲观、基准、乐观三种情况下分别能赚多少钱或亏多少钱？
9. 扣除交易成本后净收益率是多少？
10. 过去类似条件下的策略实际表现如何？
11. 预测数据是否通过 Strict PIT？
12. 哪些数据或证据不足，导致决策只能作为估算？

任何一项没有足够数据，都必须明确标记为估算或不可用。

---

## 九、最终审查意见

当前系统的方向没有必要推倒重来，但开发重心必须转移。

**不要把“模型数量多”当作系统已经成熟。**

对这个项目而言，真正有价值的不是同时运行十几个模型，而是：

- 模型预测的价格有依据；
- 买入区间有计算过程；
- 卖出目标有收益和风险依据；
- 净收益扣除了真实交易成本；
- 历史回测能够证明策略是否有效；
- 每一个结论都能追溯到当时可获得的数据。

建议先完成 P0 的训练闭环、真实证据门禁和交易决策闭环，再进入更大规模的模型优化。

**最终产品应该是一套能够解释“为什么这个价格买、为什么这个价格卖、预计收益多少、可能亏多少、这个判断有多可靠”的短周期量化决策系统，而不是一个单纯展示模型预测曲线的系统。**