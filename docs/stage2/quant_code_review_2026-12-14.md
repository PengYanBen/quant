# InStock（PengYanBen/quant）代码审查报告

> **审查日期：** 2026-12-14  
> **仓库：** https://github.com/PengYanBen/quant  
> **分支：** `main`  
> **审查基准提交：** `c5dd76c2e80e883a2217567449d3a5e868e14e40`  
> **审查范围：** 现有主系统、`app/prediction/` 次日价格预测模块、API、数据接入、前端、回测脚本、依赖和 Stage 2 文档。

## 1. 总体结论

当前代码已经把 T+1 预测功能以独立目录、独立 SQLite 数据库、可选依赖和独立页面接入原项目，整体隔离思路是正确的。`PREDICTION_ENABLED` 默认关闭，主系统原有行情、K线、选股、策略回测和模拟交易没有被预测模块替换；现有 `services.get_kline()`、`services.get_spot()`、`indicators.compute_all()` 和 ECharts 也得到了复用。

但从代码实现看，**当前版本更接近“可运行的预测原型”，还不能把预测价格、概率区间和模型比较结论视为经过严格验证的量化结果**。最需要优先修复的不是再增加模型，而是数据质量门禁、数据来源/新鲜度、涨跌幅规则、概率计算和回测评价方法。

### 审查判断

| 维度 | 判断 | 说明 |
|---|---|---|
| 模块隔离 | 良好 | 独立 `app/prediction/`、独立 DB、可选依赖、默认关闭 |
| 现有系统兼容 | 基本合理 | 通过 `main.py` 条件挂载，复用现有服务层 |
| 数据可靠性 | 需优先整改 | 数据适配器未真正拒绝部分严重异常；缓存可能返回旧数据；来源标记不可靠 |
| 统计模型 | 原型级 | 经验 Bootstrap 可作基准，但不是已校准的概率预测模型 |
| 机器学习 | 已有基础实现 | LightGBM/XGBoost 按单只股票训练；仍有分位数、价格限制和运行效率问题 |
| 模型融合 | 初级实现 | 当前等权平均分位数，不是严格的概率分布混合 |
| 回测可信度 | 需优先整改 | 失败日期会被静默跳过；对比结论存在测试集选择偏差和跨股票尺度问题 |
| 前端 | 已接通基本流程 | 已有预测、模型对比和 actuals 页面，但区间校准及数据质量说明不足 |
| 自动化测试 | 不充分 | 有离线自检脚本；仓库树中未发现 `.github/workflows/` 或独立 pytest 测试目录 |

**建议：先完成本报告 P1 项，再扩大模型、股票数量和回测窗口。** 不建议在 P1 问题修复前，将现有输出作为可靠的次日价格概率预测结果。

## 2. 优先级说明

- **P0 — 阻断：** 可能造成数据破坏、安全风险或系统无法启动；当前静态审查未确认 P0。
- **P1 — 高优先级：** 可能直接造成预测、概率或回测结论错误，应在依赖预测结果前修复。
- **P2 — 中优先级：** 影响模型解释、运行可靠性、扩展性或结果可维护性。
- **P3 — 改进项：** 文档、可观测性和工程质量优化。

## 3. 已确认问题与解决方案

### P1-01：数据校验发现严重异常后，仍可能将数据标记为可用

**位置：** `app/prediction/data_adapter.py:81-113`  
**代码：** [data_adapter.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/data_adapter.py#L81-L113)

**问题：**

1. `high < max(open, close)` 或 `low > min(open, close)` 只加入 `warnings`，没有阻止预测。
2. 非正价格被加入 `q.issues`，但后续仍然执行 `q.ok = True`；除非样本量不足，否则 `q.ok` 仍可能为 True。
3. `strict` 参数并未实际改变处理逻辑；函数尾部两个分支都返回相同结果。
4. 对 `volume` 的缺失值、负值和异常值没有相应的强制门禁。

**影响：** 错误 OHLC 数据可能继续进入 ATR、收益率、Monte Carlo 和 GBDT 训练，生成表面正常但实际基于坏数据的预测。

**解决方案：**

- 明确区分 `fatal_errors` 和 `warnings`；存在非正价格、OHLC 关系错误、日期重复无法消歧、必要字段缺失时，`ok=False` 并拒绝预测。
- 对可自动修复的问题（例如日期排序）记录修复数量和原始数据摘要；不要自动“修复”价格关系错误。
- 让 `strict=True` 真正执行硬失败；非严格模式也必须返回 `ok=False`，不能继续进入模型。
- 增加 `volume >= 0`、`amount >= 0`、有限数值、无 `inf` 检查。

**建议测试：** 构造 high 小于 open、low 大于 close、close 为 0、volume 为负数、OHLC 含 `inf` 等输入，确认全部被拒绝；合法数据仍可通过。

### P1-02：预测模块不能确认行情来源、复权口径和数据是否为最新

**位置：**
- `app/prediction/data_adapter.py:24-27`、`app/prediction/data_adapter.py:101-104`
- `app/services.py:92-112`
- `app/em_client.py:74-75`、`app/em_client.py:139-149`

**代码：**
- [data_adapter.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/data_adapter.py#L24-L27)
- [services.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/services.py#L92-L112)
- [em_client.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/em_client.py#L139-L149)

**问题：**

1. `data_adapter` 将来源固定填写为 `source="eastmoney"`、`adjust="qfq"`，但 `services.get_kline()` 并不向调用者返回实际来源元数据。
2. 东方财富日线失败时，`em_client.kline()` 会回退到新浪日线；`_sina_kline()` 的注释明确为**未复权**。预测适配器却仍将其标记为东财前复权。
3. `services.get_kline()` 在缓存存在时会先返回缓存；缓存过期时只是后台刷新后仍立即返回旧数据。预测适配器没有检查缓存年龄，也没有检查最新 K 线是否为预期交易日。
4. 因此，在数据源降级、缓存滞后或盘后数据尚未更新时，模块可能对旧数据或不同复权口径的数据进行预测，而结果元数据却显示为东财 qfq。

**影响：** 这是预测系统最重要的数据可信度问题之一。模型可能使用未复权历史数据或滞后交易日数据，却将结果保存为标准前复权预测；后续回测也可能无法重现当时实际使用的数据。

**解决方案：**

- 在行情客户端返回结构中增加 `source`、`adjust`、`fetched_at`、`cache_age_seconds`、`is_fallback`、`data_asof` 等元数据；不能在预测层硬编码。
- 预测模式下提供严格行情接口：如果需要 `qfq`，新浪未复权回退必须标记为不兼容并拒绝进入该模型，或由独立的复权因子流程转换并验证。
- 预测任务启动前检查最新 K 线日期、交易日历、数据更新时间；超过配置的最大陈旧时间时拒绝预测，不能静默使用旧缓存。
- 将“取数时间”和“行情最后交易日”分开保存；每条预测记录保存输入行情快照的版本/哈希，确保回测可复现。

**建议测试：** 模拟东财成功、东财失败回退新浪、缓存新鲜、缓存过期、盘后数据缺失等情况，验证来源标签与是否允许预测。

### P1-03：涨跌幅限制规则不完整，而且机器学习结果没有做涨跌停约束

**位置：**
- `app/prediction/models/statistical/baseline.py:21-27`、`baseline.py:38-53`
- `app/prediction/models/_common.py:24-31`

**代码：**
- [baseline.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/models/statistical/baseline.py#L21-L53)
- [_common.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/models/_common.py#L24-L31)

**问题：**

1. `price_limit(code)` 仅根据代码前缀返回 10% / 20% / 30%，并明确将无法识别的 ST 按主板 10% 处理。
2. 没有按交易日期、证券状态、上市初期、风险警示、退市整理等状态判断当日是否适用普通涨跌幅限制。
3. Monte Carlo 的价格截断只在统计基准中使用；`assemble_targets()` 的 LightGBM/XGBoost 预测只做 high/low/close 关系修正，没有交易规则约束。
4. 融合结果可能因此继承机器学习模型的越界价格。
5. 规则判断基于静态代码前缀，没有将证券当日状态作为输入参数。

**影响：** 统计模型与 ML/融合模型可能给出不符合该股票该交易日规则的价格。对于 ST、新股上市初期或特殊交易状态，静态规则尤其容易出错。

**解决方案：**

- 建立 `trading_rules` / `security_status` 服务，输入证券代码和预测交易日，返回当日有效的涨跌幅规则、是否无涨跌幅限制、参考价和规则来源。
- 规则要按生效日期版本化，不能只按代码前缀判断。
- 所有模型（统计、ML、融合）统一经过一个 `price_constraint` 后处理器；如果当日没有涨跌幅限制，不要强行截断。
- 使用当日交易所参考价/除权除息处理后的有效基准价约束价格，而不是盲目使用前复权价做交易所限价基准。
- 保存修正前后数值、采用的规则 ID 和修正原因。

**建议测试：** 主板普通股、ST、创业板、科创板、北交所、上市初期无涨跌幅限制以及除权日的边界测试。

### P1-04：Monte Carlo 的涨跌概率与经过涨跌停修正的价格分布不一致

**位置：** `app/prediction/models/statistical/baseline.py:104-114`  
**代码：** [baseline.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/models/statistical/baseline.py#L104-L114)

**问题：**

- `sims` 先按当前收盘价的 0.5～1.5 倍进行数值截断。
- `_quantile_targets()` 内部另外使用 `np.clip()`，将 high/low/close 分布截到涨跌幅区间，但该函数没有修改原始 `sims`。
- 随后的 `up/down/flat` 概率仍从原始 `sims["close"]` 计算，而不是从最终受交易规则约束的收盘价模拟分布计算。

**影响：** 在历史样本包含大幅波动、当前股票涨跌停幅度较小时，方向概率可能统计到实际不可能实现的涨跌幅；显示的价格区间和上涨/下跌概率描述的不是同一个预测分布。

**解决方案：**

- 对每条模拟路径先应用当日有效交易规则，再从同一份最终路径样本计算 high/low/close 分位数和方向概率。
- 概率分类应使用与模型定义一致的收益率阈值，并明确横盘阈值是相对今日收盘还是其他基准。
- 保存原始模拟分布、约束后的模拟分布和最终概率，以便审计。

### P1-05：机器学习分位数预测没有保证分位数单调，也没有强制校验区间有效性

**位置：**
- `app/prediction/models/machine_learning/gbdt.py:54-68`、`gbdt.py:81-101`
- `app/prediction/models/_common.py:10-21`

**代码：**
- [gbdt.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/models/machine_learning/gbdt.py#L54-L68)
- [_common.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/models/_common.py#L10-L21)

**问题：** P10、P25、P50、P75、P90 是分别训练的独立模型。不同分位数模型可能出现交叉，例如 P10 高于 P25，或者 P75 高于 P90。`_fix_consistency()` 只检查同一分位数下的 `low <= close <= high`，没有检查同一个目标自身的分位数单调关系。

**影响：** 可能生成负宽度区间、分位数排序异常或不合理的 P10/P90 区间。当前自检主要检查统计基准的分位数单调，ML/融合循环只检查 high/low/close 之间的关系，未充分覆盖此问题。

**解决方案：**

- 在所有模型输出之后统一执行分位数交叉检查。
- 可使用 isotonic regression / rearrangement 等方法做单调重排，并记录修正前后差异。
- 如果交叉幅度超过阈值，不要静默修正，应将该模型结果标记为不可用或低可信。
- 增加三个目标、五个分位数的完整单调性与区间宽度测试。

### P1-06：Walk-Forward 回测静默跳过失败日期，报告的测试天数可能高于真实有效样本数

**位置：**
- `app/prediction/backtest/walk_forward.py:77-86`、`walk_forward.py:115-117`
- `app/prediction/backtest/compare.py:62-70`、`compare.py:124-129`

**代码：**
- [walk_forward.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/backtest/walk_forward.py#L77-L117)
- [compare.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/backtest/compare.py#L62-L129)

**问题：** 两个回测循环在统计模型预测失败时直接 `continue`，没有记录失败日期和失败原因。最终 `_meta.test_days` / `_window.test_days` 使用计划循环长度 `n - 1 - start`，而不是成功生成预测的实际数量。

**影响：** 如果部分日期因样本不足、数值问题或模型异常未预测，报告仍可能显示完整测试窗口；不同模型的有效样本数也可能不同，比较不再公平。

**解决方案：**

- 对每个目标日期保存 `attempted / succeeded / skipped / failed` 数量、日期和原因。
- 严格区分“计划测试交易日数”和“有效预测数”。
- 比较模型时，主对比必须使用各模型共同成功的日期集合；另行报告模型覆盖率。
- 如果有效样本低于门槛，回测状态应为 `incomplete`，不能标记 `done` 并给出胜负结论。
- 不允许通过吞掉异常让回测看起来成功；至少将异常汇总写入结果。

### P1-07：当前所谓“80%区间”没有接入共形校准，界面 actuals 容易造成概率误解

**位置：**
- `app/prediction/calibration/conformal.py:1-28`
- `app/prediction/models/statistical/baseline.py:57-61`
- `app/prediction/api.py:104-110`
- `web/static/js/prediction.js` actuals 展示区域

**代码：**
- [conformal.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/calibration/conformal.py#L1-L28)
- [api.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/api.py#L104-L114)

**问题：** `conformal.py` 明确只是校准脚手架，代码中没有把 `rolling_conformal_width()` 接入预测服务、区间生成或回测。当前 `interval_80` 只是 P10～P90 的名义分位数区间。API/前端却以 `close_in_80_range`、`落入80%区间` 的方式呈现命中情况。

**影响：** 用户容易把名义 P10～P90 区间误解为已经在历史数据上校准到 80% 覆盖率的区间。当前代码并没有提供这种保证，也没有展示实际覆盖率和区间宽度的长期统计。

**解决方案：**

- 在校准功能接通前，统一将 UI 文案改为“名义 P10–P90 区间”，不要直接称为已校准的“80%置信区间”。
- 使用严格按时间先后的 calibration window 保存历史预测残差。
- 针对 high/low/close 分别做区间校准；评估 coverage、width、pinball loss，并按波动状态分组。
- 对 A 股时间序列非平稳问题，使用滚动校准并明确说明覆盖率是历史经验评估，不宣称无条件保证。

### P1-08：模型对比报告的“融合是否更优”判定存在测试集选择偏差，跨股票平均 MAE 也不可直接比较

**位置：**
- `app/prediction/backtest/compare.py:101-122`
- `docs/stage2/comparison-report.md:3-5`、`comparison-report.md:32-42`

**代码/报告：**
- [compare.py](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/app/prediction/backtest/compare.py#L101-L122)
- [comparison-report.md](https://github.com/PengYanBen/quant/blob/c5dd76c2e80e883a2217567449d3a5e868e14e40/docs/stage2/comparison-report.md#L32-L46)

**问题 A：测试集上挑选“最佳独立模型”再做比较。**

`run_compare()` 在同一个测试窗口上计算各独立模型 MAE，再用该测试窗口挑出 `best_independent`，然后判定融合是否优于这个“最佳模型”。这相当于使用测试结果做模型选择，产生选择偏差。它可以作为描述性排名，但不能据此宣称具备独立的统计证据。

**问题 B：跨股票直接平均原始价格 MAE。**

`comparison-report.md` 把不同价位股票的 MAE（元）直接求平均。高价股票的误差数值天然可能更大，因此总体平均会被价格尺度影响，不能公平比较跨股票模型质量。

**问题 C：样本窗口短。**

当前报告是 8 只股票、每只 15 个交易日；每只股票只有 15 个测试样本。该规模只能用于早期 smoke test / 探索性观察，不足以支撑稳定的模型优劣结论或行业结论。

**解决方案：**

- 将历史切分成 train / validation / final test：验证集用于选模型、选权重；最终测试集只做一次确认。
- 采用嵌套 walk-forward 或按时间滚动的 model-selection 流程，禁止在 final test 上挑“最佳独立模型”。
- 跨股票总体统计使用 NMAE（明确分母定义）、收益率误差、每股标准化误差或按股票等权的损失；不要直接平均人民币 MAE。
- 报告有效预测数、预测覆盖率、置信区间、按时间段和波动状态的表现；股票数和测试窗口逐步扩大。
- 把当前 8×15 报告标记为“探索性小样本报告”，不能标记为已证明融合优劣。

## 4. 中优先级问题与工程优化

### P2-01：主预测结果仍然是 Monte Carlo 统计基准，而不是机器学习或融合结果

**位置：** `app/prediction/service.py:47-55`、`service.py:3-5`；前端主表读取 `p.targets`。

**问题：** `predict_one()` 将 `mc["targets"]` 写入主字段 `targets`，将融合结果单独放到 `ensemble_targets`。前端主结果表和预测图使用 `p.targets`。因此目前页面的主预测结果实际上仍是 `statistical_mc`；LightGBM/XGBoost/ensemble 主要出现在模型竞技场表中。

**建议：** 如果产品定义是“B 机器学习为主、A 数学统计为独立基准”，应增加显式的 `primary_model` / `selected_prediction`，由验证集模型策略决定；同时保留 `statistical_baseline`、`lightgbm`、`xgboost`、`ensemble` 独立结果。未证明 ML 或融合更优前，可继续默认展示统计基准，但 UI 必须明确写“当前主结果：统计基准”，不能让用户误以为融合结果是主预测。

### P2-02：融合方式直接平均各模型分位数，不等于融合预测分布

**位置：** `app/prediction/models/_common.py:34-44`、`app/prediction/models/ensemble/ensemble.py:13-32`

**问题：** 当前对各模型同一分位点的价格做加权平均。一般情况下，`0.5*Q_modelA(0.1)+0.5*Q_modelB(0.1)` 并不等于两个模型预测分布的 50/50 mixture 的 10% 分位数。因此融合结果不一定保持所声称的分布解释。

**建议：** 优先让每个模型提供预测样本或可计算 CDF，再按权重混合分布并重新取分位数；若暂时只能平均分位数，应将它命名为“分位数点预测加权”，不要把它解释成严格的混合概率分布。权重也应只从历史验证集获得。

### P2-03：HMM 输出的是无语义状态编号，不是已识别的牛市/熊市/震荡状态预测

**位置：** `app/prediction/models/statistical/advanced.py:66-80`

**问题：** HMM 默认 3 个状态，返回 `latest_state` 的整数编号。HMM 状态标签本身是置换不变的，没有天然的 S0=上涨、S1=下跌等语义。当前代码没有按状态收益/波动特征对状态进行稳定命名，也没有计算下一时点状态转移概率；`predict_proba(X)[-1]` 是最后一个已观测时点的后验状态概率，而不是直接给出的下一日状态概率。该结果目前也没有作为 GBDT 特征或融合权重输入。

**建议：** 使用训练窗口内每个状态的条件收益、波动率和持续期进行状态语义映射；通过 `filtered_state_prob @ transition_matrix` 计算下一交易日状态概率；滚动重训时做状态对齐，防止标签交换；未完成上述步骤前，UI 只显示“隐状态编号/概率”，不要展示为方向结论。

### P2-04：预测任务使用无上限 daemon thread，服务重启会丢失正在运行的任务

**位置：** `app/prediction/service.py:61-98`；前端 `prediction.js:31-40`

**问题：** 每次预测/回测都直接启动一个 daemon thread，没有任务并发上限、队列、取消机制或重启恢复。进程退出时 daemon thread 会被终止，而 SQLite 中的任务可能一直停留在 pending/running。前端只轮询 240 秒，超时后显示失败，但后台线程并不会因此取消。

**建议：** 最小方案采用受限 `ThreadPoolExecutor` + 信号量 + 持久化任务状态；启动时把上次遗留的 `pending/running` 标为 `interrupted` 并允许重试。更稳妥方案是引入独立任务队列。增加进度、取消、重试、最大执行时长和队列长度。

### P2-05：每次预测都重新拟合大量模型，20 只股票的耗时和资源开销可能很大

**位置：** `app/prediction/models/runner.py:13-35`、`gbdt.py:44-68`、`gbdt.py:71-101`、`service.py:61-65`

**问题：** 每只股票每次运行会顺序尝试 ARIMA、GARCH、EGARCH、HMM、LightGBM、XGBoost；每个 GBDT 需要为 3 个目标 × 5 个分位数分别拟合模型，即每个算法每只股票最多 15 次 fit。20 只股票批量执行时，计算量显著。`PREDICTION_MODEL_DIR` 已配置，但当前流程并没有利用持久化模型产物复用训练结果。

**建议：** 将“训练/更新模型”和“每日推理”拆开；按计划周期训练、保存模型及训练元数据，预测时只加载模型。对模型加入超时、缓存、并发限制和耗时监控。若坚持按日重训，应限制可运行模型数并提供明确的任务 ETA/进度，但不能仅靠浏览器等待。

### P2-06：actuals 只是临时回查，不是持久化的预测兑现记录

**位置：** `app/prediction/api.py:81-114`、`repository.py:20-30`、`repository.py:150-162`

**问题：** `/actuals` 每次从行情缓存查找 asof 后一交易日数据并即时返回，没有把实际 OHLC、误差、区间命中结果写入数据库。它默认只读取最近 20 条预测；多次重复预测会产生相同股票/日期的重复记录，没有 `(code, asof, model_version)` 唯一键。

**建议：** 新增 `prediction_actuals` 或 `prediction_evaluations` 表，按 `prediction_id` 幂等回填实际 OHLC、实际日期、误差、区间命中和回填时间。增加唯一约束和 upsert；历史绩效应从持久化记录聚合，而不是依赖页面每次临时查询。

### P2-07：API 参数校验不足

**位置：** `app/prediction/api.py:26-32`、`api.py:45-52`、`api.py:117-129`、`repository.py:56-60`

**问题：** 股票代码只做字符串去空格，没有格式/市场/证券状态校验；重复代码可重复计算；`history_days`、`days`、`limit` 没有上下界。尤其 SQLite `LIMIT` 接收负数时可能返回大量记录。`PREDICTION_MIN_STOCKS` 配置当前未被使用。

**建议：** 用 Pydantic 请求模型；校验 6 位证券代码、去重、股票数量、历史天数、回测天数、模拟次数和查询 limit；为每个参数定义安全边界。错误应在创建后台任务前返回 4xx。

### P2-08：离线自检脚本对可选依赖的要求与安装文档不一致

**位置：** `scripts/prediction_selftest.py:128-143`；`requirements-prediction.txt`；`docs/stage2/usage.md`

**问题：** 使用说明把 statsmodels、arch、hmmlearn、LightGBM、XGBoost 作为可选依赖，但自检脚本无条件断言 ARIMA/GARCH/HMM/LightGBM/XGBoost 均 `available=True`。只安装主 `requirements.txt` 的环境，即使统计基准正常，也会在这些断言处失败。

**建议：** 将测试分为 `core` 和 `optional-models` 两组：核心测试在只安装主依赖时必须通过；可选模型测试在安装 `requirements-prediction.txt` 的 CI job 中执行。缺库应标记为 skipped，而不是算作模型功能失败。补充针对 P1 问题的回归用例。

### P2-09：预测模块 API 没有访问控制，任务接口可被重复调用

**位置：** `app/main.py:24-27`、`app/prediction/api.py:45-52`、`service.py:77-98`

**问题：** 主应用配置了通配 CORS，预测 API 没有认证、速率限制或任务并发限制。若服务部署在可信本机以外的网络环境，外部请求可能反复启动计算密集型预测/回测任务。

**建议：** 若仅本机使用，限制监听地址或使用反向代理访问控制；若会在局域网/公网部署，至少给预测写接口增加认证、速率限制、并发配额和审计日志。CORS 不能替代认证。

## 5. 目前实现与功能目标的差距

| 目标/设计意图 | 当前仓库实现 | 判断 |
|---|---|---|
| 数学统计独立基准 | Monte Carlo empirical OHLC bootstrap + ATR + naive；ARIMA/GARCH/EGARCH/HMM 为可选旁路输出 | 部分完成 |
| ML 主预测 | LightGBM/XGBoost 分位数模型已实现，但按单股历史训练 | 部分完成；当前主字段仍使用 statistical_mc |
| 数学特征增强 ML | 当前 GBDT 特征是技术指标/量价/价格结构；未注入 GARCH/HMM/ARIMA/MC 输出 | 未完成 |
| 三个目标分位预测 | high/low/close 各 5 个分位数 | 已有，但缺单调约束和全面价格限制 |
| 概率分类器 | 当前方向概率来自统计 bootstrap；没有独立 ML 分类器 | 未完成 |
| 动态市场状态融合 | 当前静态等权融合；HMM 状态不参与权重 | 未完成 |
| 共形校准 | 有函数脚手架，未接入服务/API/默认区间 | 未完成 |
| ML/融合全量历史回测 | compare 中逐日训练 LightGBM/XGBoost；标准 walk-forward 仍主要评估统计基准 | 部分完成 |
| 持久化模型训练产物 | 有模型目录配置，但没有完整模型保存/加载训练流水线；`/models/train` 返回 501 | 未完成 |
| 实际预测兑现历史 | actuals 临时回查，未持久化实际结果 | 部分完成 |

## 6. 建议整改顺序

### 第一批：先保证数据和预测结果可信（P1）

1. 修复 `data_adapter`：严重数据错误必须硬失败，`strict` 参数生效。
2. 修复行情数据元数据：准确记录 Eastmoney/Sina、qfq/未复权、缓存新鲜度和行情截止日；严格模式不能静默混源。
3. 实现按交易日期的动态涨跌幅规则，并统一作用于所有模型。
4. Monte Carlo 在最终受约束的模拟样本上同时计算价格分位和方向概率。
5. ML 分位数加入单调性检查/修正和无效结果降级。
6. 回测记录失败日期和实际有效样本数，禁止静默跳过后仍报告完整窗口。
7. 在共形校准接入前修正“80%区间”文案；接入后用独立校准窗口评估覆盖率。
8. 重做模型比较流程：验证集选型、独立最终测试、跨股票标准化损失和足够样本长度。

### 第二批：改善模型质量与工程可靠性（P2）

1. 明确主预测策略：统计基准、ML、融合谁是主输出，界面必须显示实际主模型和模型版本。
2. 改造融合：按预测分布/CDF 或模拟样本进行组合，不简单平均分位点。
3. HMM 做状态语义映射和下一日状态概率预测，再决定是否作为 ML 特征。
4. 后台任务引入受限执行池、重启恢复、取消和进度。
5. 把模型训练和每日推理分离，使用模型产物复用。
6. actuals 建立持久化兑现表，按 prediction_id 幂等记录。
7. API 参数全面 schema 校验，并按部署环境增加访问控制。
8. 将核心/可选依赖测试拆分，建立自动 CI。

### 第三批：提高可维护性（P3）

1. 增加预测任务、模型训练、缓存和回测的结构化日志。
2. 为预测数据库增加常用查询索引、保留策略和数据清理工具。
3. 为模型注册表保存算法、参数、依赖版本、训练窗口、特征版本、随机种子、数据快照哈希。
4. README、Stage 2 使用说明和真实对比报告统一标记“已实现 / 部分实现 / 计划中”。
5. `main` 分支建议通过 PR 和自动化检查保护；当前 GitHub 分支元数据显示 `protected=false`。

## 7. 建议新增的回归测试清单

| 编号 | 测试场景 | 预期结果 |
|---|---|---|
| T01 | high < max(open, close) | 数据拒绝，不生成预测 |
| T02 | low > min(open, close) | 数据拒绝，不生成预测 |
| T03 | OHLC 为 0、负值、NaN、Inf | 数据拒绝并记录原因 |
| T04 | Eastmoney 失败、Sina fallback | source=新浪、adjust=none；严格 qfq 模式拒绝 |
| T05 | 缓存超过最大年龄 | 不使用旧缓存生成预测 |
| T06 | ST / IPO / 退市整理 / 除权日 | 按预测日期采用正确交易规则 |
| T07 | GBDT 分位数交叉 | 单调修正或模型不可用；不能输出负宽度区间 |
| T08 | ML 预测超出当日价格限制 | 统一约束器处理并记录修正 |
| T09 | 统计模拟收益超过涨跌停 | 方向概率从受约束样本计算 |
| T10 | Walk-forward 某日模型异常 | 记录 failed date；实际样本数与报告一致 |
| T11 | 某个模型部分日期缺失 | 公平比较共同日期，并报告覆盖率 |
| T12 | 校准窗口与测试窗口时间重叠 | 测试失败，阻止运行 |
| T13 | 只安装主依赖运行核心自检 | 核心测试通过，可选模型为 skipped |
| T14 | 批量 20 只股票、重复并发请求 | 任务并发受控、可查询进度、不无限创建线程 |
| T15 | 进程重启时存在 running task | 恢复或标记 interrupted，不永久卡住 |
| T16 | 同一股票同一 asof 重复预测 | 按策略幂等保存，不重复污染 actuals 统计 |

## 8. 本次审查的边界与未验证事项

1. 本报告是基于 GitHub `main` 分支指定提交的源码静态审查；没有在真实运行环境中安装依赖、启动服务或连接东方财富/AKShare 实际跑行情。
2. 仓库 `docs/stage2` 记录了 `prediction_selftest.py` 的 PASS=41，以及 8 只股票 × 15 个交易日的对比报告。这些是仓库内已有记录，本次没有在运行环境中独立重跑，因此不把它们表述为本次审查验证通过。
3. 本次未对真实市场预测准确率作判断，也没有声称模型一定能预测明天价格；报告只评价实现、数据流程和验证方法。
4. 浏览器端未执行真实交互验收；已检查页面模板和 JS 代码路径，但未做截图/跨浏览器测试。

## 9. 最终结论

**当前代码结构值得保留，不建议推倒重写。** 预测模块的独立边界和复用现有服务层的方式合理。下一步应以“数据可信、约束正确、回测可信”为目标做一轮质量加固，而不是继续增加更多算法。

最优先的修复路径是：

**数据来源/新鲜度与硬校验 → 交易规则统一 → Monte Carlo/GBDT 输出约束 → Walk-Forward 失败透明化 → 独立验证集与最终测试集 → 概率区间校准。**

只有上述环节通过回归测试和足够长的样本外验证后，才适合将机器学习或融合结果设为默认主预测。

---

**报告结束**
