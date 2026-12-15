# quant 多周期预测系统代码审查报告

**审查日期：** 2026-12-15  
**仓库：** [PengYanBen/quant](https://github.com/PengYanBen/quant)  
**审查分支：** `main`  
**审查基准 Commit：** `993bd83512dc198c583d8bbda543581e038b5141`  
**Commit 链接：** https://github.com/PengYanBen/quant/commit/993bd83512dc198c583d8bbda543581e038b5141  
**CI Run：** https://github.com/PengYanBen/quant/actions/runs/49509103908  
**预览页：** https://lcgpzgzs-8080.devbridge-s2.hwtunnel.com/prediction

---

## 1. 审查结论

本次提交完成了六周期配置、历史模式 A/B、价格统计预测、预测快照、兑现 API 和前端入口，整体功能框架已经建立。但从代码实现看，当前多周期模块还不能作为可信的“多周期预测与严格历史回测”版本投入使用。主要问题不是 UI 美观度，而是**交易日历、标签期限、严格模式判定、概率含义、历史评估隔离和兑现重试机制存在实质缺陷**。

### 总体判断

| 维度 | 判断 | 说明 |
|---|---|---|
| 六周期配置 | 基本完成 | T+1/T+2/T+3/T+5/T+10/T+20 已集中配置 |
| 前端可用性 | 有基本入口，体验较弱 | 新旧预测流程并列，缺少数据质量、样本数、可用日期及历史表现上下文 |
| 预测方法 | 目前是经验分布基线，不是条件预测模型 | 期望收益、上涨概率来自历史前向收益分布，没有按当前市场状态建模 |
| 预测概率可信度 | 未充分验证 | `prob_up` 是历史频率；`confidence_score` 是启发式分数 |
| 交易日历 | **存在确定性兼容缺陷** | 代码调用的 AKShare 函数名已改名，CI 使用的 AKShare 版本会走工作日兜底 |
| 标签与兑现期限 | **存在期限错位风险** | 标签按个股 K 线行数偏移 N 行，目标日却按交易所交易日历计算 |
| 严格 PIT | **严格标记过于宽松** | 没有把日历来源和完整数据门禁纳入严格状态；空结果还有可能被汇总为严格通过 |
| 历史查询与兑现 | **存在可复现逻辑缺陷** | 重复请求返回空结果；缺行情/缺 K 线的结算记录被永久排除在待结算列表之外 |
| 历史评估 | **不同预测模式可能混算** | Outcome 没保存预测模式，评估函数的 `mode` 参数没有真正生效 |
| CI | 通过 | 旧模块 ML 集成测试通过，但不能证明多周期模型具有预测优势或生产数据准确 |

**建议：先暂停把多周期页面当作正式预测依据。优先修复 P1-01 至 P1-07，再做 UI 重构和预测模型升级。**

## 2. 审查范围与限制

### 已检查

- `app/prediction/multi_horizon.py`
- `app/prediction/trading_calendar.py`
- `app/prediction/multi_horizon_api.py`
- `app/prediction/mh_repository.py`
- `app/prediction/data_adapter.py`
- `app/prediction/api.py`
- `app/prediction/horizons.py`
- `web/templates/prediction.html`
- `web/static/js/prediction.js`
- `docs/MULTI_HORIZON_IMPLEMENTATION_REPORT.md`
- `docs/MULTI_HORIZON_TEST_REPORT.md`
- `docs/MULTI_HORIZON_ARCHITECTURE.md`
- `docs/POINT_IN_TIME_DATA_POLICY.md`
- `.github/workflows/ci.yml`
- 最新 commit 的变更摘要和 GitHub Actions 日志

### 预览链接限制

本次执行环境无法解析并连接用户提供的 `hwtunnel.com` 预览域名，因此**没有实际取得浏览器截图，也没有完成真实浏览器操作测试**。UI 体验评价基于当前提交的 HTML/JS 源码审查，不把静态代码检查冒充为视觉验收。后续应在可访问的浏览器环境进行桌面和窄屏检查。

### 未做的事情

本次没有在用户本地环境重新部署服务，也没有在本地重新拉取项目运行行情供应商的线上实盘请求。测试情况以 GitHub Actions 实际日志和仓库代码为依据。

---

## 3. P1：必须优先修复的问题

## P1-01：AKShare 交易日历接口调用名称已过期，实际会退化为“周一至周五”日历

**涉及文件：** `app/prediction/trading_calendar.py`  
**相关函数：** `_fetch_akshare_days()`、`_ensure_loaded()`、`_fallback_weekday_days()`

### 代码问题

当前实现调用：

```python
import akshare as ak
df = ak.tool_trade_date_hist_sina()
```

但 AKShare 更新日志已经记录该接口改名为 `calendar_trade_date_hist_sina`，旧名称不再保留。当前 CI 的 ML Integration job 安装的是 AKShare `1.20.78`，而该版本已晚于接口改名版本。由于 `_fetch_akshare_days()` 捕获所有异常并返回空列表，实际运行会静默进入 `_fallback_weekday_days()`，即只按周一至周五生成日期。

这意味着春节、国庆、清明等交易所休市日会被误认为交易日，T+N 目标日可能错误。更严重的是，当前预测结果没有把 `fallback_weekday` 作为严格模式的阻断条件，错误日历可能仍被标记为严格历史模拟。

### 影响

- T+1/T+2/T+3/T+5/T+10/T+20 的目标日期可能整体错位。
- 预测兑现可能等待错误日期，或在错误日期结算。
- 历史标签的可用日期可能被错误计算。
- `is_strict_backtest=True` 可能掩盖日历不准确的问题。

### 解决方案

1. 优先调用当前 AKShare 正式名称 `calendar_trade_date_hist_sina()`。
2. 为兼容旧版本，可按明确优先级尝试新旧名称；不要使用宽泛异常后悄悄吞掉。
3. 在加载后验证日历：日期唯一、升序、覆盖历史预测基准日，并且至少覆盖 `base_date` 后最长启用周期的目标日期。
4. 保存 `calendar_source`、`calendar_version`、`calendar_asof` 和 `calendar_coverage_end` 到每次预测快照。
5. 如果只能使用 `fallback_weekday`，可允许用户选择“近似日期分析”，但必须将 `is_strict_backtest=False`，并在结果顶部明确警告；不允许静默当成准确交易日历。
6. 增加真实节假日回归测试，例如春节前后、国庆前后、清明假期，以及目标日历覆盖不足的情况。

**验收：** CI 所用 AKShare 版本必须实际执行官方日历接口；测试确认节假日不会被计为交易日；日历降级时严格模式必须失败或降级标记。

参考：AKShare 更新日志中的接口更名记录： https://github.com/akfamily/akshare/blob/main/docs/changelog.md#L518-L527 。本仓库 CI 安装版本和运行记录见 https://github.com/PengYanBen/quant/actions/runs/49509103908 。

## P1-02：前向标签按股票 K 线行数计算，与交易所 T+N 目标日期不是同一个定义

**涉及文件：** `app/prediction/multi_horizon.py`  
**相关函数：** `_forward_samples()`、`compute_horizon_prediction()`、`settle_pending()`

### 代码问题

`_forward_samples()` 使用：

```python
tc = close[i + N]
hi = np.nanmax(high[i + 1:i + N + 1])
lo = np.nanmin(low[i + 1:i + N + 1])
```

即把个股 DataFrame 的第 N 根后续 K 线当成 T+N。与此同时，`compute_horizon_prediction()` 的 `target_date` 是通过 `tcal.next_trading_day(base_date, N)` 得到的交易所日历日期。

这两种方式在股票每天都有 K 线时通常一致，但遇到停牌、个股数据缺行、上市初期数据缺失、行情源缺失某日 K 线时就会不一致。个股停牌日仍然是交易所交易日，但股票没有该日 K 线；按行数偏移会把标签延长到更晚日期。兑现逻辑又要求 `target_date` 必须在个股日期列表中，导致模型训练标签与实际兑现口径不一致。

### 影响

同样标记为 T+5 的历史样本，真实持有期可能不是 5 个交易日；不同股票的 T+N 标签可能具有不同实际期限。概率、收益率分布、风险区间和预测误差会被混合统计，影响数据准确性。

### 解决方案

1. 以交易所交易日历产生每个样本的目标日期，而不是仅用 `i + N`。
2. 对每个历史基准日 `sample_base_date` 计算 `target_date = calendar.next_trading_day(sample_base_date, N)`。
3. 使用目标日期与个股 K 线按日期 join，明确缺失目标日 K 线的规则：
   - 方案一：缺失目标日收盘价则该样本标记 `unavailable_due_to_suspension`，不进入该周期标签训练；
   - 方案二：定义延期兑现规则，例如取目标日之后首个可交易收盘价，同时记录 `actual_target_date` 和实际持有交易日数。
4. 必须统一“预测目标日”“标签成熟日”“兑现日”三者定义。
5. 对停牌日、目标日无 K 线、目标日前后缺行、长期停牌增加测试。

**验收：** 构造某股票在 T+2 中间停牌两天的数据，验证模型不能把第 N 根个股 K 线错误地当成交易所 T+N。

## P1-03：所谓“上涨概率”和“置信度”并不是当前状态的预测概率

**涉及文件：** `app/prediction/multi_horizon.py`  
**相关代码：** `compute_horizon_prediction()`、`_confidence()`

### 代码问题

当前多周期引擎没有按当前市场状态训练预测模型，而是：

- `expected_return` 直接取历史前向收益率分布的 P50；
- `prob_up` 取历史样本中收益率超过 `flat_threshold` 的比例；
- `prob_down` 取历史样本中收益率低于负阈值的比例；
- `confidence_score` 由样本数量和 P10-P90 区间宽度启发式计算。

因此 `prob_up` 实际含义是“该股票历史 N 日样本的无条件上涨频率”，不是“结合今天的价格趋势、波动率、资金/市场状态得到的条件上涨概率”。`confidence_score` 也不是经历史样本校准过的预测置信度。

例如，一只股票过去两年上涨频率为 60%，当前却处于明显下跌趋势，现有逻辑仍可能显示 60% 的上涨概率，因为当前状态并没有进入概率计算。

### 影响

用户容易把历史统计频率误认为模型对当前行情的预测概率；置信度分数也容易被误解为模型正确概率。当前页面呈现的数字看似精确，但它们并不具备用户通常理解的预测含义。

### 解决方案

**短期（先如实呈现）：**

1. 将模型命名调整为 `historical_return_baseline` 或 `unconditional_empirical_baseline`。
2. 前端将“上涨概率”改为“历史样本上涨频率”，并显示样本数、样本起止日期和统计口径。
3. 将“置信度”改为“统计稳定度（启发式）”，或暂时隐藏该字段。
4. 将 `expected_return` 标注为“历史样本收益率中位数基线”，不要直接标作模型预测收益。
5. UI 中明确提示：此结果是历史基线，不包含当前趋势、市场状态或资金面条件。

**中期（实现真正的条件预测）：**

1. 建立以预测基准日为时点的特征向量：收益动量、波动率、成交量/成交额变化、均线结构、市场指数状态、行业相对强弱等。
2. 分周期训练分类/回归模型，至少建立基线模型、LightGBM/XGBoost 候选模型和独立测试基准。
3. 采用严格 walk-forward 生成完全样本外预测，训练/验证/校准/测试按时间切分，并对重叠标签窗口 purge/embargo。
4. 概率校准后再输出 `prob_up/down/flat`，用 Brier Score、Log Loss、Reliability Curve 检查概率质量。
5. 对每个周期分别与简单基准比较，只有在样本外稳定优于基准时才启用为主模型。

**验收：** 页面明确区分历史频率和模型预测概率；模型概率必须具备独立样本外验证结果，不能由全量历史比例直接冒充。

## P1-04：严格历史模拟的总状态判断可能错误地显示“通过 PIT 校验”

**涉及文件：** `app/prediction/multi_horizon.py`  
**相关代码：** `compute_horizon_prediction()`、`run_multi_horizon()`

### 代码问题一：单周期标记没有完成全部数据门禁

`compute_horizon_prediction()` 初始化时直接设置：

```python
"is_strict_backtest": bool(mode == MODE_B)
```

它没有同时检查 `tcal.calendar_source()` 是否为权威交易日历，也没有检查日历覆盖范围。当前日历函数失败时会落入 `fallback_weekday`，但严格标记仍可能为 True。

另外 `data_vintage_status` 与行情来源、复权元数据有关，但并没有把日历质量纳入最终严格判定。

### 代码问题二：汇总使用 `all()`，空集合会得到 True

```python
all_strict = all(
    h.get("is_strict_backtest")
    for entry in results
    for h in entry.get("horizons", {}).values()
    if h.get("model_status") in ("ok", "insufficient_training_data")
)
```

如果所有股票都因为数据加载失败而没有任何周期结果，或所有周期均为 `model_status="error"`，生成器可能为空，Python 的 `all(empty)` 会返回 True。这样模式 B 可能在没有有效预测结果时仍返回总体验证通过。

此外，`insufficient_training_data` 本身在单周期分支中已经把 `is_strict_backtest` 改为 False；但汇总又把它当作需要参加 `all()` 的状态，这种状态设计也不一致。

### 影响

页面可能显示“严格历史模拟（通过 PIT 校验）”，但实际没有预测结果，或者日历使用了工作日近似。严格标记会失去可信度。

### 解决方案

1. 把严格资格判定抽成单独函数 `validate_pit_eligibility()`，统一检查：
   - 模式确实为 B；
   - 所有纳入计算的数据/标签截止日期不晚于基准日期；
   - 标签已成熟；
   - 行情来源与复权口径通过硬门禁；
   - 日历为权威来源且覆盖所需日期；
   - 当前使用的特征全部具备 PIT 能力；
   - 不存在回退、未来快照或不明数据来源。
2. 只有至少存在一个有效周期结果，并且每个展示结果都通过严格门禁，才允许总体 `is_strict_backtest=True`。
3. `insufficient_training_data`、`error`、`unavailable` 必须是不同状态，不得把“没有可验证结果”作为严格通过。
4. 返回 `strict_eligibility_reasons[]`，逐条显示未通过原因。
5. 增加所有股票数据失败、所有周期 error、日历 fallback、日历过期、复权未知等测试。

**验收：** 空结果永远不能返回 `is_strict_backtest=True`；fallback 日历不能通过严格 PIT。

## P1-05：重复执行同一预测任务时，后端命中幂等分支却返回空结果

**涉及文件：** `app/prediction/multi_horizon.py`、`app/prediction/mh_repository.py`、`web/static/js/prediction.js`

### 代码问题

`run_multi_horizon()` 在发现同一个 `run_key` 已完成时：

```python
preds = mh_repository.list_mh_predictions(page=1, page_size=500)
return {
    "run_id": existing["run_id"],
    "reused": True,
    "mode": mode,
    "base_date": base_date,
    "horizons": hid_list,
    "results": [],
    "note": "reused_completed_run"
}
```

虽然读取了 `preds`，但并没有使用它来构建 `results`，直接返回空数组。前端 `mhRender()` 收到空数组后显示“无结果”。因此用户再次点击相同日期、股票和周期，反而看不到上一次已经生成的预测结果。

### 解决方案

1. Repository 增加 `get_predictions_by_run_id(run_id)`，按 run_id 读取本次任务全部预测快照。
2. 幂等分支读取对应 run_id 的完整结果，并重建首次调用的响应结构，不能返回 `results: []`。
3. run key 应使用**解析后的实际基准日期**，不能只使用用户传入的 `base_date=None`。
4. 任务重复执行时必须区分“复用已有结果”和“重新计算”，UI 显示复用状态和快照创建时间。
5. 并发相同请求应使用原子 claim/唯一键冲突处理，不要采用先查后写的非原子流程。
6. 为首次请求、第二次完全相同请求、默认日期跨日后请求增加 API 集成测试。

**验收：** 相同请求连续执行两次，第二次返回与第一次一致的结果行，不显示“无结果”。

## P1-06：缺行情/缺 K 线的兑现记录被永久排除，且结算忽略数据质量失败标记

**涉及文件：** `app/prediction/multi_horizon.py`、`app/prediction/mh_repository.py`

### 代码问题一：缺失记录被当作终态

`settle_pending()` 在数据没有返回或目标日没有 K 线时，会写入 `outcome_status="no_data"` 或 `"missing_bar"`。

但 `list_pending_predictions()` 使用：

```sql
LEFT JOIN mh_outcomes o ON p.prediction_id=o.prediction_id
WHERE o.prediction_id IS NULL
```

只要写入任何 outcome 记录，该预测就不会再进入待结算列表。因此一次临时数据源故障、行情延迟或目标日 K 线暂缺，会让这个预测永远无法再次结算。

### 代码问题二：结算没有检查 DataQuality.ok

结算只检查 `df is None or len(df) == 0`，没有验证 `dq.ok`。即使 `data_adapter.load_history()` 已经返回 `dq.ok=False`（例如行情来源、复权、OHLC 或新鲜度异常），结算逻辑仍可能继续使用该 DataFrame 计算实际收益并写入 settled。

### 解决方案

1. 区分终态和可重试状态：
   - 终态：`settled`、明确的 `delisted_final`、用户取消等；
   - 可重试：`pending_data`、`retryable_no_data`、`retryable_missing_bar`、`source_unavailable`。
2. 待结算 SQL 应只排除终态，不应排除所有 outcome 记录。
3. 可以把结算尝试日志与最终兑现结果分表；不要用同一行把临时错误当作最终兑现。
4. 结算前必须检查 `dq.ok`、行情来源、复权口径和数据截止时间。
5. 必须检查目标交易日已经收盘且当日行情完整，不能仅以 `target_date <= today` 判断可兑现。
6. 对停牌、退市、长期无行情定义明确状态和人工复核流程。
7. 增加“第一次行情缺失、第二次恢复后成功兑现”的重试测试。

**验收：** 临时数据故障不会永久丢失兑现机会；不合格行情不能写入 `settled`。

## P1-07：历史评估接口无法区分模式 A 与模式 B，可能将两种结果混合统计

**涉及文件：** `app/prediction/multi_horizon.py`、`app/prediction/mh_repository.py`、`app/prediction/multi_horizon_api.py`

### 代码问题

`evaluate_multi_horizon(horizon=None, mode=None, ...)` 虽然定义了 `mode` 参数，但函数内部没有使用它。API 层 `evaluation()` 也没有接收或传递 `mode`。

`mh_outcomes` 表没有保存 `prediction_mode`，评估时只能按周期和日期查询所有已结算记录。因此模式 A（当前模型回看）和模式 B（严格历史模拟）的结果可能被混合，导致严格回测统计不再纯净。

另外，`brier_direction` 被固定为 `None`。实施报告也说明概率没有保存到兑现记录，因此目前无法检验前端显示的上涨概率是否可靠。

### 解决方案

1. `mh_outcomes` 保存 `prediction_mode`、`is_strict_backtest`、`model_name/model_version`、预测概率和区间版本。
2. 或者在评估时通过 `prediction_id` JOIN `mh_predictions`，从预测快照获取模式和概率；必须避免数据丢失。
3. `/evaluation/multi-horizon` 支持 `mode`、`model_version`、`symbol` 等过滤，并把模式作为强制分组维度。
4. 严格模式评估必须排除模式 A 和 PIT 资格未通过的样本。
5. 保存 `prob_up/prob_down/prob_flat`，计算多分类 Brier、Log Loss、可靠性分箱和校准曲线。
6. 将方向准确率、横盘识别、毛收益率、扣除交易成本后的策略收益分开统计。

**验收：** 单独查询模式 B 时，结果集合中不得出现模式 A；Brier 指标必须来自已保存的样本外预测概率。

---

## 4. P2：重要优化问题

## P2-01：前端信息层级和流程较弱，用户需要理解两个独立预测入口

**涉及文件：** `web/templates/prediction.html`、`web/static/js/prediction.js`

当前页面保留旧版 T+1「输入股票—开始预测」流程，同时新增一张独立的“多周期预测”卡片，用户需要重复输入股票代码，也要在两套结果之间切换。页面标题仍是“T+1 次日价格概率预测”，多周期入口只是后置卡片；各个设置项横向平铺，缺少清晰的步骤和数据质量上下文。

### 优化建议

将预测页重新组织为统一工作流：

1. **预测范围**：股票池 / 自选股 / 单只股票；股票输入只保留一个。
2. **预测时点**：默认最近一个已完成交易日，支持选择历史交易日；显示行情可用范围、数据截止时间、日历状态。
3. **预测模式**：模式 A 与模式 B 分开解释；严格模式显示 PIT 资格和限制，不只显示一个下拉框。
4. **预测周期**：T+1/T+2/T+3/T+5/T+10/T+20，默认选中 T+1/T+3/T+5；增加快捷选择和全选/清空。
5. **执行摘要**：显示已成功股票数、失败股票数、各周期有效样本情况、执行时间。
6. **结果视图**：默认卡片/矩阵展示，点开单只股票再看细节；窄屏改为卡片，不让 11 列大表横向挤压。
7. **历史追踪**：同一页提供“预测记录 / 实际兑现 / 周期评估”标签页，而不是只增加一个手动“结算已到期”按钮。

建议明确显示数据源、复权方式、交易日历来源、训练/统计截止日期、样本数、模型版本和降级原因。缺失信息时要显示“未知”，不能省略后让用户误以为正常。

## P2-02：前端预测周期写死，与“新增周期只需改配置”的架构文档不一致

**涉及文件：** `web/static/js/prediction.js`

`MH_ALL` 和 `MH_DEFAULT` 在 JS 中写死六个周期。新增 T+60 时，除了修改后端 `horizons.py`，仍需要修改前端 JS。这与架构文档中“前端从接口读取可选周期”的说明不一致。

**解决方案：** 页面初始化时调用 `GET /api/prediction/horizons`，按服务端配置动态生成周期选择器，并使用接口返回的 `default_visible` 作为默认选中项。增加 API 驱动的周期配置测试。

## P2-03：默认日期使用 UTC ISO 字符串，且没有使用 available-dates API

**涉及文件：** `web/static/js/prediction.js`、`app/prediction/multi_horizon_api.py`

当前日期默认值使用：

```javascript
new Date().toISOString().slice(0, 10)
```

`toISOString()` 使用 UTC 日期，在新加坡/中国时区本地凌晨时段可能显示前一天。另一方面，页面没有调用 `/available-dates` 来设置可用日期范围、最新有效日期和缺失日期；用户选择今天（周末/休市日）可能直接触发后端“日期不在该股可用交易日范围”错误。

**解决方案：** 使用本地年月日构造日期字符串；初始化时调用 `/available-dates`，显示真实可用范围；默认值应明确为“最近已完成交易日”，同时保留用户选择今天的入口并解释实际使用日期。后端应校验真实日期（不只是正则格式）并返回 400，而不是让无效日期产生 500。

## P2-04：Conformal 校准的覆盖率指标不是独立样本外验证

**涉及文件：** `app/prediction/multi_horizon.py`、`_conformal_interval()`

代码把历史样本按时间切为前 70% 和后 30%，用后 30% 计算 `qhat`，随后又在同一后 30% 上计算 `holdout_coverage`。这个覆盖率是校准集内部的拟合诊断，不是独立样本外覆盖率。

此外，T+5/T+10/T+20 的相邻前向窗口相互重叠，样本并非独立。仅随机/连续切片不足以证明 80% 覆盖可靠。

**解决方案：** 将 calibration window 与 final test window 完全分离；按 horizon 做 purge/embargo，或至少使用不重叠的预测起点进行校准评估；覆盖率应在真正未参与 qhat 估计的测试窗口上统计。页面将 `calibration_applied` 和 `calibration_validated_oos` 区分，不能把“应用了区间扩张”直接解释为“已经验证达到 80% 覆盖”。

## P2-05：多周期预测同步串行执行，股票数和周期数增加后容易卡住页面

**涉及文件：** `app/prediction/multi_horizon.py`、`app/prediction/multi_horizon_api.py`

`run_multi_horizon()` 按股票、再按周期顺序执行，同步等待数据加载、统计计算和 SQLite 写入。没有复用现有预测任务队列，也没有进度查询接口。股票池较大时会造成请求耗时增加，并且用户无法知道卡在数据下载还是某个预测周期。

**解决方案：** 使用现有 `service._enqueue` 或等效后台任务机制；每个 run 保存任务状态、百分比进度、已完成股票数、已完成周期数、失败数和耗时；请求返回 `run_id/task_id`，前端轮询或 SSE 更新状态。按股票下载行情一次后复用数据，避免每个周期重复加载。

## P2-06：历史快照唯一约束不包含数据/算法版本，修正后也无法为相同日期生成新版本

**涉及文件：** `app/prediction/mh_repository.py`

`mh_predictions` 唯一约束为：

```sql
UNIQUE(symbol, base_date, horizon, prediction_mode)
```

由于采用 `INSERT OR IGNORE`，即使行情源修订历史数据、特征或算法升级，同一个股票、同一天、同周期、同模式也无法保存新版结果。虽然旧快照不可覆盖是正确方向，但应采用版本化快照，而不是阻止所有新版本。

**解决方案：** 唯一键增加 `model_version/algorithm_fingerprint/data_fingerprint/run_revision`；旧版本保留，新版本形成新快照；查询默认展示最新有效版本，同时可以追溯历史版本。

## P2-07：实现报告中的基准 commit 和 CI 说明过时

**涉及文件：** `docs/MULTI_HORIZON_IMPLEMENTATION_REPORT.md`、`docs/MULTI_HORIZON_TEST_REPORT.md`

实现报告的“基准 commit”仍写 `e3f021...`，而本次实际代码基准为 `993bd8...`。报告描述的测试环境“未安装 lightgbm/xgboost”是开发环境状况，但本次 GitHub Actions 的 `ml-integration` job 已安装 LightGBM/XGBoost 等依赖，实际自检 `PASS=81 / FAIL=0 / SKIP=0`，并通过完整 pytest。

**解决方案：** 将“本地环境状态”“CI 状态”“多周期引擎能力范围”分开记录。报告必须写入当前最终 commit 和实际 CI run 链接，不要让文档陈旧信息与 CI 事实冲突。

---

## 5. 当前算法能力边界：需要避免把“有数字”误认为“预测有效”

当前多周期模块输出的是**单只股票历史前向收益率的经验分布基线**。它有研究价值，可作为 benchmark，但尚不能说明当前行情下该股票未来上涨概率是多少。

### 当前结果字段应这样解释

| 当前字段 | 当前真正含义 | 建议 UI 名称 |
|---|---|---|
| `expected_return` | 历史样本 N 日收益率中位数 | 历史基线收益率 P50 |
| `prob_up` | 历史样本中超过横盘阈值的比例 | 历史样本上涨频率 |
| `prob_down` | 历史样本中低于负横盘阈值的比例 | 历史样本下跌频率 |
| `prob_flat` | 历史样本落在横盘阈值内的比例 | 历史样本横盘频率 |
| `confidence_score` | 样本数量和区间宽度的启发式组合 | 统计稳定度（启发式） |
| `ret_lower/ret_upper` | 历史收益分位数经当前 split 规则调整 | 历史收益区间（校准状态另列） |
| `expected_mfe/expected_mae` | 历史 N 日窗口最大有利/不利变动均值 | 历史窗口 MFE/MAE 基线 |

当前代码没有把当前趋势、波动率状态、市场指数、行业状态等输入用于该多周期分布计算，所以不能把这些数值称为“当前状态条件概率”。

### 推荐的模型升级路径

1. 保留当前统计引擎，作为所有周期共同的基准模型。
2. 构建当前状态特征：动量、均线/趋势结构、ATR/波动率、量价、市场宽度、指数趋势、行业相对强弱、市场 regime 等。
3. 每个 horizon 独立生成目标标签和样本外预测。
4. 先比较简单基准、逻辑回归/线性模型、LightGBM、XGBoost，再决定是否引入复杂模型；不能为了“模型多”而堆叠模型。
5. 采用 expanding/rolling walk-forward，测试窗口严格晚于训练与校准窗口。
6. 方向概率用 Brier/Log Loss/可靠性曲线评估；收益率用 MAE/RMSE/方向分桶/区间覆盖率评估。
7. 交易层增加佣金、印花税、滑点、涨跌停无法成交、T+1 卖出限制等约束，再单独计算可交易策略净收益。预测方向准确率不能替代净收益。

---

## 6. CI 与测试核实

最新 GitHub Actions Run：

https://github.com/PengYanBen/quant/actions/runs/49509103908

| Job | 状态 | 实际结果 |
|---|---|---|
| `core-syntax-and-selftest` | Success | 语法与 JS 检查通过；核心自检 `PASS=66 / FAIL=0 / SKIP=8`（可选 ML 依赖在此 job 未安装，SKIP 是显式的） |
| `core-pytest` | Success | `71 passed` |
| `ml-integration` | Success | 安装 LightGBM 4.7.0、XGBoost 3.4.1 等；自检 `PASS=81 / FAIL=0 / SKIP=0`；完整 `71 passed` |

### CI 通过的意义

- 现有多周期单元测试、API TestClient 测试和原有模型测试均通过。
- 既有 ML 模块在完整依赖环境中有执行，不再是 8 个 SKIP 的状态。
- Python/JavaScript 语法检查通过。

### CI 未证明的事项

- 没有验证 AKShare 交易日历函数名是否正确，因为多周期测试使用 `_weekday_calendar()` 注入测试日历。
- 没有验证真实 A 股节假日目标日期。
- 没有验证个股停牌/缺失 K 线导致的标签期限错位。
- 没有验证重复请求后能否正确返回历史结果。
- 没有验证缺失行情后自动重试兑现。
- 没有验证模式 A/B 的评估统计隔离。
- 没有证明多周期预测比历史基准更准确，也没有真实市场 walk-forward 结果。
- 没有浏览器自动化或截图回归来验证 UI 的桌面/手机体验。

**结论：CI 绿灯是必要条件，但不能作为本轮预测准确性的证明。**

---

## 7. 推荐整改顺序与验收清单

> 状态（2026-12-15 第二轮整改后）：第一、二批（P1-01~07、P2-04）与 P2-02/03/06/07 已于首轮整改完成；**P2-05 多周期后台任务化 + 进度** 于第二轮完成（见 `code-review-remediation-report-multihorizon.md` §5）。仍未完成：P2-01 前端整体工作流重构、真实条件预测模型（P1-03 中期）、浏览器桌面/窄屏截图自动化。

### 第一批：先确保日期和标签是真的

- [x] P1-01 修复 AKShare 交易日历 API 名称；验证权威日历与日期覆盖。
- [x] P1-02 让历史标签严格按交易所日期 join，不再以个股行数代表 T+N。
- [x] P1-04 严格 PIT 判定加入日历、数据质量门禁；空结果不能通过。

### 第二批：确保历史结果和评估不骗人

- [x] P1-03 明确历史频率与模型概率的差别；修正置信度命名。
- [x] P1-05 重复请求返回既有 run 的完整结果。
- [x] P1-06 修复缺行情/缺 K 线可重试结算，校验 DataQuality。
- [x] P1-07 兑现与评估按模式隔离，保存概率和模型版本。
- [x] P2-04 独立样本外验证 Conformal 区间覆盖率。

### 第三批：改善用户体验及可维护性

- [ ] P2-01 合并新旧预测入口，统一工作流和结果视图。
- [x] P2-02 前端周期配置改为由 API 驱动。
- [x] P2-03 使用交易日可用范围和本地日期初始化。
- [x] P2-05 多周期任务改为后台执行并显示进度。（第二轮：后台任务 `/multi-horizon/task` + 进度轮询 + 前端状态显示，已完成）
- [x] P2-06 预测快照支持数据/算法版本。
- [x] P2-07 更新实施报告和测试文档。
- [ ] 增加桌面及窄屏浏览器截图/交互测试。

---

## 8. 给 Codex/Agent 的整改要求

本报告建议作为下一轮开发任务的唯一整改清单。执行时应遵守：

1. 先读取本报告及本次审查基准 commit，不要只按文件名猜测。
2. 优先完成所有 P1，不要先做 UI 装饰或增加模型数量。
3. 为 P1-01 至 P1-07 每项新增能够复现旧问题的失败测试，再实现修复。
4. 使用真实交易日历版本、合成停牌数据、重复请求、缺行情重试和 A/B 模式混合数据验证行为。
5. 严格 PIT 的任何限制都必须在 API 和 UI 中可见；不能以文档免责代替运行时门禁。
6. 不能删除旧测试、不能弱化断言、不能使用 `|| true` 或静默异常让 CI 通过。
7. 完成后运行 core CI、ML Integration CI、全量 pytest、JS 检查和浏览器交互测试。
8. 更新实现报告，提交 GitHub，并附上 commit SHA、CI run 和实际测试结果。

## 9. 最终判断

本次开发把多周期预测的框架搭起来了，但目前不宜直接把结果作为交易决策依据。最需要先解决的是：**交易日历接口失效导致的节假日误判、个股停牌时前向标签与真实 T+N 错位、严格 PIT 标记不充分、无条件历史频率被展示为上涨概率、历史兑现与评估无法正确隔离**。

整改完成后，再进行页面整体重构和真正的多周期条件预测模型开发。这样比继续叠加指标或算法更能提高系统可信度。
