# HISTORICAL_PREDICTION_MODES · 两种历史预测模式

系统同时支持两种性质截然不同的历史预测模式，接口通过 `prediction_mode` 区分：

## 模式 A：当前模型回看（`current_model_replay`）

- **用途**：用「当前」可用的经验分布/模型，对用户选择的历史日期做情景回看。
- **处理**：预测输入（base 行的价格）截断到基准日；但**所用经验分布来自「当前」全量已成熟样本（可能包含基准日之后的数据）**。
- **本质**：分布/模型参数可能已含未来信息 → **不是严格历史回测**。
- **标记**：`is_strict_backtest = False`，`future_leakage_guard = "current_model_distribution_includes_post_base_data(非严格)"`。
- **前端**：醒目标注「非严格历史回测，不代表当时真实可获得的预测结果」。

## 模式 B：严格历史模拟（`strict_point_in_time`）

- **用途**：模拟系统在历史某日真实运行时能拿到的数据与模型。
- **处理**：
  - 只用 `target_date(i) <= base_date` 的**已成熟**样本（`label_available_date` 约束）；
  - 特征与数据严格截断到 `base_date`；
  - 训练/统计截止日 `training_cutoff_date` 不超过基准日；`feature_cutoff_date = base_date`。
- **标记**：仅当「数据时点 + 成熟度 + 价格类（qfq）」全部满足时 `is_strict_backtest = True`；否则如实 `False` 并给原因。
- **数据时点限制**：价格类（前复权日线）满足 PIT；基本面/新闻/ST 历史等无 PIT 版本，故严格模式**仅对价格类模型成立**（`data_vintage_status = price_only_qfq`）。

## 标签成熟度（关键）

对周期 N、样本基准行 i：`label_return = close[i+N]/close[i]-1`，其标签在 `target_date(i)=next_trading_day(date[i],N)` 收盘后才可用。**只有 `target_date(i) <= base_date` 的样本可进入模式 B 在该基准日的训练/统计**。不同周期独立计算成熟度（N 越大越晚成熟，可用样本越少）。样本不足 → `model_status = insufficient_training_data`（返回样本数/下限，不伪造高置信度）。

## 为什么「当前模型回看」不能当作严格历史回测

因为当前模型的参数/经验分布是用截至「今天」的数据估计的，可能已经「看到」了用户所选历史基准日之后的价格走势。把它套回历史日期，得到的是「用今天的知识回看昨天」，会系统性高估当时真实可获得的预测能力。**只有模式 B（训练只用基准日之前已成熟样本）才可作为严格回测与模型评估依据。**

## 防未来泄漏（两道）

1. **样本成熟度**：模式 B 只用 `target_date <= base_date` 的样本。
2. **输入截断**：base 行之后的行情不参与特征/统计。

并有专项回归测试：在基准日之后**追加行情**不改变模式 B 在该基准日的输出（见 `tests/test_multi_horizon.py::test_no_future_leakage_appending_rows`）；模式 A 则会随未来数据变化（符合其非严格定义）。

## 相关操作入口（2026-12-28）

- 命令行历史 OOS、MAE 分位、交易成本与共用现金组合回放：见 [历史 OOS 回测与历史数据预测指南](./historical_oos/README.md)。
- 直接读取回放导出的 `qfq.csv` 做离线预测：`scripts/predict_from_history.py --csv <qfq.csv> --code <代码> --as-of <YYYY-MM-DD> --horizon <N>`。
- 本文所述的 `strict_point_in_time` 是网页/API 的多周期历史预测模式；命令行回放使用独立证据轨道 `HISTORICAL_REPLAY_OOS`，两者都不会把研究结果自动变成生产 OOS 资格。
