# Stage2 · 代码审查整改报告（进度 / 遇到的问题 / 解决方案）

> 对应审查报告：[`quant_code_review_2026-12-14.md`](./quant_code_review_2026-12-14.md)
> 整改批次：审查报告“第一批 P1 + 部分 P2”
> 日期：2026-12-14　　分支：main

## 一、背景与范围

代码审查报告将当前预测模块定位为“可运行的预测原型”，建议**先完成 P1（数据可信 / 约束正确 / 回测可信）再扩大模型**。本次整改严格按此顺序执行，**不新增算法**，聚焦把预测从“能跑”推进到“结果可信”，并顺带完成若干与正确性强耦合的 P2 工程项。

- 整改目标：数据质量门禁、数据来源/复权/新鲜度可信、涨跌停规则统一、概率与区间同源、分位单调、回测透明化、区间文案如实、对比裁定去偏。
- 不改动范围：主系统 11 种选股策略、策略回测、模拟交易、行情抓取与指标计算均不改；预测模块默认关闭时对主系统零影响（已回归验证）。

## 二、进度总览

| 项 | 状态 |
|---|---|
| P1-01 数据硬校验（坏数据拒绝） | ✅ 完成 |
| P1-02 来源/复权/新鲜度元数据 | ✅ 完成 |
| P1-03 涨跌停规则统一约束所有模型 | ✅ 完成 |
| P1-04 Monte Carlo 概率与受约束样本同源 | ✅ 完成 |
| P1-05 ML 分位单调性检查/修正 | ✅ 完成 |
| P1-06 Walk-Forward 失败透明化 + 有效样本 | ✅ 完成 |
| P1-07 “80%区间”→“名义 P10–P90”文案 | ✅ 完成 |
| P1-08 对比裁定去偏（预指定参照 + NMAE） | ✅ 完成 |
| P2-01 显式 primary_model 标注 | ✅ 完成 |
| P2-04 受限任务线程池 + 重启恢复 | ✅ 完成 |
| P2-06 actuals 持久化（幂等 upsert） | ✅ 完成 |
| P2-07 API 参数校验（代码/天数/limit） | ✅ 完成 |
| P2-08 自检拆核心/可选 + P1 回归用例 | ✅ 完成 |
| P2-02 融合改分布/CDF 混合 | ⏳ 后续（当前为分位点加权，已如实标注） |
| P2-03 HMM 状态语义映射 + 次日状态概率 | ⏳ 后续（当前仅隐状态编号） |
| P2-05 训练/推理分离 + 模型产物持久化 | ⏳ 后续（/models/train 仍 501） |
| P2-09 预测写接口鉴权/限流 | ⏳ 后续（默认本机使用） |
| P3 日志/索引清理/模型注册表/分支保护 | ⏳ 后续 |

## 三、遇到的问题与解决方案

| # | 问题现象 | 根因 | 解决方案 | 状态 |
|---|---|---|---|---|
| 1 | 坏 OHLC / 非正价 / NaN / Inf / 负量额仍被当成“可用”进入模型 | `issues` 只记录不生效，`strict` 形同虚设，OHLC 关系错误只进 warnings | `data_adapter` 区分 issues(致命)/warnings；任一致命即 `ok=False` 拒绝，不自动“修复”价格关系 | ✅ 已解决 |
| 2 | 新浪回退的**未复权**行情被标成“东财 qfq”；缓存陈旧无人察觉 | `services.get_kline` 不返回来源；适配器硬编码 source/adjust | `em_client.kline` 写 `df.attrs(source/adjust/is_fallback/data_asof)`；`cache` 持久化 meta；`services.get_kline` 透传+`cache_age`；适配器据此拒绝非 qfq / 陈旧 | ✅ 已解决 |
| 3 | 涨跌停只对统计模型截断，ML/融合越界；规则仅按代码前缀 | 无统一约束层；规则不含 ST/IPO | 新增 `trading_rules.py`（板块+状态，版本化 rule_id）；`_common.finalize_targets` 统一作用于**所有**模型 | ✅ 已解决 |
| 4 | Monte Carlo 的涨/跌/横概率与修正后价格区间“不同源” | 概率从原始 sims 算，区间从截断后 sims 算 | 先对每条模拟路径施加涨跌停约束，再从同一份受约束样本算分位与概率 | ✅ 已解决 |
| 5 | ML 分位模型分别训练会交叉，可能出负宽区间 | 三目标×五分位独立建模，无单调约束 | `build_price_targets` 单调重排；交叉超阈值抛 `QuantileCrossError`→模型标不可用 | ✅ 已解决 |
| 6 | 回测静默 `continue` 跳过失败日，报告天数虚高 | 循环吞异常，`test_days` 用计划长度 | walk-forward/compare 记录 planned/valid/skipped(+原因)/coverage，有效不足→`incomplete`；compare 主对比用共同成功日期 | ✅ 已解决 |
| 7 | 界面把 P10–P90 称为“80%区间”，易误解为已校准 | 共形校准未接入默认区间 | UI/API 统一改为“名义 P10–P90（未经共形校准）” | ✅ 已解决 |
| 8 | 对比报告在测试集上挑“最佳独立模型”，且跨股票直接平均人民币 MAE | 选择偏差 + 价格尺度不同 | 融合改以**预指定独立基准**对照；报告改 NMAE 跨股票口径 + “探索性小样本”标注 | ✅ 已解决 |
| 9 | 测试时 `runner.py` 报 `ImportError: cannot import name 'trading_rules' from 'app'` | 相对导入层级写错（`from ... import` 应为 `from .. import`） | 修正为 `from .. import trading_rules`（`app.prediction.trading_rules`） | ✅ 已解决 |
| 10 | 自检 `run_backtest` 报“数据陈旧”，回测用例全挂 | 新增新鲜度门禁后，自检合成数据日期停在 2020 年，被正确判为陈旧 | 自检合成数据改用“截至今天”的最近交易日；陈旧拒绝用例仍单独构造旧 `data_asof` 验证 | ✅ 已解决 |
| 11 | 可选依赖安装很慢/疑似卡住 | `xgboost` 在 arm64 依赖 `nvidia-nccl-cu12`（约 336MB） | 耐心等待后台安装完成（最终 `PRED_EXIT=0`，全部 wheel 可用） | ✅ 已解决 |
| 12 | 无法在本环境用真实行情做长窗口对比 | 沙箱无外网行情 | 用离线合成数据验证逻辑正确性（selftest）；真实对比需联网跑 `scripts/prediction_compare_report.py` | ⚠️ 环境限制（已如实说明） |

## 四、验证结果

- 依赖安装：主 `requirements.txt` 与可选 `requirements-prediction.txt` 均成功（arm64，含 TA-Lib / lightgbm / xgboost / statsmodels / arch / hmmlearn）。
- 离线自检：`python3 scripts/prediction_selftest.py` → **PASS=60 / FAIL=0 / SKIP=0**（装齐可选依赖前为 PASS=46 / FAIL=0 / SKIP=7）。
  覆盖：坏数据拒绝(T01–T05)、分位交叉(T07)、概率同源、涨跌停统一作用于所有模型、回测透明化(planned/valid)、共形、关闭时主系统不受影响、API 前缀、repository actuals、trading_rules 板块/ST/IPO、多模型/融合/compare 预指定参照。
- 全部 Python 模块 `py_compile` 通过；`web/static/js/prediction.js` `node --check` 通过。
- 主系统不受影响：`PREDICTION_ENABLED=0` 时未挂载 `/api/prediction`，`/api/analyze`、`/api/kline` 仍在。

## 五、关键改动文件

- 新增：`app/prediction/trading_rules.py`
- 修改（后端）：`app/prediction/{config,schemas,data_adapter,repository,service,api}.py`、`app/prediction/models/{_common,runner}.py`、`app/prediction/models/statistical/baseline.py`、`app/prediction/models/machine_learning/gbdt.py`、`app/prediction/models/ensemble/ensemble.py`、`app/prediction/backtest/{walk_forward,compare}.py`、`app/em_client.py`、`app/services.py`、`app/cache.py`
- 修改（前端/脚本/文档）：`web/static/js/prediction.js`、`scripts/prediction_selftest.py`、`scripts/prediction_compare_report.py`、`docs/stage2/usage.md`、`docs/stage2/comparison-report.md`、`docs/stage2/stage2.md`、`README.md`、`.env.example`

## 六、后续计划（如实）

1. **P2-03**：HMM 做状态语义映射（按条件收益/波动命名）并计算下一交易日状态概率，再评估是否作为 ML 特征/融合权重。
2. **P2-02**：融合改为“分布/CDF 混合”（让每个模型提供样本或可计算 CDF，按权重混合后再取分位），当前仅为分位点加权。
3. **P2-05**：训练与每日推理分离，训练产物落 `data/prediction_models/` 并复用，`/models/train` 落地。
4. **P2-09**：预测写接口鉴权/限流/并发配额（若部署到非本机网络）。
5. 真实数据长窗口对比：联网后跑 `scripts/prediction_compare_report.py`，用 NMAE/覆盖率/校准指标复核融合是否具备样本外优势。
6. P3：结构化日志、预测库索引与清理策略、模型注册表版本化（算法/参数/依赖版本/训练窗口/特征版本/数据快照哈希）。

> 结论：本次把“数据可信、约束正确、回测可信”三项 P1 基础打通并加了回归测试；融合/ML 是否更优仍以样本外数据裁定，不预设更优。后续再推进模型质量与工程化（第二批 P2/P3）。
