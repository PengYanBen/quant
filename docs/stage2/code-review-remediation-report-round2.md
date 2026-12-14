# 第二轮代码审查整改报告（P1 + 部分 P2）

> 依据文档：`docs/stage2/quant_code_review_2026-12-14_round2.md`
> 基准提交：`38474afc1d792fa703f7ebfec023dcd9d9b97052`（main）
> 整改日期：2026-12-14
> 整改执行：AI Agent（在主容器内对运行中的项目直接修改代码并自测；提交经 GitHub 连接器推送）

---

## 1. 结论摘要

按审查报告「第 6 节 建议整改顺序」，本轮集中修复 **三项 P1（数据/交易规则/回测一致性）** 并顺带完成 **六项低风险 P2**。
整改后预测模块离线自检 **PASS=53 / FAIL=0 / SKIP=7**（SKIP 仅因未安装可选 ML 依赖 lightgbm/xgboost/statsmodels/arch/hmmlearn）。
遗留四项架构级 P2（数学特征注入、分布混合、训练/推理分离、共形校准）已在**第三批全部完成**（见第 8 节）；装齐可选 ML 依赖后预测模块自检 **PASS=65 FAIL=0 SKIP=3**。

| 编号 | 标题 | 状态 |
|---|---|---|
| P1-01 | 新浪未复权回退行情仍可能通过 qfq 数据门禁 | ✅ 已修复 |
| P1-02 | 交易规则未接入真实 ST/IPO 状态、无历史日期规则 | ✅ 已修复（v2，含历史制度版本 + 状态适配层；逐日真实 ST 仍受数据源限制，见 3.2 限制） |
| P1-03 | Compare 回测未复用线上统一涨跌停约束 | ✅ 已修复 |
| P2-03 | 任务队列无容量上限 | ✅ 已修复（有界队列 + 去重 + 429） |
| P2-04 | 前端未把 interrupted 作为终态 | ✅ 已修复 |
| P2-05 | Compare incomplete 取 max | ✅ 已修复（逐目标 + 整体取 min） |
| P2-06 | 参照模型白名单缺失 | ✅ 已修复 |
| P2-07 | actuals 缺失败原因与三目标评价 | ✅ 已修复（records + summary + 来源校验） |
| P2-10 | 关闭预测时 `_ensure_dirs()` 有副作用 | ✅ 已修复（导入不建目录） |
| P2-01 | 数学统计模型（ARIMA/GARCH/EGARCH/HMM）因果滚动特征注入 ML | ✅ 已完成（第三批） |
| P2-02 | 分位点加权 → 样本级分布混合 | ✅ 已完成（第三批） |
| P2-08 | 训练/推理分离 + 模型版本化产物 | ✅ 已完成（第三批） |
| P2-09 | 共形区间校准接入预测流程 | ✅ 已完成（第三批） |

---

## 2. 测试与验证

- 离线自检（核心，合成数据、不依赖外网）：`PREDICTION_ENABLED=0 .venv/bin/python scripts/prediction_selftest.py`
  - 结果：**PASS=53 FAIL=0 SKIP=7**
  - 新增 P1 回归用例（全部 PASS）：
    - `P1-01 _kline_meta 保留真实复权(none,非请求qfq)`
    - `P1-01 fallback(is_fallback=True) 拒绝`
    - `P1-01 未知来源(source=unknown) 拒绝`
    - `P1-02 创业板 2019-06=10%` / `创业板 2021-06=20%` / `创业板ST=20%`
    - `P1-03 越界分位经 finalize 裁剪到涨跌停带内`
- 全量改动文件均通过 `python -m ast` 语法校验；`web/static/js/prediction.js` 通过 `node --check`。
- 说明：lightgbm/xgboost/statsmodels/arch/hmmlearn 未在本沙箱安装，故 compare 的 ML 分支自检 SKIP；P1-03 的统一裁剪逻辑通过「人造越界分位 + `_finalize_model`」回归用例直接验证，不依赖可选依赖。

---

## 3. P1 详细：问题 → 方案 → 改动 → 验证

### 3.1 P1-01 新浪未复权回退行情仍可能通过 qfq 数据门禁

**问题**：`services._kline_meta()` 用「请求参数 adjust」覆盖真实复权方式；新浪回退数据（source=sina, adjust=none, is_fallback=True）会被持久化成 `adjust=qfq`。`data_adapter` 又把 fallback/unknown 仅记为 warning、且 qfq 拒绝逻辑排除了 unknown → 未复权数据可进入预测且结果谎报 qfq。

**方案**：
1. `services._kline_meta()` 改为保存 DataFrame 真实属性：`adjust=df.attrs["adjust"]`、`source=df.attrs["source"]`、`is_fallback`；请求值单列 `requested_adjust` 仅审计。
2. `services.get_kline()` 缓存命中时不再 `meta.setdefault("adjust", 请求值)`，缺失保持 unknown，交由下游 fail-closed。
3. `data_adapter.load_history()` 严格门禁改为 fail-closed（`PREDICTION_REQUIRE_QFQ=1` 时）：来源必须在白名单 `{eastmoney}`、`adjust==qfq`、`is_fallback is False`；`source/adjust` 为 unknown/缺失一律进 `issues` 拒绝（不再仅 warning）。
4. `/api/prediction/actuals` 兑现前校验真实行情来源（东财/qfq/非回退），否则跳过并记录 `skip_reason`（见 P2-07）。

**改动文件**：`app/services.py`、`app/prediction/data_adapter.py`、`app/prediction/api.py`
**验证**：回归用例 `P1-01 *` 四项 PASS；坏数据（fallback / unknown / 非前复权 / 陈旧）均被拒绝。

### 3.2 P1-02 交易规则未接入真实 ST/IPO 状态、无历史日期规则

**问题**：`get_rule()` 虽支持 `is_st/is_ipo/trade_date`，但生产调用不传状态、`trade_date` 只被存进对象未参与规则选择 → ST/IPO 一律按普通板块、历史回测用当前静态规则。

**方案**：
1. 新增 `app/prediction/security_status.py`：给出「板块 / ST / IPO / 退市整理 / 参考价」快照，并**显式标注 known/unknown**（诚实：板块按代码可靠判定；ST 仅能由当前名称近似，历史不可考；IPO/退市/除权无权威逐日源，标 unknown，不臆造）。
2. `trading_rules.py` v2：
   - 新增 `_era_limit(board, trade_date)` 按**交易日选择历史制度版本**（创业板 2020-08-24 前 10%/后 20%；北交所 2021-11-15 开市 30%；主板 10%；科创板 20%）。
   - `get_rule(code, trade_date, *, is_st, is_ipo, is_delisting, reference_price, status)` 真正使用 trade_date + status；TradeRule 增加 `board` 字段与 `rule_id` 版本号；状态未知时 `note` 明确标注。
   - `price_band()` 优先用 `reference_price`。
3. 实时/回测统一走同一规则服务：
   - `runner.build_rule()` / `run_all_models(df, code, trade_date, status, name)`；
   - `walk_forward`、`compare` 每个历史预测日按该预测日 `trade_date` 取规则（`security_status.get_status` 一次快照，历史不查网络）。
4. 记录 `_rule`（含 rule_id/参考价/板）到 runner 输出、`_window.rule_id_last` 到 compare，便于复核。

**改动文件**：`app/prediction/security_status.py`（新增）、`app/prediction/trading_rules.py`、`app/prediction/models/runner.py`、`app/prediction/backtest/walk_forward.py`、`app/prediction/backtest/compare.py`

**验证**：回归用例 `P1-02 创业板 2019-06=10% / 2021-06=20% / 创业板ST=20%` PASS；`board_limit`/ST/IPO 原有用例仍 PASS。

**已知限制（诚实）**：本环境无「证券状态权威逐日数据源」，ST/IPO/退市/除权的**历史逐日真实状态仍为未知**，规则按「板块 + 历史制度版本 + 当前名称近似 ST」给出并在 note 标注。要做到审查要求的「权威逐日 ST/IPO」，需接入外部 `security_status` 数据源（本适配层已预留接口：`get_status(code, trade_date, name)`）。这是数据可得性边界，非逻辑缺陷。

### 3.3 P1-03 Compare 回测未复用线上统一涨跌停约束

**问题**：Compare 直接调 `gbdt.run_lightgbm/xgboost` 再 `build_ensemble`，绕过 `finalize_targets` → ML/融合预测未受涨跌停约束，与线上 runner 不一致、模型间比较不公平。

**方案**：
1. `runner.predict_equity_bundle(df, code, rule, mc_sims)`：抽出「统计 + LightGBM + XGBoost + 融合」统一后处理，全部经 `finalize_targets` 施加同一涨跌停约束后再融合、融合后再裁剪。
2. `run_all_models` 复用该函数（再加 ARIMA/GARCH/EGARCH/HMM 并列展示）。
3. `compare.run_compare` 改为每个预测日调用 `predict_equity_bundle`（按当日 rule），不再直接调 gbdt/ensemble；statistical/lightgbm/xgboost/ensemble 在同一约束下比较。

**改动文件**：`app/prediction/models/runner.py`、`app/prediction/backtest/compare.py`
**验证**：回归用例 `P1-03 各模型均在涨跌停带内` + `P1-03 越界分位经 finalize 裁剪到涨跌停带内` PASS。

---

## 4. P2 详细（本轮已修复项）

- **P2-03 队列容量**：`service.py` 用 `BoundedSemaphore(workers+queue)` 限制在途总量、按参数 key 去重、队满抛 `QueueFull`；`/run`、`/backtest/run` 捕获后返回 **429**；`config.PREDICTION_TASK_MAX_QUEUE` 可配。
- **P2-04 前端终态**：`prediction.js pollTask()` 将 `interrupted/cancelled/rejected` 作为终态立即报「任务已终止，请重新提交」，不再干等 240s。
- **P2-05 Compare incomplete**：逐 high/low/close 判定，整体取 `min`；`_window.per_target_status` 暴露三目标状态。
- **P2-06 参照模型白名单**：`config` 校验 `PREDICTION_REFERENCE_MODEL ∈ {statistical_mc, atr_baseline, naive}`，非法回退默认并置 `PREDICTION_REFERENCE_MODEL_FALLBACK`，摘要可见。
- **P2-07 actuals 可观测**：`/actuals` 逐条返回 `status/skip_reason/actual_data_source/actual_adjust/actual_data_asof` 与 high/low/close 三目标 `pred_p50/actual/abs_err/in_80`，并给 `summary`（各目标 MAE、名义 P10–P90 覆盖率）；兑现行情须可信（P1-01）。
- **P2-10 关闭无副作用**：移除 `config.py` 导入期 `_ensure_dirs()`；改由 `repository.init_db()`（仅预测启用并挂载 API 时）创建父目录。

---

## 5. 改动文件清单

| 文件 | 关联项 |
|---|---|
| `app/services.py` | P1-01（`_kline_meta` 真实元数据、缓存命中不注入请求 adjust） |
| `app/prediction/data_adapter.py` | P1-01（fail-closed 门禁） |
| `app/prediction/security_status.py`（新增） | P1-02 |
| `app/prediction/trading_rules.py` | P1-02（历史制度版本 + 状态） |
| `app/prediction/models/runner.py` | P1-02 / P1-03（`predict_equity_bundle` 统一后处理） |
| `app/prediction/backtest/compare.py` | P1-02 / P1-03 / P2-05 |
| `app/prediction/backtest/walk_forward.py` | P1-02（逐预测日规则） |
| `app/prediction/config.py` | P2-06 / P2-10 / P2-03 队列配置 |
| `app/prediction/repository.py` | P2-10（init_db 建目录） |
| `app/prediction/service.py` | P2-03（有界队列 + 去重）/ P1-02（传入名称） |
| `app/prediction/api.py` | P2-03（429）/ P2-07（actuals） / P1-01（兑现来源校验） |
| `web/static/js/prediction.js` | P2-04（终态） |
| `scripts/prediction_selftest.py` | 新增 P1 回归用例 |

（每个改动文件均保留 `.bak_*` 备份。）

---

## 6. 本轮不实施的项（诚实说明原因）

以下为审查报告「第二批/第三批」，属架构级重构，需较长周期且风险高，本轮不做，避免以半成品误导：

- **P2-01 数学统计模型注入 ML 特征**：需按历史滚动生成 ARIMA/GARCH/HMM 特征表并严防未来泄漏，工程量大，建议独立迭代。
- **P2-02 分位点加权≠分布混合**：当前代码已**如实标注** `quantile_point_weighted`、页面/API 用「名义 P10–P90」，未宣称严格分布混合，因此本轮维持现状（文案已诚实）。
- **P2-08 训练/推理分离、模型版本化**：`/models/train` 仍返回 501；建议专门做训练产物流水线。
- **P2-09 共形校准接入实盘**：页面已标「名义区间」，未宣称已校准；接入滚动共形校准为后续。

这些不阻断「可信预测」的 P1 目标；P1 已使数据口径、交易规则、线上/回测路径一致。

---

## 7. 复现/自测命令

```bash
cd /root/workspace/quant
.venv/bin/pip install -r requirements.txt          # 核心依赖
# 可选（ML 分支需要）：.venv/bin/pip install -r requirements-prediction.txt
PREDICTION_ENABLED=0 .venv/bin/python scripts/prediction_selftest.py
# 期望：PASS=53 FAIL=0 SKIP=7（装齐可选依赖后 SKIP 转 PASS）
```


---

## 8. 第三批 P2 完成情况（P2-01 / P2-02 / P2-08 / P2-09）

本轮继续完成审查报告「第三批」全部四项（架构级）。装齐可选依赖（statsmodels/arch/hmmlearn/lightgbm/scikit-learn）后，预测模块自检 **PASS=65 FAIL=0 SKIP=3**（SKIP 仅 xgboost 未装的分支）。

### P2-01 数学统计模型注入机器学习特征
- 新增 `app/prediction/models/math_features.py`：`build_math_features(df, step, window)` 以**严格因果滚动**（第 t 行只用 [0..t] 数据；按 step 周期在滚动窗口上重拟合并前向填充）生成 `mf_arima_mu / mf_garch_vol / mf_egarch_vol / mf_hmm_p0..p2`，避免未来信息泄漏。
- `feature_engineering.build_features(df, include_math=None)` + `feature_columns(include_math)`：在开关 `PREDICTION_USE_MATH_FEATURES`（默认关，逐点拟合成本高）下把数学特征并入 GBDT 特征。
- 交付对比脚本 `scripts/math_feature_compare.py`：一次构造因果数学特征表，时间序 70/30 拆分，比较「纯技术特征 GBDT」vs「技术+数学特征 GBDT」样本外 MAE。示例（合成 520 行）：纯技术 0.014009 vs 技术+数学 0.013987（31 vs 25 特征）——单窗口示意，非统计结论。

### P2-02 分位点加权 → 样本级分布混合
- `statistical.baseline` 暴露受约束 Monte Carlo `samples`；`_common.quantiles_to_samples` 将 ML 分位点经逆CDF+尾部外推重建为样本；`ensemble.build_ensemble` 改为**按权重对各模型分布抽样后重算分位**，method 标注 `distribution_mixture_samples`（样本不足时回退 `quantile_point_weighted` 并如实标注）。runner 融合后剔除 `samples` 避免落库膨胀。

### P2-08 训练/推理分离 + 模型版本化
- 新增 `app/prediction/models/persistence.py`：按 (特征版本 / data_asof / 参数) 版本化持久化分位模型产物（pickle + manifest，含依赖版本/训练区间/创建时间）。
- `gbdt.py` 支持 `use_cache`：命中版本化产物直接加载推理，否则训练并按需持久化；新增 `train_and_persist`。线上预测启用缓存、回测默认不用；`/api/prediction/models/train` 由 501 改为提交训练任务，新增 `/models/artifacts` 查看产物清单。

### P2-09 共形区间校准接入预测流程
- `calibration/conformal.py` 增加 split-conformal 半宽 `conformal_qhat` / `calibrate_coverage` / `widen_targets`。
- `walk_forward` 按时间拆分校准/评估窗口，逐目标报告「名义 vs 校准后」覆盖率、区间宽度、校准样本数，并写校准状态；`predict_one` 若有历史校准则附加 `calibrated_targets`（interval_type=conformal_calibrated），否则保持名义区间并标注。

### 自检
```
PREDICTION_ENABLED=0 .venv/bin/python scripts/prediction_selftest.py
# PASS=65 FAIL=0 SKIP=3（含 P2-01/02/08/09 新增回归用例全 PASS）
```

### 诚实边界
- P2-01 逐点统计拟合成本高，默认关闭；生产建议预计算特征表 + 定期滚动（对比脚本已用「一次构造因果表」规避泄漏与成本）。
- P2-02 样本级混合为按权重抽样近似，非解析分布卷积；页面/API 文案仍如实标注 method。
- P2-08 产物按 data_asof 精确匹配，跨日重训；未做分布式训练调度。
- P2-09 共形校准为非平稳市场下的经验校准，不宣称无条件覆盖保证。


---

## 9. 数据源可用性修复：东方财富 K 线不可达时用腾讯前复权(qfq)兜底

**现象**：预测报错「行情来源非白名单(sina)…；行情来自回退源(sina)…」。
**根因**：本环境东方财富 `push2his` K线接口不可达(http=000，多次重试均失败)，`em_client.kline()` 回退到新浪（**未复权**），被 P1-01 严格门禁**正确地**拒绝。

**修复**：
- `em_client.kline()`：东财失败时**优先用腾讯「前复权(qfq)」日线兜底**（qfq 质量、可信），新浪未复权仅作最后兜底。
- `data_adapter` 严格门禁：前复权白名单由 `{eastmoney}` 扩为 `{eastmoney, tencent}`；来自可信前复权源的回退**放行并记 warning**；未复权(none)/未知(unknown)源仍一律拒绝。
- 清理旧的新浪 K 线缓存表（TTL 6h）并重启服务加载新代码。

**验证**：`get_kline→source=tencent/adjust=qfq`；`load_history` ok=True；`predict_one` 端到端成功（无 error，给出预测区间）。自检新增「可信前复权回退源(tencent qfq)放行」回归用例。

**边界**：腾讯 qfq 接口不含北交所(8/4/920 开头)，北交所仍走新浪未复权→被拒（安全侧）；腾讯日线约 641 根(>最小样本 250)；东财恢复后自动优先用东财主源。
