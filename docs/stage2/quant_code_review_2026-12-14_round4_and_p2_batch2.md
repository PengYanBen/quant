# quant 第四轮复核与第二批 P2 实施计划

> 仓库：`PengYanBen/quant`  
> 分支：`main`  
> 审查基准：`8981960686d53b8ff078316f148c8e3962f0d7f8`  
> 日期：2026-12-14  
> 范围：复核第三轮 P1-01 / P1-02 / P1-03 整改，并制定第二批 P2 的完整实施任务。

---

## 1. 复核结论

本次按最新 GitHub `main` 源码静态复核，没有只根据 commit message 或整改报告判定完成。

| 项目 | 复核结果 | 结论 |
|---|---|---|
| P1-01 腾讯 qfq 回退 | 已修复主要绕过路径 | 解析器只接收 `qfqday`；缺失时返回空，不再用 `day` 冒充 qfq；仅 `adjust == "qfq"` 才调用腾讯 qfq 回退。 |
| P1-02 历史状态未知 | 代码层有改进，但用户可见性未闭环 | `TradeRule` 已增加 `status_uncertain/status_unknown_fields`，回测也记录未知状态天数。但回测执行状态仍可能是 `done`，比较结果页没有展示 `rule_status_note`，用户可能只看到“完成”。 |
| P1-03 finalizer fail-open | 已修复主要异常路径 | `_finalize_model()` 后处理或校验失败时设置 `available=False` 并移除 `targets`；增加有限值、分位单调性和 LOW/CLOSE/HIGH 一致性校验。 |
| 条件性安全风险 P1-04 | 仍未处理 | 预测 API 未见认证，CORS 为 `*`，README 启动方式监听 `0.0.0.0`。仅本机/可信内网使用时可暂缓；公网可达前必须做认证和访问限制。 |

### 1.1 P1-01：通过静态复核

`app/em_client.py` 当前逻辑：

- `rows = node.get("qfqday") or []`，不再回退普通 `day`。
- 仅当 `adjust == "qfq"` 时调用 `_tencent_kline_qfq()`。
- 输出增加 `qfq_field`、`amount_is_estimated`、`volume_unit` 等元数据。

这关闭了第三轮发现的“普通 day 冒充 qfq”直接漏洞。仍建议后续 provider fixture 测试覆盖空数组、缺字段、接口结构变化和成交量/成交额单位，避免依赖人工验证。

### 1.2 P1-02：剩余一个用户可见性问题

`walk_forward.py` 和 `compare.py` 已记录：

- `rule_status_uncertain_days`
- `rule_status_incomplete`
- `rule_status_note`

但目前仍存在两个表现问题：

1. `walk_forward` 的最终状态只根据有效预测数量决定 `done/incomplete`；`compare` 的整体状态只根据 high/low/close 的共同有效日数决定 `done/incomplete`。即使 `rule_status_incomplete=True`，执行结果仍可能返回 `done`。
2. `web/static/js/prediction.js` 的 `renderCompare()` 读取 `_window`，但没有显示 `rule_status_incomplete` 或 `rule_status_note`；调用方仍直接把任务显示为“完成”。

**建议修复方式**：不要混淆“任务是否执行结束”和“回测结果是否完整”。保留 task execution status（done/error），另加 `result_quality`（complete/provisional/incomplete）或等价字段；只要规则状态未知天数大于 0，就将质量标记为 `provisional/incomplete`，并在回测页面显著显示未知天数、未知字段和“仅按板块规则近似，不可作为完整交易制度验证”的说明。不要仅靠后端 JSON 中有一个未被 UI 使用的字段来宣称已经透明化。

另外，当前没有权威逐日证券状态源，所以系统依然会在未知 ST/IPO/退市状态下按板块规则生成近似预测。该限制并未被消除；这次修复只能确保用户看得见不确定性。

### 1.3 P1-03：通过主要静态复核

`runner._finalize_model()` 当前失败时将模型标记不可用并移除 `targets`；`_validate_finalized()` 检查全部分位有限、单调以及 `low <= close <= high`。`finalize_targets()` 已优先使用 `rule.reference_price` 并在一致性修正后再次裁剪。

后续建议在 P2 测试中再补“最终价格确实处于适用交易价格带内”的断言，包括参考价为小数、边界舍入等场景。

### 1.4 验证边界

- GitHub 最新提交：`8981960686d53b8ff078316f148c8e3962f0d7f8`。
- 仓库整改文档声称自检 `PASS=73 / FAIL=0 / SKIP=3`；本轮没有在目标运行环境独立执行该命令。
- GitHub 当前提交没有对应的 push workflow run；递归仓库树没有 `.github/workflows/`，目前未见 CI 自动验收。
- 因此本报告是代码静态复核，不等同于真实行情端到端、全依赖 ML 或生产环境压测通过。

---

## 2. 第二批 P2：问题清单与优先顺序

第二批 P2 建议按“数据映射与区间正确性 → 特征/模型可重复性 → 并发/性能 → 自动化质量”分组实施。

### P2-01：920xxx 北交所代码在行情客户端映射错误

**位置**：`app/em_client.py` 的 `secid()` 和 `_sina_symbol()`。

**现状**：代码先将 `9` 开头的代码识别为沪市，因此 `920xxx` 在后面的北交所分支之前就被归为沪市。与此同时，`security_status.board_of()` / `trading_rules` 已能把 `920` 识别为北交所，造成市场识别分裂。

**解决方案**：

- 新增单一 `market_of(code)` 或等价映射函数，优先识别 `920`，再识别其他沪深京代码。
- Eastmoney secid 对北交所使用 `0.<code>`；Sina symbol 对北交所使用 `bj<code>`；Tencent 不支持的北交所代码应明确返回空，不要构造错误 symbol。
- `security_status`、行情客户端、交易规则尽量共用同一市场识别逻辑，避免重复维护前缀表。

**验收**：至少覆盖 `920xxx`、`8xxxxx`、`4xxxxx`、`600xxx`、`900xxx`、`000xxx`、`300xxx`；同时验证北交所 Tencent fallback 走明确 unsupported 分支，而不是请求错误市场。

### P2-02：共形校准扩张区间未重新执行交易价格边界，校准记录也没有过期策略

**位置**：`app/prediction/calibration/conformal.py`、`app/prediction/service.py`、`app/prediction/repository.py`。

**现状**：`widen_targets()` 直接扩张 P10/P90，不接收 `TradeRule`，也不做价格带裁剪；`get_calibration()` 读取 qhat/n_calib，但没有向上层提供校准更新时间、数据截止日或版本。线上预测可能长期使用旧 qhat。

**解决方案**：

- 校准扩张后调用统一价格后处理器，重新生成 interval_80/interval_50，并校验价格带和 LOW/CLOSE/HIGH 一致性。
- 校准表/查询结果增加 `calibration_asof`、窗口起止日期、样本数量、数据源/复权口径、模型/特征版本和更新时间。
- 加入 TTL 或显式失效条件；过期、样本不足、数据口径变化或模型版本变化时退回名义 P10–P90，并标注 `nominal_uncalibrated`。
- 不要把“扩区间后碰巧覆盖”当作校准成功；保留校准前后覆盖率、宽度和样本数。

**验收**：测试校准前后都不越过涨跌幅边界；测试校准记录过期、版本变化、样本不足时自动退回名义区间；测试高/低/收盘三个目标都保留正确 interval 字段。

### P2-03：HMM 特征状态标签不稳定，且 `window` 参数没有真正生效

**位置**：`app/prediction/models/math_features.py`。

**现状**：`build_math_features(df, step, window)` 声明了 `window`，但 `_fit_point()` 内部固定取最近 250 条；参数没有传递。每次滚动重拟合 HMM 后直接把模型 state 0/1/2 对应为 `mf_hmm_p0/p1/p2`，状态编号可能在窗口之间置换，导致同一列的含义不稳定。

**解决方案**：

- 将 `window` 显式传入 `_fit_point(logret, window)`，取消硬编码 250；统一校验最小样本数和 window。
- 每个窗口拟合后，根据可解释统计量（如状态条件波动率、收益均值）为 HMM 状态进行稳定排序/映射；如无法可靠匹配，应把该窗口状态特征置为 NaN 并输出诊断元数据，不能把不稳定编号直接拼接。
- 保存状态映射摘要，便于检查不同窗口的 state permutation。
- 数学特征默认继续关闭，直到真实数据滚动样本外测试证明有效。

**验收**：改变 `window` 必须改变传给拟合器的样本长度；模拟高/低波动 regime 后，不同窗口输出的状态概率列保持约定语义；异常或状态无法匹配时可解释地置空，不伪造值。

### P2-04：模型 artifact fingerprint 不完整，可能错误复用旧模型

**位置**：`app/prediction/models/persistence.py`、`app/prediction/models/machine_learning/gbdt.py`。

**现状**：当前 feature version 主要由特征列名和 `n_estimators` 构成；manifest 虽保存依赖版本和参数，但 `load_bundle()` 未完整校验这些字段。数学特征 step/window、模型超参数、特征实现版本或依赖升级后可能仍命中旧模型。

**解决方案**：

- 建立完整 `artifact_fingerprint`，以规范化 JSON 再计算 SHA-256。
- 指纹至少包含：模型类型、模型/训练代码版本、特征代码版本、特征列及顺序、数学特征开关/step/window、训练窗口、所有模型超参数、分位集合、LightGBM/XGBoost/NumPy 等关键依赖版本、数据源/复权口径和 data_asof。
- `load_bundle()` 必须逐项校验 manifest；任何差异均拒绝加载并要求重训。
- `save_bundle()` 先写临时 pickle 和 manifest，完成 flush 后使用原子 rename；manifest 记录 pickle SHA-256，加载前校验文件完整性。
- 对旧 manifest 采用明确的版本迁移/失效策略，不要默认为兼容。

**验收**：改变任一关键参数/依赖/特征版本必须 cache miss；损坏或部分写入文件不能被加载；正确 artifact 能 save/load round-trip。

### P2-05：后台任务去重有并发竞态，数据库创建失败可能泄漏 Semaphore

**位置**：`app/prediction/service.py` 的 `_enqueue()`。

**现状**：先持锁查重，解锁后再获取 semaphore、创建任务，最后重新加锁登记 key。两个同参数请求可能同时通过第一次检查并创建重复任务。另一个异常路径是 semaphore 获取成功后 `repository.create_task()` 抛错，当前没有统一 finally 释放许可。

**解决方案**：

- 用原子 reservation：同一把锁内完成去重检查和 key 占位（例如 `RESERVED`），随后再创建数据库任务；成功时把 reservation 替换为 task id，失败时删除 reservation。
- 从 semaphore acquire 开始建立完整异常安全路径；数据库创建失败、executor submit 失败和任务执行完成均必须释放许可、清理 reservation。
- 不要在锁内执行长时间模型任务；锁只保护去重键和容量状态。

**验收**：100 个并发同参请求只能创建一个 task；数据库创建失败后还能成功提交后续任务；executor.submit 失败后 semaphore 计数恢复；不同参数任务仍可并发。

### P2-06：Compare 每个历史日期都重训 LightGBM/XGBoost，计算成本过高

**位置**：`app/prediction/backtest/compare.py`、`app/prediction/models/runner.py`、`app/prediction/models/machine_learning/gbdt.py`。

**现状**：Compare 每个预测日调用 `predict_equity_bundle()`，且默认 `use_model_cache=False`；每个日期每种算法约训练 3 个目标 × 5 个分位数，共 15 个 estimator；两种算法合计最多约 30 个 estimator。250 个回测日约 7,500 次 estimator fit（不含模型本身额外开销）。

**解决方案**：

- 加入显式回测训练策略，如 `daily_refit` 与 `rolling_refit(interval=N)`；训练模型只能使用预测时点及之前的数据。
- `rolling_refit` 在每 N 个交易日重训一次，中间日期复用最近一次训练得到的模型；记录每次模型的 `trained_until`，严禁未来数据泄漏。
- 统计基准回测与 ML Compare 分开运行；允许用户先运行快速统计对比，再单独启用 ML Compare。
- 输出训练次数、每模型有效预测数、覆盖率、总耗时和 refit interval；在结果中标注实验策略，避免与 daily refit 结果混淆。
- 限制 Compare 最大窗口/并发并提供进度信息；不要简单地把历史日期模型缓存打开而不校验训练截止日。

**验收**：相同参数可复现；rolling refit 每个预测日加载的模型 `trained_until <= prediction_date`；训练次数按设定 interval 下降；报告清晰标注训练策略和覆盖率。

### P2-07：数学特征对比脚本只接受 Eastmoney，Tencent qfq 时会退回合成数据

**位置**：`scripts/math_feature_compare.py`。

**现状**：`build_df()` 只把 `source == "eastmoney"` 认作真实行情。当前系统已允许 `source=tencent / adjust=qfq` 作为可信回退，但该脚本在东财不可用、腾讯可用时仍会回退合成数据。

**解决方案**：

- 真实数据白名单使用 `{eastmoney, tencent}`，并同时校验 `adjust=qfq`、data_asof、样本长度和数据质量。
- 默认不自动回退合成数据；只有明确传入 `--allow-synthetic` 才允许合成数据功能测试。
- 输出实际 source、adjust、data_asof、日期区间、样本行数；如无真实数据就以非零退出码结束，避免把演示结果误认为真实样本外验证。

**验收**：Tencent qfq 能进入真实数据对比；Sina none/unknown 不可进入；没有真实数据且未传 `--allow-synthetic` 时明确失败；合成模式输出醒目 synthetic 标记。

### P2-08：没有 GitHub Actions CI，供应商 JSON 解析缺少 fixture 回归

**证据**：当前仓库递归树没有 `.github/workflows/`；最新提交没有关联 push workflow run；自动化测试入口目前主要是 `scripts/prediction_selftest.py`。

**解决方案**：新增 GitHub Actions workflow：

1. 安装核心 requirements，运行 Python 语法/导入检查和核心 selftest。
2. 运行 provider JSON fixture 测试：Eastmoney/Tencent/Sina 正常、空响应、缺字段、异常字段、日期排序、成交量/成交额单位、qfqday 缺失等。
3. 运行 `node --check web/static/js/prediction.js`。
4. 可选 ML 依赖测试单独 job；依赖未安装应清楚标记 skipped，不得把可选分支 skip 混成核心通过。
5. CI 不访问实时外部行情；所有供应商解析测试使用固定 JSON fixture。

**验收**：向 main 推送后自动触发 CI；核心测试失败则 workflow 失败；测试结果能追溯 commit SHA、Python 版本和依赖版本。

### P2-09：规则不确定性元数据没有在前端显著显示（P1-02 收尾）

**位置**：`web/static/js/prediction.js` 的 `renderCompare()`，以及 `walk_forward/compare` 返回的 `_meta/_window`。

**解决方案**：

- API 区分 `execution_status` 与 `result_quality`，不要用一个 `done` 同时表达“任务执行结束”和“规则数据完整”。
- 当 `rule_status_incomplete=true` 时，Compare 和 Walk-Forward 页面必须显示 warning banner，包含未知状态天数/总天数、未知字段及 `rule_status_note`。
- 对比页面仍可展示指标，但标题/摘要必须标记“规则近似回测/结果 provisional”；不要显示成未经限定的“完成”或可靠的融合优胜结论。
- 在历史状态数据源尚未接入前，保留这一标识，不允许通过隐藏 warning 来关闭问题。

**验收**：构造 unknown status 回测，API 与前端都显示 provisional/incomplete；已知状态 fixture 才显示完整；任务执行成功但结果质量不完整时，两种状态可分别显示。

---

## 3. 建议实施分组与提交要求

建议不要把八项 P2 与安全认证一起混成一个大改动。按下面四个小组执行，每组完成后独立测试并提交 commit，便于审查和回滚。

| 组别 | 任务 | 主要文件 |
|---|---|---|
| A：数据和区间正确性 | P2-01、P2-02、P2-09 | `em_client.py`、`security_status.py`/映射模块、`trading_rules.py`、`conformal.py`、`service.py`、`prediction.js` |
| B：特征与模型可重复性 | P2-03、P2-04 | `math_features.py`、`feature_engineering.py`、`persistence.py`、`gbdt.py` |
| C：任务和性能 | P2-05、P2-06 | `service.py`、`compare.py`、`runner.py`、`gbdt.py`、`config.py` |
| D：测试与工程自动化 | P2-07、P2-08 | `scripts/math_feature_compare.py`、fixture tests、`.github/workflows/ci.yml` |

每组都必须：

- 先审查现有调用方和数据结构，禁止只修改被点名的单个函数而破坏其他模块。
- 增加可重复的单元/集成回归测试，不调用实时行情接口作为 CI 的通过条件。
- 运行核心 `prediction_selftest.py`、新增测试和 JS 语法检查；可选 ML 依赖的 skip 必须单独列出。
- 更新 `.env.example`、相关文档和本整改报告中的状态，不得把“代码写完”当成“测试通过”。
- 每组独立提交到 GitHub，并在提交说明列出文件、测试命令、PASS/FAIL/SKIP 和已知限制。

---

## 4. 可直接交给代码 Agent 的总任务提示词

```text
你现在负责对 PengYanBen/quant 仓库执行“第二批 P2 可靠性与工程质量整改”。

基准分支：main
基准提交：8981960686d53b8ff078316f148c8e3962f0d7f8
权威需求：docs/stage2/quant_code_review_2026-12-14_round3.md（若该报告不存在，则以本提示词列出的要求为准）

目标：完成 P2-01 至 P2-09。不得只改文档或只增加测试；必须修复实际代码路径，并用固定 fixture 和自动化测试证明。不得调用实时行情接口作为测试通过条件。不要增加新的预测模型或改变主模型选择策略。

A 组：数据映射、共形边界、规则不确定性展示
1. 修复 920xxx 北交所映射：优先识别 920，再识别沪市 9；统一市场映射，覆盖 Eastmoney secid、Sina symbol、security_status/trading_rules；Tencent 对北交所明确 unsupported。
2. 修复 conformal widen 后未应用价格边界：扩张之后复用统一交易规则/价格处理器；补校准记录时间、data_asof、样本窗口、版本与 TTL；过期/版本不符/样本不足时退回 nominal P10-P90。
3. 收尾 P1-02：将 task execution status 与 backtest result_quality 分开；当 rule_status_incomplete 时，前端 Compare 和 Walk-Forward 必须显示 provisional/incomplete 警告，列出未知天数和原因。禁止把未知状态的结果显示为未经限定的“完整回测”。

B 组：数学特征和模型产物可重复性
4. 修复 math_features 的 window 参数：由 build_math_features 传入 _fit_point；不得再固定 250。
5. 稳定 HMM 状态语义：状态概率列须通过明确的、可测试的状态排序/匹配规则保持跨窗口语义稳定；无法匹配时输出缺失和诊断，不得静默错配。
6. 实现完整 artifact_fingerprint：至少覆盖模型类型/代码版本、特征版本及顺序、数学特征配置、训练窗口、模型超参数、quantile 列表、依赖版本、source/adjust、data_asof。load 时逐项验证；指纹不一致必须 cache miss。写入使用临时文件+原子替换，manifest 带 pickle SHA-256。

C 组：并发与 Compare 性能
7. 修复 _enqueue 原子去重和 semaphore 泄漏：同参 100 并发只创建一个任务；数据库创建和 executor submit 失败时清理 reservation 并释放容量。
8. Compare 增加可配置 rolling_refit：模型只能用预测日期及以前数据；训练间隔可配置；保存 trained_until；每次输出训练次数、耗时、有效覆盖率、策略名。daily_refit 和 rolling_refit 必须在结果中明确区分。不要简单开启跨历史日期模型缓存而造成未来数据泄漏。

D 组：数据研究脚本和 CI
9. math_feature_compare.py 允许可信 Tencent qfq 作为真实数据源；只接受 eastmoney/tencent + qfq + 合格质量元数据。无真实数据默认报错；只有 --allow-synthetic 显式允许合成数据。
10. 新建 GitHub Actions CI：核心依赖、自检、provider JSON fixture、Python 语法/导入检查、node --check；可选 ML 依赖单独 job，明确标注 skip。CI 禁止依赖实时外网行情。

质量要求：
- 先检查当前实现及所有调用方，保持 API 向后兼容或显式版本化。
- 任何失败路径必须可观测，不允许 except: pass 吞掉影响数据可信度的错误。
- 数据源、复权口径、训练截止日和校准版本必须可追踪。
- 不要声称模型更优；不要改变 primary_model。
- 每组 A/B/C/D 独立提交一个 commit；不要一次性提交一个无法审查的大改动。
- 每组提交前运行相关测试和全量核心 selftest。报告 PASS/FAIL/SKIP、测试环境和未覆盖点。
- 更新 docs/stage2 的整改报告和 README/ENV 文档（只更新真实实现的内容）。

最终输出：
1. P2-01..P2-09 逐项状态表（完成/部分完成/未完成）。
2. 每项修改文件和关键代码位置。
3. 每项回归测试及完整命令、输出摘要。
4. 四个 commit SHA。
5. 未解决风险和不应被误认为已解决的限制。
6. 确认工作区干净，且没有覆盖用户未提交文件。
```

---

## 5. 条件性安全项（P1-04）

如果系统只在本机使用，建议至少把启动地址默认改为 `127.0.0.1`，避免无意暴露到局域网；如果计划公网访问，第二批 P2 之前或与 CI 同批必须完成：预测 API 认证、训练接口权限控制、CORS 白名单、HTTPS/反向代理限流。任务队列上限不等于身份认证。

## 6. 最终建议

P1-01 与 P1-03 的主要代码漏洞已修复；P1-02 已增加不确定性元数据，但前端未呈现，建议作为 P2-09 与第二批一起收尾。没有发现需要推翻当前架构或重做主预测流程的新 P1-01/P1-03 问题。

因此可以进入第二批 P2。优先顺序为 A（数据/区间正确性）→ B（模型可重复性）→ C（并发/性能）→ D（CI 与研究脚本）。API 是否公网开放需要单独确认部署环境；公网部署时 P1-04 不可延期。
