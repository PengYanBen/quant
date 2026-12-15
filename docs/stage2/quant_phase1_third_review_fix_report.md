# Quant Phase 1 第三轮定向整改报告（PIT 强制性 / 订单成本 / 求解精度 / 数据版本唯一性）

## 1. 本轮基线 Commit

- 基线：`a511cfb3cacd671c4e1ab7afa9a190790b26b314`（`main`）
- 分支：`main`；整改前工作区干净，未覆盖任何用户未提交修改。

## 2. 整改总览（本轮 5 项）

| 编号 | 名称 | 状态 |
|---|---|---|
| P0-01 | 彻底封闭 PIT 校验绕过条件 | **FIXED_AND_TESTED** |
| Item2 | 行情快照唯一匹配（禁前缀取首条） | **FIXED_AND_TESTED** |
| P1-02 | 订单级成本统一 + legacy 隔离 + 输入校验 | **FIXED_AND_TESTED** |
| P2-01 | buy_high 求解改进 + 真实涨跌停 + 资金模式 | **FIXED_AND_TESTED** |
| P1-05 | 交易日历历史可获得性（fetched_at） | **FIXED_AND_TESTED** |

---

## 3. 逐项整改

### P0-01 彻底封闭 PIT 校验绕过条件

- **原始缺陷**：`validate_feature_snapshot_pit`/`validate_label_availability` 在 `prediction_cutoff=None` 时直接返回通过；`available_at` 缺失时被跳过而非拒绝；逐特征缺少 `per_feature_available_at` 证据时未拒绝；解析失败可能被忽略；旧标签级 `build_training_samples` 可被当作训练入口绕过快照匹配。
- **根因**：PIT 校验把「缺失证据」当作「无约束通过」，未做 fail-closed；训练入口未强制 cutoff 与快照匹配。
- **修改文件**：`app/prediction/pit_validation.py`、`app/prediction/phase1_training.py`
- **修复方案**：
  - `prediction_cutoff` 缺失 → 直接判不合格（`prediction_cutoff_missing`）；
  - `snapshot.available_at` 缺失/解析失败 → 拒绝；逐特征无 `per_feature_available_at` 证据 → 拒绝（fail-closed）；
  - 时间按 Asia/Shanghai 带时区时间戳严格比较（date-only cutoff 视为 EOD；带时刻可拦盘中）；
  - `build_training_dataset_from_store` / `build_training_samples_matched` 拒绝空 cutoff（空则抛错）；
  - 旧 `build_training_samples` 降级为 PREVIEW 预览 helper，`mode=STRICT` 直接抛 `RuntimeError`，禁止绕过；
  - 明确区分 `STRICT / REPLAY / PREVIEW` 三模式；每个训练样本新增 `pit_evidence`（cutoff、snapshot/label available_at、逐特征证据计数、日历版本等）。
- **测试用例**（`tests/test_third_review_pit.py`）：cutoff=None 拒绝；available_at=None 拒绝；逐特征证据缺失拒绝；特征晚于 cutoff 拒绝；同时刻不同时区相等放行、早 1 分钟拒绝；盘中 vs EOD；解析失败不忽略；训练入口空 cutoff 抛错；旧标签级入口 mode=STRICT 抛错；store 入口 None cutoff 抛错。
- **实际结果**：全部通过（19 项）；全量 239 passed。
- **状态**：**FIXED_AND_TESTED**。

### Item2 行情快照唯一匹配

- **原始缺陷**：`match_data_snapshot_for_label` 用 `content_hash` 的 32 位前缀匹配后「取排序第一条」，多候选/前缀碰撞时错误绑定。
- **根因**：截断 hash + 无歧义判定；`price_data_version` 只含 32 位内容指纹。
- **修改文件**：`app/prediction/phase1_training.py`（`match_data_snapshot_for_label` 重写）、`app/prediction/data_versioning.py`（`price_data_version` 改用完整 64 位内容 hash）。
- **修复方案**：
  - 优先完整 `content_hash` 精确匹配；支持标签显式绑定 `source_data_snapshot_id`；
  - 前缀匹配有多候选时，继续按 `source`/`adjust` 消歧，仍无法唯一 → 排除（`source_data_snapshot_ambiguous`）；
  - 校验 `symbol`/`content_hash`/`source`/`adjust` 一致性；
  - 标签、特征快照、行情快照通过 `source_data_version`（content 版本）闭环关联。
- **测试用例**（`tests/test_third_review_pit.py`）：单一精确匹配；完整 hash 消歧；前缀碰撞歧义拒绝；显式绑定；不同 symbol 拒绝；adjust 不一致拒绝；source 不一致拒绝；历史快照不被覆盖（见 Gate C 迁移/快照测试保留）。
- **实际结果**：全部通过；全量 239 passed。
- **状态**：**FIXED_AND_TESTED**。

### P1-02 订单级成本统一

- **原始缺陷**：`formulas.py` 中仍并存 legacy 比例成本函数；订单输入校验不完整（小数股静默截断、负固定费/非法证券类型/非法滑点未校验）。
- **根因**：历史比例函数与订单级模型混在一个模块；输入校验薄弱。
- **修改文件**：`app/prediction/decision/formulas.py`、新增 `app/prediction/decision/legacy_costs.py`。
- **修复方案**：
  - legacy 比例函数（`buy_cost/net_return/feasible_stop/max_buy_for_min_net_return/...`）迁至独立 `legacy_costs.py`，**生产模块不导入**（仅测试/历史对照）；
  - `formulas.py` 仅保留订单级 `TradingCostConfig` 模型，买入/卖出/止损/目标/情景/净收益/净 RR/buy_high 全部用同一模型；
  - 每笔交易输出 `cost_config_version`；未知真实费率时 `calculation_mode="estimate_only"` 且 `executable=False`；
  - 订单输入校验：`validate_order` 拒绝小数股（`non_integer_shares`）、负/零股、NaN/Inf 价格；`validate_cost_config` 拒绝负固定费、负滑点/费率、非法证券类型、非法市场、非法 price_limit_pct。
- **测试用例**（`tests/test_third_review_cost.py`）：小数股拒绝；负/零/NaN/Inf 拒绝；非法成本配置拒绝；`cost_config_version` 存在；estimate_only vs executable；资金不超支 + 剩余现金；资金不足一手拒绝；最低佣金临界点；端到端成本一致（order_net_pnl 与手动复算一致）。旧 `test_buy_decision_math.py` 的 legacy 用例改为从 `legacy_costs` 导入，语义未削弱。
- **实际结果**：全部通过；全量 239 passed。
- **状态**：**FIXED_AND_TESTED**。

### P2-01 buy_high 求解改进

- **原始缺陷**：固定网格 + `cap*0.5` 下界；统一用 `p0×10%` 当涨跌停；资金模式不校验超支/剩余现金；无求解复算。
- **根因**：求解器无涨跌停/整手/资金约束，下界缺业务依据。
- **修改文件**：`app/prediction/decision/formulas.py`。
- **修复方案**：
  - 涨跌停带基于**前收盘价 + 板块 + ST + 证券类型 + tick**（主板 10% / 创业板·科创板 20% / 北交所 30% / ST 主板 5% / ST 创业科创 20%）；无前收则 `reference_source="estimate:p0"`；
  - 资金模式按买入价反算整手数量并做可负担性收敛（保证不超支），输出 `order_shares` 与 `remaining_cash`；
  - 净收益对买入价单调递减（买入价越低净收益越高）→ 价格带内按 tick 全序扫描（tick 分辨率，不漏可行区间），逐价用其价格相关股数评估全部约束，取最高可行价；
  - 找到结果后**独立复算**全部约束（净收益/止损/净 RR/tick/整手/资金），置 `solve_trace.verified`。
- **测试用例**（`tests/test_third_review_cost.py`）：tick 对齐；独立复算 verified；前收+创业板 20% 涨跌停带；ST 主板 5%；最低佣金临界；资金不足一手无解；不同资金/股数；及原有 `test_buy_decision_math.py`/`test_gate_b.py` 的边界/可行/不可行用例。
- **实际结果**：全部通过；全量 239 passed。
- **状态**：**FIXED_AND_TESTED**（注：极端超宽价格带扫描步数上限 60000，超限时按等距降采样——见已知风险 R2）。

### P1-05 交易日历历史可获得性

- **原始缺陷**：`calendar_info` 的 `fetched_at` 恒为 None；Strict PIT 不要求日历可获得时点；当前日历可隐含替代历史版本。
- **根因**：未记录真实抓取时间，日历可获得性未进入 PIT。
- **修改文件**：`app/prediction/trading_calendar.py`、`app/prediction/phase1_store.py`、`app/prediction/pit_validation.py`。
- **修复方案**：
  - 真实从 akshare 拉取日历时记录 `fetched_at`（本次抓取时间）；fallback_weekday 无真实抓取时间→None；
  - 日历不可变版本记录已保存 `fetched_at`（`INSERT OR IGNORE` 不覆盖历史）；
  - `validate_calendar_authority` 接收 `prediction_cutoff`，要求对应日历版本 `fetched_at` 存在且 `<= cutoff`：缺失→`calendar_fetched_at_missing`，晚于→`calendar_fetched_after_cutoff`；
  - 逐样本校验把 cutoff 传入，历史预测不使用未来获取的日历版本；版本+内容 hash 一致。
- **测试用例**（`tests/test_third_review_calendar.py`）：fetched_at 早于 cutoff 通过；晚于拒绝；缺失拒绝；版本缺失拒绝；未来日历不得用于更早 cutoff；同版本号不同内容产生不同 id 且历史不被覆盖、可重建；fetched_at 落库回读一致。
- **实际结果**：全部通过；全量 239 passed。
- **状态**：**FIXED_AND_TESTED**。

---

## 4. 修改文件清单

**修改（app/）**
- `app/prediction/pit_validation.py`（P0-01 严格 PIT + P1-05 日历可获得性）
- `app/prediction/phase1_training.py`（P0-01 入口强制/证据 + Item2 行情快照唯一匹配 + P1-05 传入 cutoff）
- `app/prediction/data_versioning.py`（`price_data_version` 使用完整 64 位内容 hash）
- `app/prediction/trading_calendar.py`（真实 `fetched_at` 记录 + `set_calendar_for_test` 支持注入）
- `app/prediction/decision/formulas.py`（P1-02 + P2-01：移除 legacy、输入校验、cost_config_version、改进求解器）

**新增**
- `app/prediction/decision/legacy_costs.py`（隔离的 legacy 比例成本模块，生产不导入）
- `tests/test_third_review_pit.py`（19）
- `tests/test_third_review_calendar.py`（7）
- `tests/test_third_review_cost.py`（14）
- `docs/stage2/quant_phase1_third_review_progress.md`
- `docs/stage2/quant_phase1_third_review_fix_report.md`（本报告）

**更新（tests/，因更严格语义而按其更严格/正确口径更新，未删除/弱化断言）**
- `tests/test_buy_decision_math.py`（legacy 用例改从 `legacy_costs` 导入）
- `tests/test_gate_b.py`（资金模式改为「不超支 + 剩余现金」断言）
- `tests/test_phase1_api.py`（日历注入 `fetched_at`）
- `tests/test_phase1_gate_a.py`（快照补 `per_feature_available_at` 证据、日历注入 `fetched_at`）

## 5. 测试执行命令与真实结果

```
cd quant
python3 -m pytest tests/ -q
```

**真实结果：`239 passed`（约 10s）。** 其中既有回归用例全部保留并通过；本轮新增 40 个针对性用例（19+7+14）。

## 6. 未解决问题与已知风险

- **R1（数据快照关联）**：行情快照与标签经 `source_data_version`（含内容 hash）关联；跨数据源/重抓的极端边界仍依赖 content hash 一致性，属可接受但需持续监控。
- **R2（P2-01 极端宽度）**：`solve_buy_range` 价格带内 tick 全序扫描，步数上限 60000；若单只高价股 + 宽涨跌停导致 tick 数超过上限，会等距降采样（可能错过分辨率更细的极窄可行区间）。正常 A 股主板/创业板价格带远低于该上限。
- **R3（涨跌停状态）**：ST/上市初期/退市整理/除权参考价缺权威逐日源，`_limit_pct` 按板块+ST 近似，`reference_source` 无前收时降级为 estimate。
- **R4（成本为估算）**：`TradingCostConfig` 默认值为可见估算假设，非真实券商费率；真实使用须按账户配置并置 `estimate_only`。
- **本轮不做**：正式 Phase 2 训练、LightGBM/XGBoost 训练、Ensemble 优化、六周期 OOS、前端扩展、新闻/财务数据、真实下单（按任务要求）。

## 7. Gate A / B / C 最终状态

- **Gate A（训练样本与特征快照严格匹配）**：**通过**。P0-01（逐样本匹配 + 强制 PIT）、Item2（行情快照唯一匹配）均 FIXED_AND_TESTED。
- **Gate B（交易决策公式与订单级成本统一）**：**通过**。P1-02（成本统一/legacy 隔离/输入校验）、P2-01（求解改进/真实涨跌停/资金模式/独立复算）均 FIXED_AND_TESTED；P1-01/P1-03 沿用上一轮并通过回归。
- **Gate C（不可变行情快照与日历版本）**：**通过**。P1-04 沿用上一轮并通过回归；P1-05（日历 fetched_at 可获得性）FIXED_AND_TESTED。

> 判定原则：所有 P0/P1 阻断项均已修复并有对应自动化测试通过，故对应 Gate 可标记通过；P2-01 的极端宽度降采样（R2）与涨跌停状态近似（R3）作为已知风险记录，不阻断本轮 Gate，但须在后续持续改进。

## 8. 是否具备进入正式 Phase 2 训练的条件

**工程前提已具备，但本轮按要求不进入正式 Phase 2 训练。** Gate A–C 的数据可信度与工程阻断项已闭合，可进入 Phase 2「严格样本外验证」阶段；该阶段仍须完成：六周期独立预测能力、Purged Walk-Forward、Embargo、概率与分位数校准、真实交易成本、历史 OOS 收益/最大回撤、MAE/MFE、策略稳定性。**在严格 OOS 证据不足之前，系统不得输出具有误导性的 BUY 建议。**
