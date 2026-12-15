# Multi-Horizon 实施前审计（Pre-Implementation Audit）

- 仓库：`PengYanBen/quant`
- 审计基准 commit：`e3f021370be93a91313eda3d1eaa051c0eab4dd5`（main）
- 审计日期：2026-12-15
- 目的：在现有架构上增量实现「多周期 · 历史时点」预测，先摸清现状、可复用部分、缺陷与数据能力边界。

## 1. 当前架构（与预测相关的部分）

`app/prediction/`（Stage2，`PREDICTION_ENABLED=1` 时挂载，独立 `data/prediction.db`）：

| 模块 | 职责 |
|---|---|
| `config.py` | 全部 `PREDICTION_*` 配置（历史窗口、MC、校准、任务并发、缓存等） |
| `api.py` | HTTP 路由 `/api/prediction/*`（前叠加认证中间件） |
| `service.py` | 编排 + 受限线程池后台任务 + 去重（`_enqueue`，规范化 JSON+SHA256） |
| `data_adapter.load_history` | 读取并**严格校验**前复权日线（qfq、来源白名单、坏 OHLC/NaN/负量、陈旧门禁），返回 `(df, DataQuality)` |
| `feature_engineering.py` | `build_features`（因果滚动特征）、`build_labels`（**当前仅 T+1**：`y_high/low/close = shift(-1) 对数收益`） |
| `models/statistical/baseline.py` | Monte Carlo 经验分布（仅 T+1），产出 high/low/close 分位 + 涨跌横概率，受涨跌停约束 |
| `models/machine_learning/gbdt.py` | LightGBM/XGBoost 分位回归（可选依赖，本环境**未安装**） |
| `models/runner.py` | 统一后处理 `finalize_targets`（涨跌停+一致性），线上/回测复用 |
| `models/persistence.py` | 模型产物版本化缓存 + 指纹（含数据摘要/特征实现哈希） |
| `calibration/conformal.py` | split-conformal 工具 + `widen_targets`（fail-closed） |
| `backtest/compare.py`、`walk_forward.py` | 样本外对比 / walk-forward（仅 T+1 语义） |
| `repository.py` | SQLite：`predictions / tasks / backtests / actuals / calibration` |
| `web/templates/prediction.html`、`web/static/js/prediction.js` | 预测页（当前仅 T+1 展示） |

**当前预测流程（T+1）**：`load_history → build_features/build_labels(t+1) → models（statistical/ML/ensemble）→ finalize_targets（涨跌停）→ 可选 conformal 校准 → 保存 → 由 /actuals 回填 t+1 真实值`。

## 2. 需要修改 / 新增的模块

- **新增**：`horizons.py`（六周期配置）、`trading_calendar.py`（交易日历）、`multi_horizon.py`（多周期引擎：标签成熟度/模式A/B/兑现/评估）、`mh_repository.py`（新表）、`multi_horizon_api.py`（新 API）。
- **修改**：`api.py`（并入 mh 路由 + 扩展 `/history` 支持多周期过滤）。
- **前端**：`prediction.html` 增加「多周期」卡片；`prediction.js` 增加 `mhRun/mhSettle/mhRender`。
- **测试/CI/文档**：新增 `tests/test_multi_horizon.py`；CI 增加多周期测试；新增 8 篇 docs。

## 3. 可复用的既有能力（避免重复造轮子）

- **数据校验**：直接复用 `data_adapter.load_history`（qfq/来源/坏数据/陈旧门禁）。
- **涨跌停规则**：复用 `trading_rules.get_rule`（本实现的多周期收益分布为历史经验分布，天然受历史涨跌停约束，未对多日目标再套单日带）。
- **校准**：复用 split-conformal 思路（`conformal`），在 mh 引擎内对每周期做 split-conformal。
- **持久化/DB**：复用同一 `prediction.db` + 增量建表模式（`CREATE TABLE IF NOT EXISTS`，不删旧表）。
- **任务/并发**：多周期目前同步执行；任务队列可复用 `service._enqueue`（后续接入）。
- **认证**：新 API 挂 `/api/prediction` 前缀，自动继承 `main.py` 的认证中间件。
- **前端框架**：复用 `esc/pfetch/表格样式`。

## 4. 发现的缺陷 / 兼容性风险

1. **现有标签与模型是 T+1 写死**（`build_labels` 用 `shift(-1)`；baseline/gbdt 只预测次日）——必须为每个周期独立构造 N 日前向标签，不能复用。
2. **URL 传周期 id 的坑**：`T+5` 作为 query 值会被解码成 `T 5`（`+`→空格）——已在 `mh_repository` 归一化（`" "→"+"`）修正。
3. **模型选择/训练不能接触未来**：严格模式必须按「标签成熟度」（`target_date <= base_date`）筛选样本。
4. **`data/prediction.db` 可能已存在**：迁移必须增量、可回滚、不破坏旧表/旧数据。
5. **可选 ML 依赖缺失**：本环境无 lightgbm/xgboost，ML 分周期模型本轮未启用，引擎以**价格类统计模型**为可靠主路径（诚实标注）。

## 5. 历史数据是否满足严格历史回测

- **价格类（前复权日线 OHLCV）**：满足 PIT——历史收盘价不随时间改变（前复权会随除权调整口径，存在轻微修订，属已知局限）。据此构建的「价格类统计模型」可做**严格历史模拟**。
- **基本面 / 新闻公告 / 行业成分 / ST 历史 / 指数成分 / 财报实际公告日**：**无历史版本（point-in-time）数据源**，akshare 只给当前快照。→ 严格历史模拟**不能**使用这些特征；本实现仅用价格类特征，`data_vintage_status=price_only_qfq`。

## 6. 数据不足 / 无法满足的功能（诚实声明）

- 无 PIT 基本面/新闻 → 无法实现「含基本面的严格历史回测」；相关特征在严格模式下**禁用**。
- 无历史 ST/停牌/成分逐日快照 → 涨跌停/特殊状态按「板块+历史制度版本」近似，且已有如实标注（沿用 `trading_rules` 的 `status_uncertain`）。
- 退市/幸存者偏差：当前股票池为现存标的，长期回测存在幸存者偏差（已文档标注，未解决）。
- ML（LightGBM/XGBoost）分周期模型：本环境未装依赖，**本轮未实现**，作为后续扩展（接口与占位已预留）。

详见 `POINT_IN_TIME_DATA_POLICY.md`。
