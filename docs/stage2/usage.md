# Stage 2 · T+1 次日价格预测模块 · 使用说明

> 面向：项目 owner / 后端运维 / 研究者。覆盖安装、配置、启用、运行、模型、对比回测、排障与局限。
> 免责声明：预测/回测结果仅供研究与学习，不构成任何投资建议；不对接真实券商。

## 1. 组成与隔离
- 代码独立于 `app/prediction/`；**默认关闭**（`PREDICTION_ENABLED=0`）：不挂载路由、不加载机器学习依赖、不影响主系统。
- 依赖单独在 `requirements-prediction.txt`（statsmodels / arch / hmmlearn / lightgbm / xgboost / scikit-learn 等）；**统计基准（Monte Carlo / ATR / naive）只需主依赖即可运行**。
- 独立存储：`data/prediction.db`（predictions / tasks / backtests / **actuals** 四表）、`data/prediction_models/`（模型产物）——均在 `.gitignore` 的 `data/` 下，不入库。

## 2. 安装
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# 如需 ARIMA/GARCH/HMM/LightGBM/XGBoost：
.venv/bin/pip install -r requirements-prediction.txt
```

## 3. 配置（.env，全部可选）
```ini
PREDICTION_ENABLED=1                 # 启用（默认 0 关闭）
# PREDICTION_DB_PATH=data/prediction.db
# PREDICTION_MODEL_DIR=data/prediction_models
PREDICTION_HISTORY_DAYS=1500         # 训练历史窗口
PREDICTION_MIN_HISTORY=250           # 最少可用样本
PREDICTION_MC_SIMS=10000             # Monte Carlo 路径数
PREDICTION_MAX_STOCKS=20             # 单次预测股票上限
PREDICTION_FLAT_THRESHOLD=0.005      # 横盘阈值(|次日收益率|)
# PREDICTION_ML_N_EST=120            # 分位模型树数（回测提速可调小）
# PREDICTION_ML_MAX_TRAIN=1500       # ML 训练样本上限（取最近 N 行）
# ---- 数据可信度门禁（P1）----
# PREDICTION_REQUIRE_QFQ=1           # 严格要求前复权；非 qfq(如新浪回退未复权)拒绝预测
# PREDICTION_MAX_STALE_DAYS=15       # 行情陈旧阈值(日历日)，data_asof 超过则拒绝
# ---- 输出质量 / 回测 ----
# PREDICTION_QUANTILE_CROSS_TOL=0.05 # 分位交叉幅度超阈值→模型标记不可用(不静默修正)
# PREDICTION_REFERENCE_MODEL=statistical_mc  # 融合优劣的“预指定独立参照”(规避选择偏差)
# PREDICTION_MIN_BACKTEST_VALID=5    # 回测有效预测少于该数→status=incomplete
# PREDICTION_MAX_BACKTEST_DAYS=250   # 回测天数上限
# PREDICTION_TASK_MAX_WORKERS=4      # 后台任务并发上限（受限线程池）
```
> 改 `.env` 后需**重启服务**。

## 4. 启用 Web
`PREDICTION_ENABLED=1` 并重启后：新增左侧导航「次日预测」，页面 `/prediction`，接口 `/api/prediction/*`。默认关闭时以上均不出现，主系统行为不变。

## 5. 使用（页面）
- 输入代码（可多只，逗号分隔）→「开始预测」→ 查看：主结果表 + 模型竞技场表 + 预测区间图。**主结果默认 = 统计基准**（页面前端已标注 `primary_model`）。
- 「模型对比回测」：输入代码 / 天数 →「运行对比回测」→ 展示各目标 verdict（预指定参照基准 vs 融合）+ 各模型 MAE 柱状图。
- 「真实值对照」：拉取次日真实 OHLC 与预测对比（**持久化**到 actuals 表）。

## 6. API
| 方法/路径 | 说明 |
|---|---|
| GET `/api/prediction/health` | 健康 / 配置摘要 |
| GET `/api/prediction/models` | 各模型可用性（依赖检测） |
| POST `/api/prediction/run` | 批量预测（后台任务）`{codes:[...], history_days?}` → `{task_id}`；codes 需 6 位数字、去重、数量在 [MIN,MAX] |
| GET `/api/prediction/task/{id}` | 任务状态 / 结果（状态含 pending/running/done/error/interrupted） |
| GET `/api/prediction/results` | 历史预测列表 |
| GET `/api/prediction/result/{id}` | 单条预测详情 |
| POST `/api/prediction/backtest/run` | 回测 / 对比 `{codes:[...], days?, mode?}`；`mode=compare` 为多模型样本外对比 + 预指定参照裁定 |
| GET `/api/prediction/backtest/results` | 回测结果列表 |
| GET `/api/prediction/actuals` | 次日真实值回填**并持久化**（按 code+asof 幂等），返回持久记录 |

示例：
```bash
curl -s -X POST localhost:8080/api/prediction/run -H 'Content-Type: application/json' \
     -d '{"codes":["600519","000858"]}'
# -> {"ok":true,"task_id":"..."}；再轮询 /api/prediction/task/{task_id}
```

## 7. 数据质量门禁（P1，重要）
预测前对行情做严格校验；**存在以下任一致命问题即拒绝预测并返回原因**（不再“带病预测”）：
- 缺必要列、非有限值(Inf/NaN)、非正价格、负成交量/成交额、OHLC 关系错误(`high<max(o,c)` 或 `low>min(o,c)`)；
- 复权口径非前复权（如东方财富失败回退到新浪未复权）；
- 数据陈旧（`data_asof` 距今天数 > `PREDICTION_MAX_STALE_DAYS`）；
- 历史样本不足（< `PREDICTION_MIN_HISTORY`）。
> 来源/复权(`source/adjust`)、是否回退(`is_fallback`)、`data_asof`、缓存年龄由 `services.get_kline` 的 `df.attrs` 提供，预测适配器读取并记录。

## 8. 模型说明（诚实）
- 统计基准：Monte Carlo（经验 OHLC 联合分布）、ATR、naive —— 自包含，无需额外依赖。**Monte Carlo 的涨/跌/横概率与价格分位均来自“施加当日涨跌停约束后的同一份模拟样本”**。
- 统计进阶：ARIMA / GARCH / EGARCH / HMM（需 statsmodels / arch / hmmlearn）。HMM 输出的 `latest_state` 为**隐状态编号**（无天然涨/跌语义），仅作参考。
- 机器学习：LightGBM / XGBoost 分位回归 P10/25/50/75/90；分位分别训练可能交叉，**交叉幅度超阈值则标记模型不可用，否则单调重排**。
- 涨跌停规则：按板块(主板10%/创业板·科创板20%/北交所30%) + 可选状态(ST/IPO/退市)统一施加于**所有**模型（统计/ML/融合）。
- 融合：**分位数点预测的静态加权（非严格分布混合）**；是否更优由样本外回测与**预指定独立基准**对照裁定，不预设更优。
- 区间为**名义 P10–P90**（尚未经共形校准为实证 80% 覆盖）；缺库/样本不足时对应模型 `available=false` 并给原因，不伪造结果。

## 9. 对比回测与报告
- 页面「模型对比回测」，或 `POST /api/prediction/backtest/run {mode:"compare"}`：同窗口 head-to-head；主对比用**各模型共同成功日期**的 MAE（P1-06，避免有效样本不同导致不公平），并报告各模型覆盖率；融合以 `PREDICTION_REFERENCE_MODEL` 为预指定参照（P1-08，规避测试集选型偏差）。
- 生成真实数据对比报告：`python3 scripts/prediction_compare_report.py`（可用 `REPORT_CODES` / `REPORT_DAYS` / `REPORT_MC` 配置）→ `docs/stage2/comparison-report.md`（**以 NMAE 为主，跨股票可比**；报告为探索性小样本）。

## 10. 自检
```bash
python3 scripts/prediction_selftest.py   # 离线合成数据；仅 FAIL 时非零退出
```
分组：**core（只装主依赖必过）** + **optional（ARIMA/GARCH/HMM/LightGBM/XGBoost，缺依赖则 SKIP 而非 FAIL）**。含 P1 回归用例（坏数据拒绝、非复权/陈旧拒绝、分位交叉、概率同源、涨跌停统一、回测透明化等）。

## 11. 任务与并发
- 预测/回测走**受限线程池**（`PREDICTION_TASK_MAX_WORKERS`），不阻塞主线程、不再无上限起线程。
- 服务启动时把上次遗留的 `pending/running` 任务标记为 `interrupted`（避免永久卡住）；前端轮询超时后可重试。

## 12. 排障
| 现象 | 排查 |
|---|---|
| `/prediction` 404 | `PREDICTION_ENABLED=1`？是否重启？ |
| 预测被拒（data_quality.reason 有内容） | 数据陈旧/非前复权/坏 OHLC/样本不足；看 `data_quality.issues` |
| 某模型 `available=false` | 对应依赖未装（见 `/api/prediction/models` 原因）、分位交叉超阈值或样本不足 |
| 回测 status=incomplete | 有效预测日 < `PREDICTION_MIN_BACKTEST_VALID`；看 `_meta.skipped` |
| 回测很慢 | LightGBM/XGBoost 逐日训练；调小 `PREDICTION_ML_N_EST` / `PREDICTION_ML_MAX_TRAIN` 或缩短天数 |

## 13. 局限（诚实）
- 仅日线口径；未做训练池 / 预测池分离、交易日历 / 停牌精细处理、除权日参考价精确对齐；短窗口 / 单股训练；结论不代表全市场。
- 涨跌停规则为“板块 + 可选状态标志”，非交易所权威逐日规则（真实 ST/IPO 状态需外部 security_status 源）。
- 融合未证明更优（见对比报告）；融合为分位点加权非分布混合；区间为名义 P10–P90。
- Stacking / 按 HMM 状态动态权重 / Brier·校准 / 滚动共形接入默认区间 / 模型训练与推理分离（持久化模型产物）/ 预测写接口鉴权：均为后续。

## 14. 免责声明
仅供研究与学习，不构成任何投资建议；预测 / 模拟不对接真实券商、不产生真实委托与资金变动。
