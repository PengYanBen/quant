# Stage 2 · T+1 次日价格预测模块 · 使用说明

> 面向：项目 owner / 后端运维 / 研究者。覆盖安装、配置、启用、运行、模型、对比回测、排障与局限。
> 免责声明：预测/回测结果仅供研究与学习，不构成任何投资建议；不对接真实券商。

## 1. 组成与隔离
- 代码独立于 `app/prediction/`；**默认关闭**（`PREDICTION_ENABLED=0`）：不挂载路由、不加载机器学习依赖、不影响主系统。
- 依赖单独在 `requirements-prediction.txt`（statsmodels / arch / hmmlearn / lightgbm / xgboost / scikit-learn 等）；**统计基准（Monte Carlo / ATR / naive）只需主依赖即可运行**。
- 独立存储：`data/prediction.db`（预测 / 任务 / 回测记录）、`data/prediction_models/`（模型产物）——均在 `.gitignore` 的 `data/` 下，不入库。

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
```
> 改 `.env` 后需**重启服务**。

## 4. 启用 Web
`PREDICTION_ENABLED=1` 并重启后：新增左侧导航「次日预测」，页面 `/prediction`，接口 `/api/prediction/*`。默认关闭时以上均不出现，主系统行为不变。

## 5. 使用（页面）
- 输入代码（可多只，逗号分隔）→「开始预测」→ 查看：主结果表 + 模型竞技场表 + 预测区间图。
- 「模型对比回测」：输入代码 / 天数 →「运行对比回测」→ 展示各目标 verdict + 各模型 MAE 柱状图。
- 「真实值对照」：拉取次日真实 OHLC 与预测对比。

## 6. API
| 方法/路径 | 说明 |
|---|---|
| GET `/api/prediction/health` | 健康 / 配置摘要 |
| GET `/api/prediction/models` | 各模型可用性（依赖检测） |
| POST `/api/prediction/run` | 批量预测（后台任务）`{codes:[...], history_days?}` → `{task_id}` |
| GET `/api/prediction/task/{id}` | 任务状态 / 结果 |
| GET `/api/prediction/results` | 历史预测列表 |
| GET `/api/prediction/result/{id}` | 单条预测详情 |
| POST `/api/prediction/backtest/run` | 回测 / 对比 `{codes:[...], days?, mode?}`；`mode=compare` 为多模型样本外对比 + 数据裁定 |
| GET `/api/prediction/backtest/results` | 回测结果列表 |
| GET `/api/prediction/actuals` | 次日真实值回填对照 |

示例：
```bash
curl -s -X POST localhost:8080/api/prediction/run -H 'Content-Type: application/json' \
     -d '{"codes":["600519","000858"]}'
# -> {"ok":true,"task_id":"..."}；再轮询 /api/prediction/task/{task_id}
```

## 7. 模型说明（诚实）
- 统计基准：Monte Carlo（经验 OHLC 联合分布）、ATR、naive —— 自包含，无需额外依赖。
- 统计进阶：ARIMA / GARCH / EGARCH / HMM（需 statsmodels / arch / hmmlearn）。
- 机器学习：LightGBM / XGBoost 分位回归 P10/25/50/75/90（需 lightgbm / xgboost）。
- 融合：静态加权；**是否更优由样本外回测数据裁定，不预设更优**。真实数据小样本对比显示融合尚未证明优于最佳独立模型 → 保留独立模型。
- 缺库 / 样本不足时对应模型 `available=false` 并给原因，不伪造结果。

## 8. 对比回测与报告
- 页面「模型对比回测」，或 `POST /api/prediction/backtest/run {mode:"compare"}`：同窗口 head-to-head（MAE / Pinball / 覆盖率），给出「融合是否更优」结论。
- 生成真实数据对比报告：`.venv/bin/python scripts/prediction_compare_report.py`（可用 `REPORT_CODES` / `REPORT_DAYS` / `REPORT_MC` 环境变量配置）→ `docs/stage2/comparison-report.md`。

## 9. 自检
```bash
.venv/bin/python scripts/prediction_selftest.py   # 离线合成数据，PASS/FAIL，非零退出即有失败
```

## 10. 排障
| 现象 | 排查 |
|---|---|
| `/prediction` 404 | `PREDICTION_ENABLED=1`？是否重启？ |
| 某模型 `available=false` | 对应依赖未装（见 `/api/prediction/models` 原因）或样本不足 |
| 回测很慢 | LightGBM/XGBoost 逐日训练；调小 `PREDICTION_ML_N_EST` / `PREDICTION_ML_MAX_TRAIN` 或缩短天数 |
| 数据不可用 | 该股缓存 / 上游缺失；预测会拒绝并说明原因 |

## 11. 局限
- 仅日线口径；未做训练池 / 预测池分离、交易日历 / 停牌精细处理；短窗口 / 单股训练；结论不代表全市场。
- 融合未证明更优（见对比报告）；Stacking / 动态权重 / Brier / 校准 / 滚动共形为后续。

## 12. 免责声明
仅供研究与学习，不构成任何投资建议；预测 / 模拟不对接真实券商、不产生真实委托与资金变动。
