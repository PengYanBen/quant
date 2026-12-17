# 开发环境搭建说明（已在本机 arm64 验证）

> 本文件记录本仓库在本机（Linux / arm64 / Python 3.11.16）上已搭好的开发环境与运行方式。

## 1. 环境位置

- 虚拟环境：`quant/.venv`（Python 3.11.16）
- 依赖数量：116 个包，占用约 1.6G
- PyPI 镜像：华为云 `mirrors.huaweicloud.com`（已全局配置）

激活：

```bash
cd /root/workspace/quant
source .venv/bin/activate
```

## 2. 三层依赖（均已安装）

| 层 | 文件 | 用途 | 关键包 |
|---|---|---|---|
| 主依赖 | requirements.txt | Web 后端 / 行情 / 指标 | fastapi 0.168.1、uvicorn 0.57.0、akshare 1.20.78、pandas 3.1.2、numpy 2.4.6、TA-Lib 0.8.4 |
| 机器学习（ML） | requirements-prediction.txt | 价格预测模型 | statsmodels 0.15.0、arch 9.0.0、hmmlearn 0.3.3、lightgbm 4.7.0、xgboost 3.2.0、scikit-learn 1.9.1 |
| 智能体（可选） | requirements-agent.txt | LLM 选股 Agent（默认关闭） | langchain 1.6.0、langgraph 1.3.3、deepagents 0.7.49 |

测试额外依赖：`pytest 9.2.0`、`httpx 0.29.0`。

## 3. 验证结果（已跑通）

- ML 离线自检：`python scripts/prediction_selftest.py` → **PASS=82 FAIL=0 SKIP=0**（ARIMA/GARCH/EGARCH/HMM/LightGBM/XGBoost/融合全部可用，无跳过）
- 全量测试：`PREDICTION_ENABLED=1 python -m pytest tests/ -q` → **499 passed**
- 真实服务启动：`/api/health`、`/api/prediction/health`、首页 `/` 均返回 200

## 4. 常用命令

```bash
# 跑测试
source .venv/bin/activate
python scripts/prediction_selftest.py                 # ML 自检（合成数据，不联网）
PREDICTION_ENABLED=1 python -m pytest tests/ -q        # 全量单测

# 启动 Web 服务（默认 http://127.0.0.1:8080，端口占用自动换）
bash run.sh
# 或：python -m app.server --host 127.0.0.1 --port 8080

# 启用「T+1 预测 / 多周期预测」页面与 /api/prediction/*：
cp .env.example .env      # 首次
# 然后编辑 .env 把 PREDICTION_ENABLED=1，重启服务
```

## 5. 架构速览

```
浏览器 → FastAPI(app/main.py) → 路由 → services 编排 → em_client/fetchers 抓取 → cache(SQLite)
                                              → indicators / signals / patterns / chip / strategies 计算
预测模块 app/prediction/（默认关闭，PREDICTION_ENABLED=1 才挂载 /api/prediction/* 与 /prediction 页）：
  models/runner.py   统一运行所有模型 + 统一涨跌停裁剪(finalize) + 融合
    ├ statistical/baseline.py   Monte Carlo / ATR / naive
    ├ statistical/advanced.py   ARIMA / GARCH / EGARCH / HMM
    ├ machine_learning/gbdt.py  LightGBM / XGBoost 分位回归(P10/25/50/75/90)
    └ ensemble/ensemble.py      静态/样本级融合
  feature_engineering.py  特征与标签；strict_pit_gate / pit_validation  历史时点(PIT)严格校验
  decision/               买卖决策引擎（多周期选择/买入/卖出/风险/解释）
```

## 6. 注意事项

- **联网数据**：行情/财务数据来自东方财富与 akshare；高频访问会被限流，系统自动回退缓存。离线仅自检可用（合成数据）。
- **ML 首次训练较慢**：LightGBM/XGBoost 是"按需训练 + 版本化缓存"（`data/prediction_models/`），首次点击会训练，之后命中缓存。
- **数据/模型落盘目录**（已被 .gitignore 忽略）：`data/stock.db`、`data/prediction.db`、`data/prediction_models/`。
- **TA-Lib**：0.8.4 为预编译 wheel，已自带底层 C 库，无需另装。
- 升级依赖后如遇 xgboost 分位目标不兼容，会 fail-closed 报错（不会用平方误差冒充分位模型）。
