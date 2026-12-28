# Build Progress (survives context refreshes)

## Env confirmed
- Python 3.11, akshare 1.20.76, pandas 3.1.2, numpy 2.4.6, fastapi, uvicorn, jinja2
- Project root: /root/workspace/stock-analyzer
- Direct eastmoney kline WORKS: https://push2his.eastmoney.com/api/qt/stock/kline/get
  fields2 = f51..f61 => date,open,close,high,low,volume,amount,amplitude,pct_chg,change,turnover
- push2 clist spot rate-limits under hammering -> cache aggressively, retry/backoff
- Working akshare feeds: stock_fhps_em, stock_lhb_detail_em, stock_dzjy_mrmx, stock_hot_rank_em,
  stock_financial_analysis_indicator, stock_comment_em, stock_zh_valuation_baidu, stock_zh_a_hist_em
- Renamed: stock_zh_a_hist_em, stock_fund_flow_individual_hist_em, stock_fund_flow_individual_rank_em,
  stock_fund_flow_sector_rank_em, stock_fund_flow_concept_hist_em, stock_fund_flow_sector_hist_em

## Architecture decisions
- Backend: FastAPI + Jinja2 + uvicorn
- Cache: SQLite via pandas.to_sql, generic cache module with TTL meta table
- K-line: direct eastmoney push2his (reliable)
- Feeds: akshare wrappers, cached
- Indicators/patterns/strategies: pure pandas/numpy (no talib)

## Status
- [x] probe akshare
- [ ] config/cache/em_client  <-- in progress
- [ ] indicators (32)
- [ ] patterns (61) + signals
- [ ] chip CYQ + strategies + backtest
- [ ] fetchers + services
- [ ] FastAPI main + api
- [ ] frontend
- [ ] auto-trade framework
- [ ] e2e test + screenshots + README

## Update (after services/trading)
- services.py, trading.py written. Core analysis all tested OK with cached data.
- Live network currently THROTTLED (kline RemoteDisconnected). Strategy: patience + background seed from cache.
- test_kline table has REAL 600000 (6447 rows) -> copy to kline_600000_daily_qfq for reliable demo.
- NEXT: main.py + templates + static, then seed cache, then launch+screenshot.

## 2026-12-28 历史 OOS 回放收尾

- [x] 新增 `app/prediction/research/historical_oos.py` 与 `scripts/run_historical_oos_replay.py`：walk-forward 样本、共同日期准确率、目标 high/low/close 区间指标、因果 MAE p50/p75/p90/p95、决策与共用现金组合回放。
- [x] 修正最大回撤以初始资金为基准；补齐跳过成交、成本、T+1 退出等回归测试。
- [x] 回放默认结束日改为运行当天（北京时间）；决策缓存键加入评估起点、资金、风险参数和版本，避免跨窗口复用。
- [x] 新增只读工具 `scripts/predict_from_history.py`：从 `qfq.csv` 按 `--as-of` 截断并执行 T+N 统计 MC 预测，不写生产数据库。
- [x] 已生成 `600000`、`600036` 真实数据报告；泄漏检查通过、OHLC/日历检查通过。成交样本极少，不能据此宣称策略盈利。
- [x] 使用文档：`docs/historical_oos/README.md`；README、docs 索引和历史预测模式文档已加入口。
- 验证：历史回放/MAE 接线测试 `15 passed`；离线预测新增测试 `2 passed`。完整 `pytest tests` 为 `1202 passed, 3 failed`，3 个失败均为旧测试在 Windows 使用 `time.tzset()` 或 `fork` 的平台不兼容，与本次改动无关。
- 后续限制：当前 qfq 不是归档数据版本；组合未模拟分红送转现金事件、盘口排队和市场冲击；卖出分批比例仍 BLOCKED；需扩展更多股票和独立时间窗后再评价泛化能力。
