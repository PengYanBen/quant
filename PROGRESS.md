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


## 2026-12-28 普通用户决策工作台 + Walk-forward 交易明细（本轮）

- [x] 审查 `/prediction` 原页面与 decision center、multi-horizon、walk-forward 数据来源；专业预测/OOS/PIT/模型制品/trace/记录/评估 DOM 全部保留到“专业分析模式”。
- [x] 新增默认普通模式：统一股票、基准日、T+1/T+2/T+3、资金和 MAE 风险口径；按决策状态→买入→卖出→收益风险→情景费用→预测图→历史验证组织。
- [x] 所有关键指标附中文术语解释和后端字段来源；词典覆盖 P10/P50/P90、MAE/RMSE、OOS/PIT、Walk-forward、qfq/Raw、覆盖率、成交率、胜率、回撤、滑点、校准等 40 项。
- [x] 买入下限未验证、TP2 未验证、卖出比例未验证、无成交胜率等均保持 BLOCKED / INSUFFICIENT_EVIDENCE / NOT_AVAILABLE；不在浏览器推算价格、股数、费用或收益。
- [x] 决策中心 API 新增可选 `base_date` 与 `horizons`；默认仍为 T+1/T+3/T+5，旧调用兼容。历史日严格截断 qfq 与 prediction events，不接入未来 OOS，并明确非归档 Strict PIT。
- [x] 新增只读 `/api/prediction/walkforward/runs`、`/report`；回放导出 orders/trades/open positions/费用/净盈亏关联明细，以及历史预测收盘与 qfq 实际收盘序列。浏览器不加载约 100 MB 的原始 details JSON。
- [x] `docs/historical_oos/summary.json` 更新为两次真实运行的混合包：600000=`hist_oos_20261228T051214Z`（raw 账本，0 成交）；600036=`hist_oos_20261227T125748Z`（旧 qfq 执行口径，24 条跨策略模拟成交）。每只股票均记录 `source_run_id` 和执行口径，不能混称为 raw 已验证。
- [x] 文档：`docs/ui/DECISION_UX_AUDIT.md` 记录原 UI 问题、字段来源、缺失证据、术语、交互和截图；`docs/historical_oos/README.md` 增加普通网页回测/预测流程、API、CSV as-of 与 Strict PIT 区别；README 与 docs 索引已加入口。
- [x] 验证：相关 pytest `45 passed`；4 个改动 JS 均通过 `node --check`；`/prediction` HTTP 200；Chrome CDP 验证周期切换、600036 交易行、术语/来源弹窗、专业模式、历史预测图和 390px 无整页横向溢出，控制台无异常。项目无 npm/Vite/Webpack 构建链，因此没有 `npm run build`。
- 后续限制：当前 qfq 仍非归档 Strict PIT；买入下限、TP2 触达验证和卖出比例仍未建立；券商真实费用/成交、盘口排队、市场冲击未接入；成交样本过少，不能宣称策略盈利。全量 Windows `pytest tests` 本次在早期被 `KeyboardInterrupt` 中断，并观察到 `time.tzset` 平台兼容失败，因此未宣称全量通过；本轮以完整通过的相关 45 项测试为准。
