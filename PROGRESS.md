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
