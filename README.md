# InStock · A股智能分析系统

一个面向 A 股（沪深京）的 **Web 股票分析系统**，参考 [myhhub/stock](https://github.com/myhhub/stock) 的功能设计，数据基于 [akshare](https://github.com/akfamily/akshare) 与东方财富，技术指标/筹码/选股回测用 pandas + numpy（形态识别用 TA-Lib）。界面参考通达信/同花顺的操作习惯，PC / 平板 / 手机自适应。

> 仅供学习与研究，不构成投资建议。股市有风险，投资需谨慎。

---

## 一、快速开始

```bash
cd stock-analyzer
pip install -r requirements.txt
bash run.sh            # 默认 http://0.0.0.0:8080，端口占用会自动换端口
```

浏览器打开 `http://<主机>:8080/` 即可。首次打开某个页面时，系统按需抓取并缓存数据，之后秒开。

> 数据依赖东方财富接口。若短时间访问过频会被临时限流，系统会自动回退到本地缓存并标注「缓存」。建议配置环境变量 `EAST_MONEY_COOKIE` 提升稳定性，或通过 `EM_MIN_INTERVAL`（默认 0.35s）调大请求间隔。

---

## 二、功能一览

| 模块 | 说明 | 页面 |
|---|---|---|
| 市场仪表盘 | 涨跌家数、涨跌停、涨幅榜、核心自选池 | `/` |
| K线技术分析 | K线+MA/BOLL、成交量、可切换副图指标、买卖信号、K线形态、筹码分布 | `/kline` |
| 智能选股 | 基本面/行情筛选 + 技术策略扫描 + 买卖信号扫描 | `/screen` |
| 策略回测 | 11 种选股策略一键回测（胜率/平均收益/最大盈亏/交易明细） | `/strategies` |
| 每日数据 | 分红配送、龙虎榜、大宗交易、行业/概念资金流、涨停、ETF、人气、千股千评、板块等 | `/data` |
| 模拟交易 | 模拟盘下单与交易日志、自动打新时间提醒（仅模拟，不对接真实券商） | `/trade` |

### 技术指标（32 类，纯 pandas/numpy 实现，公式对齐通达信/同花顺习惯）
MACD、KDJ、BOLL、TRIX/TRMA、CR、SMA、RSI、VR/MAVR、ROC、DMI(+DI/-DI/DX/ADX/ADXR)、W&R、CCI、TR/ATR、DMA/AMA、OBV、SAR、PSY、BRAR、EMV、BIAS、TEMA、MFI、VWMA、PPO、WT、Supertrend、DPO、VHF、RVI、FI、ENE、STOCHRSI。

### K线形态（61 种）
基于 TA-Lib 的 61 个 `CDL*` 函数，一一对应「两只乌鸦、三只乌鸦、晨星、暮星、锤头、射击之星、吞噬、孕线、十字星……」等 61 个中文形态，输出 `买入信号 / 未出现 / 卖出信号`。

### 买卖研判
按指标阈值给出建议（KDJ/RSI/CCI/CR/WR/VR）：
- KDJ 超买(K>80 且 D>70 且 J>90)→卖出；超卖(K<20 且 D<30)→买入
- RSI6 ≥90 严重超买→卖出，≤10 严重超卖→买入（80/20 为普通超买超卖）
- CCI >+100 超买→卖出，<-100 超卖→买入
- CR <40 建仓；W&R ≤20 见顶卖出、≥80 见底买入；VR 40–70 买进、160–450 获利了结

### 筹码分布 (CYQ)
对最近 N 个交易日（默认 210 天，可调）按换手衰减计算各价位持仓占比，输出：获利比例、平均成本、90% 成本区间、70% 成本区间、集中度，并绘制价格—占比分布图。

### 选股策略（11 种）+ 模板
放量上涨、均线多头、停机坪、回踩年线、突破平台、无大幅回撤、海龟交易法则、高而窄的旗形、放量跌停、低 ATR 成长、股票基本面选股（PE≤20 且>0、PB≤10、ROE≥15）。

---

## 三、项目结构

```
stock-analyzer/
├── app/
│   ├── config.py        # 配置：路径、限流间隔、缓存 TTL
│   ├── cache.py         # SQLite 缓存层（DataFrame 存表 + TTL 元数据）
│   ├── em_client.py     # 东方财富直连客户端（K线/实时快照，限流+重试+backoff）
│   ├── indicators.py    # 32 个技术指标（pandas/numpy）
│   ├── patterns.py      # 61 个 K 线形态（TA-Lib CDL*）
│   ├── signals.py       # 买卖信号规则
│   ├── chip.py          # 筹码分布 CYQ
│   ├── strategies.py    # 11 个选股策略 + 回测引擎 + 策略模板
│   ├── fetchers.py      # 每日数据源注册表（可扩展）
│   ├── services.py      # 编排层：抓取/缓存/分析/选股
│   ├── trading.py       # 模拟交易 + 交易日志 + 打新提醒
│   └── main.py          # FastAPI 应用：页面 + REST API
├── web/
│   ├── templates/       # Jinja2 页面（base/index/kline/screen/strategies/data/trade）
│   └── static/          # app.css / app.js
├── data/stock.db        # SQLite（自动创建）
├── requirements.txt
└── run.sh
```

### REST API 速览
`/api/analyze`（K线+指标+信号+形态+筹码）、`/api/kline`、`/api/signal`、`/api/chip`、`/api/patterns`、
`/api/market/overview`、`/api/screen/fundamental`、`/api/screen/technical`、`/api/signal_scan`、
`/api/backtest`、`/api/feed/{key}`、`/api/search`、`/api/trade/*`。

---

## 四、扩展指南

**新增一个「每日数据」抓取方法**（例如你关注的某类数据）：
```python
# app/fetchers.py 末尾追加
@register_feed("my_feed", "我的关注数据", "basic", ttl=3600)
def fetch_my_feed(**kw):
    import akshare as ak
    return ak.某接口(...)      # 返回 DataFrame 即可
```
刷新 `/data` 页面即出现新标签，自动带缓存与容错。

**新增一个选股策略**：
```python
# app/strategies.py 末尾追加
@register
class MyStrategy(Strategy):
    key, name, desc = "my_strategy", "我的策略", "一句话说明"
    def evaluate(self, df, funda=None):
        # df: 含 open/high/low/close/volume/amount/pct_chg/turnover 的 DataFrame
        ok = ...            # 返回是否命中
        return self._match(ok, "命中说明")
```
`/screen` 与 `/strategies` 页面自动出现该策略，可直接回测。

**新增指标**：在 `indicators.py` 加函数并加入 `compute_all()` 字典即可；前端副图下拉可选用。

---

## 五、数据与稳定性说明

- 所有数据先落 SQLite 缓存，UI 优先读缓存，抓取失败自动回退到最近一次缓存（标注「缓存」）。
- 东方财富对高频请求有限流；系统内置请求间隔 `EM_MIN_INTERVAL`、重试指数退避、可选 Cookie。
- 分红/龙虎榜/大宗交易/财务/人气等来自 akshare 的封装接口；K线与实时快照走东方财富直连（更稳）。
- 首次预热度：可运行 `python3 /tmp/seed.py` 之类的脚本，把自选池 K 线批量缓存，之后选股/回测秒开。

## 六、免责声明

本系统仅用于学习与研究，所有指标、信号、策略、回测结果仅供参考，**不构成任何投资建议**。模拟交易模块不对接真实券商、不产生真实委托与资金变动。据此操作风险自负。
