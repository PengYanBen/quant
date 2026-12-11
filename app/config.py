"""Global configuration & paths."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # stock-analyzer/
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "stock.db"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Eastmoney rate control
EM_MIN_INTERVAL = float(os.getenv("EM_MIN_INTERVAL", "0.35"))   # seconds between EM calls
EM_MAX_RETRY = int(os.getenv("EM_MAX_RETRY", "4"))
EM_COOKIE = os.getenv("EAST_MONEY_COOKIE", "")                   # optional anti-throttle cookie
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/122.0 Safari/537.36")

# Cache TTLs (seconds)
TTL_SPOT = 60 * 10            # realtime spot list
TTL_KLINE = 60 * 60 * 6       # kline per stock
TTL_FEED = 60 * 60 * 6        # generic feeds
TTL_STATIC = 60 * 60 * 24     # boards / stock list

DEFAULT_KLINE_DAYS = 400      # how many bars to fetch by default
