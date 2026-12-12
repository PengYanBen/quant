"""Global configuration & paths.

Reads an optional ``.env`` file at the project root into ``os.environ`` (without
overriding variables that are already set in the real environment), then exposes
typed constants. Uses ``python-dotenv`` when available, with a tiny built-in
fallback so the app still works without extra dependencies.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # project root (quant/)


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from ``path`` into os.environ (setdefault)."""
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv            # type: ignore
        load_dotenv(dotenv_path=path, override=False)
        return
    except Exception:
        pass
    # minimal fallback parser (no external dependency)
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):]
                k, _, v = line.partition("=")
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k:
                    os.environ.setdefault(k, v)
    except FileNotFoundError:
        pass


_load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "stock.db"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _as_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# ---- error-log tracking config ----
LOG_DIR = Path(os.getenv("LOG_DIR", str(BASE_DIR / "app" / "logs")))
if not LOG_DIR.is_absolute():
    LOG_DIR = (BASE_DIR / LOG_DIR).resolve()
MAX_LOG_TIME = _as_int("MAX_LOG_TIME", 3600)      # 日志保留 / 清理周期（秒）
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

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
