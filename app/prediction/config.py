"""Stage2 · T+1 价格预测模块 · 独立配置（provider/参数均可用 .env 覆盖）。

默认关闭(PREDICTION_ENABLED=0)：不挂载路由、不加载机器学习依赖、不影响主系统。
"""
import os
from pathlib import Path

_BASE = Path(__file__).resolve().parent.parent.parent  # quant/


def _s(name, default=""):
    v = os.getenv(name)
    return default if v is None or v == "" else v


def _i(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _f(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _b(name, default=False):
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# ---- 总开关与存储（文件均在 .gitignore 的 data/ 下）----
PREDICTION_ENABLED = _b("PREDICTION_ENABLED", False)
PREDICTION_DB_PATH = _s("PREDICTION_DB_PATH", str(_BASE / "data" / "prediction.db"))
PREDICTION_MODEL_DIR = _s("PREDICTION_MODEL_DIR", str(_BASE / "data" / "prediction_models"))

# ---- 历史窗口 / 样本下限（需求：尽量覆盖 5 年，不受 DEFAULT_KLINE_DAYS=400 限制）----
PREDICTION_HISTORY_DAYS = _i("PREDICTION_HISTORY_DAYS", 1500)
PREDICTION_MIN_HISTORY = _i("PREDICTION_MIN_HISTORY", 250)

# ---- Monte Carlo ----
PREDICTION_MC_SIMS = _i("PREDICTION_MC_SIMS", 10000)
# 蒙特卡洛采样窗口（用最近 N 日的经验分布；0=用全部可用历史）
PREDICTION_MC_WINDOW = _i("PREDICTION_MC_WINDOW", 0)

# ---- ML 训练优化（回测提速 / 可调；默认保持生产行为）----
PREDICTION_ML_MAX_TRAIN = _i("PREDICTION_ML_MAX_TRAIN", 1500)  # 训练样本上限(取最近N行,0=不限)
PREDICTION_ML_N_EST = _i("PREDICTION_ML_N_EST", 120)           # 每个分位模型的树数量

# ---- 选股数量（需求 10~20；放宽下限以便单票测试/演示，可用 .env 收紧）----
PREDICTION_MIN_STOCKS = _i("PREDICTION_MIN_STOCKS", 1)
PREDICTION_MAX_STOCKS = _i("PREDICTION_MAX_STOCKS", 20)

# ---- 横盘阈值：|次日收益率| <= 该值 视为横盘 ----
PREDICTION_FLAT_THRESHOLD = _f("PREDICTION_FLAT_THRESHOLD", 0.005)

# ---- 回测默认回看交易日数 ----
PREDICTION_BACKTEST_DAYS = _i("PREDICTION_BACKTEST_DAYS", 120)


def _ensure_dirs():
    try:
        Path(PREDICTION_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(PREDICTION_MODEL_DIR).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


_ensure_dirs()


def summary() -> dict:
    return {
        "enabled": PREDICTION_ENABLED,
        "db_path": PREDICTION_DB_PATH,
        "model_dir": PREDICTION_MODEL_DIR,
        "history_days": PREDICTION_HISTORY_DAYS,
        "min_history": PREDICTION_MIN_HISTORY,
        "mc_sims": PREDICTION_MC_SIMS,
        "max_stocks": PREDICTION_MAX_STOCKS,
        "flat_threshold": PREDICTION_FLAT_THRESHOLD,
    }
