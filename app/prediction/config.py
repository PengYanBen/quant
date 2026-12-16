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
PREDICTION_MIN_TRAIN_SAMPLES = _i("PREDICTION_MIN_TRAIN_SAMPLES", 40)
# P1-04（增量11）：工程最低样本（上一行）之外，另设统计验证门槛（分开配置）
PREDICTION_MIN_STAT_SAMPLES = _i("PREDICTION_MIN_STAT_SAMPLES", 200)
PREDICTION_MIN_TRAIN_SPAN_DAYS = _i("PREDICTION_MIN_TRAIN_SPAN_DAYS", 60)
PREDICTION_MIN_DISTINCT_DAYS = _i("PREDICTION_MIN_DISTINCT_DAYS", 20)
PREDICTION_MAX_OUTLIER_RATIO = _f("PREDICTION_MAX_OUTLIER_RATIO", 0.2)

# ---- 增量12：每日采集调度器（P0-03）----
COLLECTOR_SCHEDULER_ENABLED = _b("COLLECTOR_SCHEDULER_ENABLED", False)
COLLECTOR_CLOSE_HOUR = _i("COLLECTOR_CLOSE_HOUR", 15)                 # 收盘小时（Asia/Shanghai）
COLLECTOR_POST_CLOSE_DELAY_SEC = _i("COLLECTOR_POST_CLOSE_DELAY_SEC", 300)  # 收盘后延迟，确保日线更新
COLLECTOR_TICK_SEC = _i("COLLECTOR_TICK_SEC", 60)                     # 调度轮询间隔
COLLECTOR_RUN_TIMEOUT_SEC = _i("COLLECTOR_RUN_TIMEOUT_SEC", 1800)     # 单次运行超时
COLLECTOR_HEARTBEAT_SEC = _i("COLLECTOR_HEARTBEAT_SEC", 5)           # 增量12.1 P0-01 后台任务最后心跳刷新间隔
COLLECTOR_LOCK_STALE_SEC = _i("COLLECTOR_LOCK_STALE_SEC", 120)       # 增量12.1 P0-01 跨机/无 pid 时锁租约
# 增量12.2 P0-01：统一预测事件时间——默认信号时刻取"收盘后采集完成"时刻（避免 15:00 与 15:05 采集矛盾）
PREDICTION_SIGNAL_TIME = _s("PREDICTION_SIGNAL_TIME", "15:05:00")
# 增量12.2 P1-01：采集 HTTP 连接/读取超时（秒）
PREDICTION_HTTP_CONNECT_TIMEOUT = _f("PREDICTION_HTTP_CONNECT_TIMEOUT", 10.0)
PREDICTION_HTTP_READ_TIMEOUT = _f("PREDICTION_HTTP_READ_TIMEOUT", 30.0)
COLLECTOR_MAX_RETRIES = _i("COLLECTOR_MAX_RETRIES", 2)               # 失败重试次数   # 增量10 C1：生产多目标训练最低样本量（不足→BLOCKED）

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
PREDICTION_MAX_BACKTEST_DAYS = _i("PREDICTION_MAX_BACKTEST_DAYS", 250)   # 回测天数上限
PREDICTION_MAX_HISTORY_DAYS = _i("PREDICTION_MAX_HISTORY_DAYS", 5000)    # 历史窗口上限
PREDICTION_MIN_BACKTEST_VALID = _i("PREDICTION_MIN_BACKTEST_VALID", 5)   # 回测有效预测最少条数(<则incomplete)

# ---- 数据可信度门禁（P1-01 / P1-02）----
# 严格要求前复权(qfq)：非 qfq 复权口径时拒绝预测（可用 .env 放宽做离线实验）
PREDICTION_REQUIRE_QFQ = _b("PREDICTION_REQUIRE_QFQ", True)
# 行情最大陈旧天数（按 data_asof 与今天比较，日历日）；0=不检查
PREDICTION_MAX_STALE_DAYS = _i("PREDICTION_MAX_STALE_DAYS", 15)

# ---- 分位数单调性（P1-05）----
# 相邻分位交叉幅度(相对现价)超过该阈值 → 判定该模型不可用（不静默修正）；以下则做单调重排
PREDICTION_QUANTILE_CROSS_TOL = _f("PREDICTION_QUANTILE_CROSS_TOL", 0.05)

# ---- 融合优劣裁定的「预指定」独立参照（P1-08：避免在测试集上挑最佳造成选择偏差）----
PREDICTION_REFERENCE_MODEL = _s("PREDICTION_REFERENCE_MODEL", "statistical_mc")
# P2-06：参照模型必须为「独立基准」，不能是 ensemble 等组合模型（否则融合与自身对比失真）。
_ALLOWED_REFERENCE_MODELS = ("statistical_mc", "atr_baseline", "naive")
PREDICTION_REFERENCE_MODEL_FALLBACK = False
if PREDICTION_REFERENCE_MODEL not in _ALLOWED_REFERENCE_MODELS:
    PREDICTION_REFERENCE_MODEL_FALLBACK = True
    PREDICTION_REFERENCE_MODEL = "statistical_mc"

# ---- 后台任务并发上限（P2-04：受限执行池，避免无上限线程）----
PREDICTION_TASK_MAX_WORKERS = _i("PREDICTION_TASK_MAX_WORKERS", 4)
PREDICTION_TASK_MAX_QUEUE = _i("PREDICTION_TASK_MAX_QUEUE", 16)   # P2-03：排队任务上限

# ---- P2-09 共形区间校准 ----
PREDICTION_CALIBRATION_MIN_SAMPLES = _i("PREDICTION_CALIBRATION_MIN_SAMPLES", 20)  # 校准最少样本
PREDICTION_CALIBRATION_ALPHA = _f("PREDICTION_CALIBRATION_ALPHA", 0.20)            # 目标区间(1-alpha=80%)
# P2-02：校准有效期（天）。过期/样本不足/模型或特征版本不符时退回名义 P10–P90 并标注 nominal_uncalibrated
PREDICTION_CALIBRATION_TTL_DAYS = _i("PREDICTION_CALIBRATION_TTL_DAYS", 30)
# P2-02/P2-04：模型版本标识（写入校准/产物 manifest，加载时比对，失配即失效）
PREDICTION_MODEL_VERSION = _s("PREDICTION_MODEL_VERSION", "v1")

# ---- P2-08 模型训练/推理分离（版本化产物缓存）----
PREDICTION_MODEL_CACHE = _b("PREDICTION_MODEL_CACHE", True)
PREDICTION_MODEL_TTL_DAYS = _i("PREDICTION_MODEL_TTL_DAYS", 5)

# ---- P2-01 数学特征注入（默认关闭；逐点拟合成本高，建议先跑 scripts/math_feature_compare.py 做样本外对比）----
PREDICTION_USE_MATH_FEATURES = _b("PREDICTION_USE_MATH_FEATURES", False)
PREDICTION_MATH_STEP = _i("PREDICTION_MATH_STEP", 20)
PREDICTION_MATH_WINDOW = _i("PREDICTION_MATH_WINDOW", 250)


# ---- P2-06 Compare 回测 ML 重训频率 ----
# 1=daily_refit（每个预测日重训，最严谨但最慢）；>1=rolling_refit（每 N 日重训一次，中间复用缓存模型）
PREDICTION_COMPARE_REFIT_INTERVAL = _i("PREDICTION_COMPARE_REFIT_INTERVAL", 1)


def _ensure_dirs():
    try:
        Path(PREDICTION_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(PREDICTION_MODEL_DIR).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


# P2-10：不再在模块导入时创建目录（避免 PREDICTION_ENABLED=0 时的启动副作用）。
# 目录在 repository.init_db()（仅预测启用并挂载 API 时调用）按需创建。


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
        "require_qfq": PREDICTION_REQUIRE_QFQ,
        "max_stale_days": PREDICTION_MAX_STALE_DAYS,
        "reference_model": PREDICTION_REFERENCE_MODEL,
        "reference_model_fallback": PREDICTION_REFERENCE_MODEL_FALLBACK,
        "task_max_workers": PREDICTION_TASK_MAX_WORKERS,
        "task_max_queue": PREDICTION_TASK_MAX_QUEUE,
    }
