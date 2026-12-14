"""P2-01 交付：比较「纯技术特征 GBDT」vs「技术 + 数学特征 GBDT」的样本外表现。

目的：验证把 ARIMA/GARCH/EGARCH/HMM 因果滚动特征注入 ML 是否有样本外增益。
做法：一次构造因果数学特征表(严格滚动、无未来泄漏)，时间序 70/30 拆分训练/测试，
      分别用 LightGBM 预测 T+1 收盘对数收益，比较测试集 MAE。

P2-07：默认要求真实前复权数据（eastmoney/tencent qfq），不回退 synthetic。
       --allow-synthetic 显式允许合成数据（仅用于离线快速验证流程）。

用法:
  python scripts/math_feature_compare.py --code 600519           # 真实前复权（默认）
  python scripts/math_feature_compare.py --code 600519 --rows 520 --step 50
  python scripts/math_feature_compare.py --allow-synthetic       # 合成数据（需显式声明）
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def synth(n=520, seed=11):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0004, 0.018, n)
    close = 50.0 * np.exp(np.cumsum(ret))
    o = close * (1 + rng.normal(0, 0.004, n))
    h = np.maximum(o, close) * (1 + np.abs(rng.normal(0, 0.007, n)))
    l = np.minimum(o, close) * (1 - np.abs(rng.normal(0, 0.007, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame({
        "date": dates, "open": o, "high": h, "low": l, "close": close,
        "volume": vol, "amount": close * vol,
        "pct_chg": pd.Series(close).pct_change().fillna(0).values * 100,
    })


def build_df(args):
    """P2-07：默认要求真实前复权数据；--allow-synthetic 才回退合成。"""
    if args.code:
        try:
            from app import services
            df = services.get_kline(args.code, days=args.rows)
            if df is not None and len(df) > 260:
                meta = dict(getattr(df, "attrs", {}) or {})
                src = str(meta.get("source") or "")
                adj = str(meta.get("adjust") or "")
                # P2-07：接受 eastmoney/tencent qfq 作为可信真实数据源
                if src in ("eastmoney", "tencent") and adj == "qfq":
                    return df.reset_index(drop=True), True, None
                return None, False, ("真实数据源不可信(source=%s, adjust=%s)；"
                                     "需 eastmoney/tencent qfq" % (src, adj))
        except Exception as e:
            return None, False, "获取真实数据失败: %s: %s" % (type(e).__name__, e)
    if not args.allow_synthetic:
        return None, False, ("未提供 --code 且未 --allow-synthetic；"
                             "默认要求真实前复权数据，不回退合成")
    return synth(args.rows), False, None


def main():
    ap = argparse.ArgumentParser(
        description="比较纯技术特征 vs 技术+数学特征的 GBDT 样本外表现")
    ap.add_argument("--code", default="",
                    help="股票代码（6位数字）；提供时使用真实前复权数据")
    ap.add_argument("--rows", type=int, default=520,
                    help="数据行数（默认 520）")
    ap.add_argument("--step", type=int, default=50,
                    help="数学特征滚动步长（默认 50）")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="允许使用合成数据（默认拒绝，需真实前复权数据）")
    args = ap.parse_args()

    from app.prediction import feature_engineering as fe
    from app.prediction.models import math_features as mf

    df, is_real, err = build_df(args)
    if df is None:
        print(json.dumps({"error": err or "数据不可用"}, ensure_ascii=False))
        return
    df = df.reset_index(drop=True)

    feats_pure = fe.build_features(df, include_math=False)
    try:
        mathdf = mf.build_math_features(df, step=args.step, window=250)
    except Exception as e:
        print(json.dumps({"skipped": "math features failed: %s" % e}, ensure_ascii=False))
        return
    feats_aug = pd.concat([feats_pure, mathdf], axis=1)
    labels = fe.build_labels(df)

    y = labels["y_close"].values
    valid = np.where(np.isfinite(y))[0]
    if valid.size < 150:
        print(json.dumps({"skipped": "insufficient rows", "valid": int(valid.size)}, ensure_ascii=False))
        return
    split = int(len(df) * 0.7)
    tr = valid[valid < split]
    te = valid[valid >= split]
    if len(tr) < 120 or len(te) < 30:
        print(json.dumps({"skipped": "train/test insufficient", "n_tr": int(len(tr)), "n_te": int(len(te))}, ensure_ascii=False))
        return

    try:
        import lightgbm as lgb
    except Exception:
        print(json.dumps({"skipped": "lightgbm 未安装"}, ensure_ascii=False))
        return

    res = {}
    for name, F in (("pure_technical", feats_pure), ("technical_plus_math", feats_aug)):
        X = F.values.astype(float)
        m = lgb.LGBMRegressor(objective="regression", n_estimators=120, num_leaves=15,
                              learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              random_state=42, verbosity=-1)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        mae = float(np.mean(np.abs(pred - y[te])))
        res[name] = {"oos_mae_logret": round(mae, 6), "n_train": int(len(tr)),
                     "n_test": int(len(te)), "n_features": int(F.shape[1])}

    # 数学特征是否真的非全 NaN（有效性）
    math_nonnull = int(mathdf.dropna(how="all").shape[0]) if not mathdf.empty else 0
    res["_meta"] = {"rows": int(len(df)), "split": int(split), "step": args.step,
                    "math_cols": list(mf.MATH_FEATURE_COLUMNS),
                    "math_nonnull_rows": math_nonnull,
                    "data": "real(%s)" % args.code if is_real else "synth",
                    "note": "样本外 MAE（T+1 收盘对数收益）；越小越好；对比仅单窗口示意，非统计结论"}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
