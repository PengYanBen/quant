"""P2-01 交付：比较「纯技术特征 GBDT」vs「技术 + 数学特征 GBDT」的样本外表现。

目的：验证把 ARIMA/GARCH/EGARCH/HMM 因果滚动特征注入 ML 是否有样本外增益。
做法：一次构造因果数学特征表(严格滚动、无未来泄漏)，时间序 70/30 拆分训练/测试，
      分别用 LightGBM 预测 T+1 收盘对数收益，比较测试集 MAE。

用法:
  python scripts/math_feature_compare.py                 # 默认合成数据(离线、快)
  python scripts/math_feature_compare.py --code 600519    # 有网络时用真实前复权历史
  python scripts/math_feature_compare.py --rows 520 --step 50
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
    if args.code:
        try:
            from app import services
            df = services.get_kline(args.code, days=args.rows)
            if df is not None and len(df) > 260 and bool((getattr(df, "attrs", {}) or {}).get("source") == "eastmoney"):
                return df.reset_index(drop=True), True
        except Exception:
            pass
    return synth(args.rows), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="")
    ap.add_argument("--rows", type=int, default=520)
    ap.add_argument("--step", type=int, default=50)
    args = ap.parse_args()

    from app.prediction import feature_engineering as fe
    from app.prediction.models import math_features as mf

    df, is_real = build_df(args)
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
