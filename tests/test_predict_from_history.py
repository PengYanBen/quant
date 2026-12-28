from __future__ import annotations

import pandas as pd
import pytest

from scripts.predict_from_history import forecast_csv


def _history(periods=180):
    dates = pd.bdate_range("2025-01-01", periods=periods)
    close = 10 + (pd.Series(range(periods)) % 11) * 0.02
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close,
        "high": close + 0.08,
        "low": close - 0.08,
        "close": close,
        "volume": 1_000_000,
    })


def test_forecast_csv_as_of_ignores_future_rows(tmp_path):
    full = _history(180)
    cutoff = full["date"].iloc[149]
    future_path = tmp_path / "with_future.csv"
    truncated_path = tmp_path / "truncated.csv"
    full.to_csv(future_path, index=False)
    full.iloc[:150].to_csv(truncated_path, index=False)

    with_future = forecast_csv(str(future_path), "600000", as_of=cutoff,
                               horizon=1, mc_sims=100)
    truncated = forecast_csv(str(truncated_path), "600000",
                             horizon=1, mc_sims=100)

    assert with_future["as_of"] == cutoff
    assert with_future["rows_used"] == 150
    assert with_future["prediction"] == truncated["prediction"]
    assert "samples" not in with_future["prediction"]


def test_forecast_csv_rejects_short_history_and_bad_code(tmp_path):
    path = tmp_path / "short.csv"
    _history(59).to_csv(path, index=False)
    with pytest.raises(ValueError, match="fewer than 60"):
        forecast_csv(str(path), "600000", mc_sims=100)
    with pytest.raises(ValueError, match="6-digit"):
        forecast_csv(str(path), "60000", mc_sims=100)
