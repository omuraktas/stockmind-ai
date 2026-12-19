import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_engine import analytics, dataset, evaluation, features, inventory, predictor


def make_series(n=40, stores=(1,)):
    frames = []
    for s in stores:
        frames.append(pd.DataFrame({
            "date": pd.date_range("2017-01-01", periods=n),
            "store_nbr": s, "family": "A",
            "sales": np.arange(n, dtype=float) + 100 * s,
            "onpromotion": 0, "is_holiday": 0, "is_event": 0,
        }))
    return pd.concat(frames, ignore_index=True)


def test_lag_and_rolling_use_only_past():
    df = features.build_features(make_series(), dropna=False)
    row = df.iloc[35]
    assert row["lag_7"] == 128 and row["lag_30"] == 105
    assert row["rolling_mean_7"] == np.mean(np.arange(128, 135))  
    assert row["rolling_mean_30"] == np.mean(np.arange(105, 135))
    assert row["is_weekend"] == (row["day_of_week"] >= 5)


def test_lags_do_not_cross_series():
    df = features.build_features(make_series(stores=(1, 2)), dropna=False)
    store2 = df[df["store_nbr"] == 2].reset_index(drop=True)
    assert store2.loc[:6, "lag_7"].isna().all()  
    assert store2.loc[7, "lag_7"] == 200


def test_windows_and_split():
    values = np.arange(100, dtype=float)[:, None]
    X, y, t = dataset.make_windows(values, window=30, horizon=1)
    assert X.shape == (70, 30, 1) and y[0, 0] == 30 and X[0, -1, 0] == 29
    n_train, n_val = dataset.split_sizes(100)
    parts = dataset.split_windows(X, y, t, n_train, n_val)
    assert parts["train"][2].max() < n_train
    assert parts["val"][2].min() >= n_train and parts["val"][2].max() < n_train + n_val
    assert parts["test"][2].min() >= n_train + n_val


def test_scaler_uses_train_statistics_and_round_trips():
    values = np.array([[1.0, 5.0], [3.0, 5.0], [100.0, 7.0]])
    scaler = dataset.StandardScaler().fit(values[:2])
    assert scaler.mean_.tolist() == [2.0, 5.0] and scaler.std_[1] == 1.0  
    restored = dataset.StandardScaler.from_dict(scaler.to_dict())
    assert restored.inverse_target(scaler.transform(values)[:, 0]).tolist() == [1.0, 3.0, 100.0]


def test_model_frame_defaults_for_future_days():
    frame = dataset.model_frame(pd.DataFrame({"date": ["2017-01-07"]}))  
    assert list(frame.columns) == dataset.MODEL_FEATURES
    assert np.isnan(frame["sales"].iloc[0]) and frame["is_weekend"].iloc[0] == 1


def test_metrics_and_baselines():
    assert evaluation.wape([10, 0, 10], [8, 1, 12]) == pytest.approx(5 / 20)
    assert evaluation.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    series = np.arange(20, dtype=float)
    preds = evaluation.baseline_predictions(series, np.array([10, 15]))
    assert preds["last_value"].tolist() == [9, 14]
    assert preds["mean_7"].tolist() == [6, 11]
    assert preds["same_day_last_week"].tolist() == [3, 8]


def test_recursive_forecast_feeds_predictions_back():
    class Result:
        def __init__(self, value):
            self.value = value

        def numpy(self):
            return self.value

    class AddOne:  
        def __call__(self, x, training=False):
            return Result(x[:, -1:, 0] + 1)

    scaler = dataset.StandardScaler().fit(np.zeros((2, len(dataset.MODEL_FEATURES))))
    history = dataset.model_frame(pd.DataFrame({"date": pd.date_range("2017-01-01", periods=3), "sales": [5, 6, 7]}))
    future = predictor.future_frame(history.index[-1], 3)
    preds = predictor.recursive_forecast(AddOne(), scaler.transform(history.to_numpy()), future, scaler)
    assert preds.tolist() == [8, 9, 10]


def test_seasonal_naive_and_model_key():
    history = make_series(14)
    out = predictor.seasonal_naive_forecast(history, 10)
    assert out["predicted_sales"].tolist() == list(np.resize(history["sales"].to_numpy()[-7:], 10))
    assert predictor.model_key(44, "GROCERY I") == "store44_grocery_i"


def test_stockout_date():
    forecast = pd.Series([3.0, 3, 3, 3], index=pd.date_range("2017-08-16", periods=4))
    assert inventory.stockout_date(10, forecast) == pd.Timestamp("2017-08-19")
    assert inventory.stockout_date(100, forecast) is None
    assert inventory.stockout_date(0, forecast) == pd.Timestamp("2017-08-16")
    assert inventory.stockout_date(0, forecast * 0) is None  


def test_stockout_report_and_demo_inventory():
    inv = inventory.generate_demo_inventory(make_series(60))
    assert list(inv.columns) == inventory.INVENTORY_COLUMNS
    inv.loc[0, ["current_stock", "incoming_stock", "reserved_stock", "lead_time"]] = [10, 5, 3, 5]
    forecast = pd.Series(4.0, index=pd.date_range("2017-03-02", periods=30))
    report = inventory.stockout_report(inv, {"A": forecast})
    row = report.iloc[0]
    assert row["available_stock"] == 12 and row["days_until_stockout"] == 3
    assert row["stockout_before_lead_time"]


def test_analytics_run_all():
    df = make_series(400, stores=(1, 2))
    df["onpromotion"] = (df.index % 5 == 0).astype(int)
    results = analytics.run_all(df)
    assert set(results) == set(analytics.ANALYSES)
    assert results["store_performance"]["store_nbr"].iloc[0] == 2
    assert results["top_families"]["share"].sum() == pytest.approx(1)
