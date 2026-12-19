import numpy as np
import pandas as pd


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def mse(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def rmse(y, p):
    return float(np.sqrt(mse(y, p)))


def wape(y, p):
    total = np.sum(np.abs(y))
    return float(np.sum(np.abs(np.asarray(y) - np.asarray(p))) / total) if total else float("nan")


def all_metrics(y, p):
    return {"MAE": mae(y, p), "MSE": mse(y, p), "RMSE": rmse(y, p), "WAPE": wape(y, p)}


def baseline_predictions(series, target_idx):
    series = np.asarray(series, dtype=float)
    idx = np.asarray(target_idx)
    if idx.min() < 7:
        raise ValueError("Baseline için her hedeften önce en az 7 gün gerekli")
    cumsum = np.concatenate([[0.0], np.cumsum(series)])
    return {
        "last_value": series[idx - 1],
        "mean_7": (cumsum[idx] - cumsum[idx - 7]) / 7,
        "same_day_last_week": series[idx - 7],
    }


def compare(predictions, y_true):
    rows = {name: all_metrics(y_true, p) for name, p in predictions.items()}
    return pd.DataFrame(rows).T.sort_values("MAE")
