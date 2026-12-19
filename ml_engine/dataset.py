import numpy as np
import pandas as pd

MODEL_FEATURES = ["sales", "onpromotion", "is_holiday", "is_weekend", "day_of_week", "month"]
TARGET_INDEX = 0


def model_frame(df):
    dates = pd.to_datetime(df["date"]).reset_index(drop=True)

    def column(name, default):
        return df[name].to_numpy(dtype=float) if name in df else np.full(len(df), default, dtype=float)

    out = pd.DataFrame({
        "sales": column("sales", np.nan),
        "onpromotion": column("onpromotion", 0.0),
        "is_holiday": column("is_holiday", 0.0),
        "is_weekend": (dates.dt.day_of_week >= 5).to_numpy(dtype=float),
        "day_of_week": dates.dt.day_of_week.to_numpy(dtype=float),
        "month": dates.dt.month.to_numpy(dtype=float),
    }, index=pd.DatetimeIndex(dates, name="date"))
    return out[MODEL_FEATURES]


def split_sizes(n, train=0.7, val=0.15):
    n_train = int(n * train)
    n_val = int(n * val)
    return n_train, n_val


def time_split(df, train=0.7, val=0.15):
    df = df.sort_values("date") if "date" in df else df.sort_index()
    n_train, n_val = split_sizes(len(df), train, val)
    return df.iloc[:n_train], df.iloc[n_train:n_train + n_val], df.iloc[n_train + n_val:]


class StandardScaler:

    def fit(self, values):
        self.mean_ = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        self.std_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, values):
        return (values - self.mean_) / self.std_

    def inverse_target(self, scaled, index=TARGET_INDEX):
        return np.asarray(scaled) * self.std_[index] + self.mean_[index]

    def to_dict(self):
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}

    @classmethod
    def from_dict(cls, d):
        scaler = cls()
        scaler.mean_, scaler.std_ = np.array(d["mean"]), np.array(d["std"])
        return scaler


def make_windows(values, window=30, horizon=1, target_index=TARGET_INDEX):
    n = len(values) - window - horizon + 1
    if n <= 0:
        raise ValueError(f"{len(values)} gün, window={window} ve horizon={horizon} için yetersiz")
    starts = np.arange(n)
    X = values[starts[:, None] + np.arange(window)[None, :]]
    target_start = starts + window
    y = values[target_start[:, None] + np.arange(horizon)[None, :], target_index]
    return X, y, target_start


def split_windows(X, y, target_start, n_train, n_val, horizon=1):
    target_end = target_start + horizon - 1
    masks = {
        "train": target_end < n_train,
        "val": (target_start >= n_train) & (target_end < n_train + n_val),
        "test": target_start >= n_train + n_val,
    }
    return {name: (X[m], y[m], target_start[m]) for name, m in masks.items()}
