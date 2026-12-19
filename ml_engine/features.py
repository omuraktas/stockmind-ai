SERIES_KEYS = ["store_nbr", "family"]
LAGS = (7, 14, 30)
FEATURE_COLUMNS = [
    "day_of_week", "month", "is_weekend", "is_holiday", "promotion",
    "lag_7", "lag_14", "lag_30", "rolling_mean_7", "rolling_mean_30", "rolling_std_7",
]


def add_calendar_features(df):
    df = df.copy()
    df["day_of_week"] = df["date"].dt.day_of_week.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")
    return df


def add_lag_features(df, keys=SERIES_KEYS, col="sales"):
    df = df.sort_values([*keys, "date"]).copy()
    groups = df.groupby(keys, observed=True)[col]
    for lag in LAGS:
        df[f"lag_{lag}"] = groups.shift(lag)

    past = groups.shift(1)
    past_groups = past.groupby([df[k] for k in keys], observed=True)

    def rolling(window, stat):
        return past_groups.transform(lambda s: getattr(s.rolling(window, min_periods=window), stat)())

    df["rolling_mean_7"] = rolling(7, "mean")
    df["rolling_mean_30"] = rolling(30, "mean")
    df["rolling_std_7"] = rolling(7, "std")
    return df


def build_features(df, dropna=True):
    df = add_lag_features(add_calendar_features(df))
    df["promotion"] = df["onpromotion"]
    if "is_holiday" not in df:
        df["is_holiday"] = 0
    if dropna:
        df = df.dropna(subset=FEATURE_COLUMNS)
    return df.reset_index(drop=True)
