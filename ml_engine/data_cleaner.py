import numpy as np
import pandas as pd

SERIES_KEYS = ["store_nbr", "family"]


def parse_dates(df, cols=("date",)):
    df = df.copy()
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def coerce_numeric(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def drop_invalid_rows(df, required):
    return df.dropna(subset=required)


def drop_duplicate_keys(df, keys):
    return df.drop_duplicates(subset=keys, keep="last")


def fix_negative_sales(df, col="sales"):
    df = df.copy()
    df[col] = df[col].clip(lower=0)
    return df


def fill_missing_dates(df, keys=SERIES_KEYS, date_col="date"):
    dates = pd.DataFrame({date_col: pd.date_range(df[date_col].min(), df[date_col].max())})
    grid = df[keys].drop_duplicates().merge(dates, how="cross")
    out = grid.merge(df, on=[*keys, date_col], how="left", validate="one_to_one")
    for c in ("sales", "onpromotion"):
        if c in out:
            out[c] = out[c].fillna(0).astype(df[c].dtype)
    for k in keys:
        out[k] = out[k].astype(df[k].dtype)
    return out


def drop_leading_zeros(df, keys=SERIES_KEYS, date_col="date", col="sales"):
    df = df.sort_values([*keys, date_col])
    started = df.groupby(keys, observed=True)[col].cumsum() > 0
    return df[started]


def flag_outliers(df, keys=SERIES_KEYS, col="sales", window=56, threshold=5.0):
    df = df.sort_values([*keys, "date"]).copy()
    groups = df.groupby(keys, observed=True)[col]
    median = groups.transform(lambda s: s.rolling(window, center=True, min_periods=7).median())
    deviation = (df[col] - median).abs()
    mad = deviation.groupby([df[k] for k in keys], observed=True).transform(
        lambda s: s.rolling(window, center=True, min_periods=7).median())
    z = 0.6745 * (df[col] - median) / mad.replace(0, np.nan)
    df["is_outlier"] = (z.abs() > threshold).astype("int8")
    return df


def clean_sales(df, fill_dates=True, leading_zeros=True, outliers=True):
    log = {"rows_in": len(df)}
    df = coerce_numeric(parse_dates(df), ["store_nbr", "sales", "onpromotion"])
    df = drop_invalid_rows(df, ["date", "store_nbr", "family", "sales"])
    df["onpromotion"] = df["onpromotion"].fillna(0)
    df = df.astype({"store_nbr": "int16", "family": "category", "sales": "float32", "onpromotion": "int32"})
    log["dropped_invalid"] = log["rows_in"] - len(df)

    n = len(df)
    df = drop_duplicate_keys(df, ["date", *SERIES_KEYS])
    log["dropped_duplicates"] = n - len(df)

    log["negative_fixed"] = int((df["sales"] < 0).sum())
    df = fix_negative_sales(df)

    if fill_dates:
        n = len(df)
        df = fill_missing_dates(df)
        log["filled_missing_dates"] = len(df) - n
    if leading_zeros:
        n = len(df)
        df = drop_leading_zeros(df)
        log["dropped_leading_zeros"] = n - len(df)
    if outliers:
        df = flag_outliers(df)
        log["outliers_flagged"] = int(df["is_outlier"].sum())

    df = df.drop(columns=["id"], errors="ignore").sort_values(["date", *SERIES_KEYS]).reset_index(drop=True)
    log["rows_out"] = len(df)
    return df, log


def clean_oil(oil):
    oil = parse_dates(oil).dropna(subset=["date"]).drop_duplicates("date").set_index("date").sort_index()
    oil = oil.reindex(pd.date_range(oil.index.min(), oil.index.max(), name="date"))
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate("linear").bfill().ffill()
    return oil.reset_index()


def clean_holidays(holidays):
    holidays = parse_dates(holidays)
    actual = holidays[~holidays["transferred"].astype(bool) & (holidays["type"] != "Work Day")]
    return actual.reset_index(drop=True)


def clean_transactions(transactions):
    df = coerce_numeric(parse_dates(transactions), ["store_nbr", "transactions"])
    df = drop_invalid_rows(df, ["date", "store_nbr", "transactions"])
    return drop_duplicate_keys(df, ["date", "store_nbr"]).astype({"store_nbr": "int16"})
