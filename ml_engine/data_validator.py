import pandas as pd

REQUIRED_COLUMNS = {
    "train": ["date", "store_nbr", "family", "sales", "onpromotion"],
    "test": ["date", "store_nbr", "family", "onpromotion"],
    "stores": ["store_nbr", "city", "state", "type", "cluster"],
    "holidays_events": ["date", "type", "locale", "locale_name", "description", "transferred"],
    "transactions": ["date", "store_nbr", "transactions"],
    "oil": ["date", "dcoilwtico"],
}

KEY_COLUMNS = {
    "train": ["date", "store_nbr", "family"],
    "test": ["date", "store_nbr", "family"],
    "stores": ["store_nbr"],
    "holidays_events": ["date", "type", "locale", "locale_name", "description"],
    "transactions": ["date", "store_nbr"],
    "oil": ["date"],
}

NUMERIC_COLUMNS = {
    "train": ["store_nbr", "sales", "onpromotion"],
    "test": ["store_nbr", "onpromotion"],
    "stores": ["store_nbr", "cluster"],
    "transactions": ["store_nbr", "transactions"],
    "oil": ["dcoilwtico"],
}


def missing_columns(df, required):
    return [c for c in required if c not in df.columns]


def missing_values(df):
    counts = df.isna().sum()
    return {c: int(n) for c, n in counts.items() if n > 0}


def duplicate_keys(df, keys):
    return int(df.duplicated(subset=keys).sum())


def invalid_dates(df, col="date"):
    parsed = pd.to_datetime(df[col], errors="coerce")
    return int((parsed.isna() & df[col].notna()).sum())


def non_numeric(df, cols):
    result = {}
    for c in cols:
        bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
        if bad.any():
            result[c] = int(bad.sum())
    return result


def missing_dates(df, col="date"):
    dates = pd.to_datetime(df[col], errors="coerce").dropna()
    if dates.empty:
        return []
    full = pd.date_range(dates.min(), dates.max())
    return [d.date().isoformat() for d in full.difference(dates.unique())]


def sales_summary(df, col="sales", keys=("store_nbr", "family")):
    sales = pd.to_numeric(df[col], errors="coerce")
    totals = sales.groupby([df[k] for k in keys], observed=True).sum()
    return {
        "negative": int((sales < 0).sum()),
        "zero": int((sales == 0).sum()),
        "zero_ratio": round(float((sales == 0).mean()), 4),
        "series_never_sold": int((totals == 0).sum()),
    }


def validate(df, name):
    report = {"rows": len(df), "missing_columns": missing_columns(df, REQUIRED_COLUMNS.get(name, []))}
    report["ok"] = not report["missing_columns"]
    if not report["ok"]:
        return report

    report["missing_values"] = missing_values(df)
    if name in KEY_COLUMNS:
        report["duplicate_keys"] = duplicate_keys(df, KEY_COLUMNS[name])
    report["non_numeric"] = non_numeric(df, NUMERIC_COLUMNS.get(name, []))
    if "date" in df.columns:
        report["invalid_dates"] = invalid_dates(df)
        report["missing_dates"] = missing_dates(df)
        report["date_range"] = [str(pd.to_datetime(df["date"], errors="coerce").min().date()),
                                str(pd.to_datetime(df["date"], errors="coerce").max().date())]
    if name == "train":
        report["sales"] = sales_summary(df)
    return report
