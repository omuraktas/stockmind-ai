from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "kaggle-store-sales"

SCHEMAS = {
    "train": {
        "parse_dates": ["date"],
        "dtype": {"store_nbr": "int16", "family": "category", "sales": "float32", "onpromotion": "int32"},
    },
    "test": {
        "parse_dates": ["date"],
        "dtype": {"store_nbr": "int16", "family": "category", "onpromotion": "int32"},
    },
    "stores": {
        "dtype": {"store_nbr": "int16", "city": "category", "state": "category", "type": "category", "cluster": "int8"},
    },
    "holidays_events": {"parse_dates": ["date"]},
    "transactions": {"parse_dates": ["date"], "dtype": {"store_nbr": "int16", "transactions": "int32"}},
    "oil": {"parse_dates": ["date"], "dtype": {"dcoilwtico": "float32"}},
}


def load_csv(source, name=None, **read_csv_kwargs):
    options = {**SCHEMAS.get(name, {}), **read_csv_kwargs}
    return pd.read_csv(source, **options)


def load_raw(data_dir=RAW_DIR, names=tuple(SCHEMAS), nrows=None):
    data_dir = Path(data_dir)
    missing = [n for n in names if not (data_dir / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"{data_dir} içinde eksik dosyalar: {missing}")
    return {n: load_csv(data_dir / f"{n}.csv", n, nrows=nrows if n == "train" else None) for n in names}
