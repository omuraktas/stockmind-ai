from pathlib import Path

import pandas as pd

from ml_engine import data_cleaner, data_loader

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
FULL_PARQUET = PROCESSED_DIR / "train_merged.parquet"
SAMPLE_PARQUET = PROCESSED_DIR / "train_merged_sample.parquet"

FUTURE_UNKNOWN = ["transactions", "dcoilwtico"]
TARGET = "sales"
DERIVED_FROM_TARGET = ["is_outlier"]


def holiday_flags(holidays, stores):
    h = holidays[["date", "type", "locale", "locale_name"]].copy()
    h["locale_name"] = h["locale_name"].astype(str)
    s = stores[["store_nbr", "city", "state"]].astype({"city": str, "state": str})

    national = h[h["locale"] == "National"].merge(s[["store_nbr"]], how="cross")
    regional = h[h["locale"] == "Regional"].merge(s, left_on="locale_name", right_on="state")
    local = h[h["locale"] == "Local"].merge(s, left_on="locale_name", right_on="city")

    flags = pd.concat([national, regional, local])[["date", "store_nbr", "type"]]
    flags["is_event"] = (flags["type"] == "Event").astype("int8")
    flags["is_holiday"] = (flags["type"] != "Event").astype("int8")
    return flags.groupby(["date", "store_nbr"], as_index=False)[["is_holiday", "is_event"]].max()


def merge_all(sales, stores, oil, holidays, transactions):
    n = len(sales)
    stores = stores.rename(columns={"type": "store_type"})
    df = sales.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    df = df.merge(holiday_flags(holidays, stores), on=["date", "store_nbr"], how="left", validate="many_to_one")
    df[["is_holiday", "is_event"]] = df[["is_holiday", "is_event"]].fillna(0).astype("int8")
    df = df.merge(transactions, on=["date", "store_nbr"], how="left", validate="many_to_one")
    df = df.merge(oil, on="date", how="left", validate="many_to_one")
    if len(df) != n:
        raise ValueError(f"Birleştirme satır sayısını değiştirdi: {n} -> {len(df)}")
    return df


def split_features(df):
    unknown = [c for c in FUTURE_UNKNOWN if c in df.columns]
    known = [c for c in df.columns if c not in unknown and c != TARGET and c not in DERIVED_FROM_TARGET]
    return known, unknown


def prepare_dataset(data_dir=data_loader.RAW_DIR, save=True, nrows=None):
    raw = data_loader.load_raw(data_dir, names=("train", "stores", "oil", "holidays_events", "transactions"),
                               nrows=nrows)
    sales, log = data_cleaner.clean_sales(raw["train"])
    df = merge_all(
        sales,
        raw["stores"],
        data_cleaner.clean_oil(raw["oil"]),
        data_cleaner.clean_holidays(raw["holidays_events"]),
        data_cleaner.clean_transactions(raw["transactions"]),
    )
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(FULL_PARQUET if nrows is None else SAMPLE_PARQUET, index=False)
    return df, log


def merged_path():
    if FULL_PARQUET.exists():
        return FULL_PARQUET
    if SAMPLE_PARQUET.exists():
        print(f"UYARI: tam veri yok, deneme verisi kullanılıyor ({SAMPLE_PARQUET.name})")
        return SAMPLE_PARQUET
    raise SystemExit("Birleşik veri yok. Önce notebooks/03_veri_birlestirme.py'yi çalıştır.")
