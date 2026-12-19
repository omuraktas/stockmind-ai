import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_engine import data_cleaner, data_merger, data_validator


def make_sales():
    return pd.DataFrame({
        "date": ["2017-01-01", "2017-01-02", "2017-01-04", "2017-01-04", "2017-01-01", "2017-01-02"],
        "store_nbr": [1, 1, 1, 1, 2, 2],
        "family": ["A", "A", "A", "A", "A", "A"],
        "sales": [5.0, -2.0, 7.0, 8.0, 0.0, 3.0],
        "onpromotion": [0, 0, 1, 1, 0, 0],
    })


def test_validator_reports_problems():
    report = data_validator.validate(make_sales(), "train")
    assert report["ok"]
    assert report["duplicate_keys"] == 1
    assert report["sales"]["negative"] == 1
    assert report["missing_dates"] == ["2017-01-03"]


def test_validator_flags_missing_column():
    report = data_validator.validate(make_sales().drop(columns="sales"), "train")
    assert not report["ok"] and report["missing_columns"] == ["sales"]


def test_clean_sales():
    clean, log = data_cleaner.clean_sales(make_sales(), outliers=False)
    assert log["dropped_duplicates"] == 1 and log["negative_fixed"] == 1
    assert (clean["sales"] >= 0).all()
    store1 = clean[clean["store_nbr"] == 1].set_index("date")["sales"]
    assert store1[pd.Timestamp("2017-01-03")] == 0
    assert store1[pd.Timestamp("2017-01-04")] == 8
    assert clean[clean["store_nbr"] == 2]["date"].min() == pd.Timestamp("2017-01-02")


def test_clean_oil_fills_gaps():
    oil = pd.DataFrame({"date": ["2017-01-01", "2017-01-03"], "dcoilwtico": [10.0, 20.0]})
    out = data_cleaner.clean_oil(oil)
    assert len(out) == 3 and out["dcoilwtico"].tolist() == [10.0, 15.0, 20.0]


def test_merge_keeps_row_count_and_scopes_holidays():
    sales, _ = data_cleaner.clean_sales(make_sales(), outliers=False)
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Guayaquil"],
                           "state": ["Pichincha", "Guayas"], "type": ["A", "B"], "cluster": [1, 2]})
    holidays = data_cleaner.clean_holidays(pd.DataFrame({
        "date": ["2017-01-02", "2017-01-02", "2017-01-03", "2017-01-04"],
        "type": ["Holiday", "Holiday", "Holiday", "Holiday"],
        "locale": ["National", "Local", "Local", "Regional"],
        "locale_name": ["Ecuador", "Quito", "Guayaquil", "Pichincha"],
        "description": ["x", "y", "z", "w"],
        "transferred": [False, False, True, False],
    }))
    oil = data_cleaner.clean_oil(pd.DataFrame({"date": ["2017-01-01", "2017-01-04"], "dcoilwtico": [1.0, 4.0]}))
    tx = data_cleaner.clean_transactions(pd.DataFrame({"date": ["2017-01-01"], "store_nbr": [1], "transactions": [100]}))

    df = data_merger.merge_all(sales, stores, oil, holidays, tx)
    assert len(df) == len(sales)
    flag = df.set_index(["store_nbr", "date"])["is_holiday"]
    assert flag[(1, pd.Timestamp("2017-01-02"))] == 1
    assert flag[(2, pd.Timestamp("2017-01-02"))] == 1
    assert flag[(2, pd.Timestamp("2017-01-03"))] == 0
    assert flag[(1, pd.Timestamp("2017-01-04"))] == 1
    assert flag[(2, pd.Timestamp("2017-01-04"))] == 0

    known, unknown = data_merger.split_features(df)
    assert set(unknown) == {"transactions", "dcoilwtico"} and "sales" not in known
    assert "is_outlier" not in data_merger.split_features(df.assign(is_outlier=0))[0]
