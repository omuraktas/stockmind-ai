import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_engine import data_merger

NROWS = None
df, log = data_merger.prepare_dataset(nrows=NROWS)
print("Temizleme logu:", log)
print("Birleşik veri:", df.shape)

assert len(df) == log["rows_out"], "Birleştirme satır sayısını değiştirdi"
assert not df.duplicated(["date", "store_nbr", "family"]).any(), "Anahtar tekrarı var"
print("Satır sayısı korundu, anahtar tekrarı yok.")

known, unknown = data_merger.split_features(df)
print("Tahminde kullanılabilir:", known)
print("Gelecekte bilinmeyen (yalnızca lag ile kullanılabilir):", unknown)

print(df[["is_holiday", "is_event"]].mean().round(3))
print("transactions boş oranı:", round(df["transactions"].isna().mean(), 3))
print(df.head())
