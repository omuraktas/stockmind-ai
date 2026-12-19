from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "kaggle-store-sales"
pd.set_option("display.width", 140)


def baslik(metin):
    print(f"\n{'=' * 70}\n{metin}\n{'=' * 70}")


dfs = {p.stem: pd.read_csv(p) for p in sorted(RAW_DIR.glob("*.csv"))}
print("Okunan dosyalar:", list(dfs))

baslik("2. Satır ve sütun sayıları")
print(pd.DataFrame({ad: df.shape for ad, df in dfs.items()}, index=["satır", "sütun"]).T)

baslik("3. Veri tipleri ve bellek")
for ad, df in dfs.items():
    mb = df.memory_usage(deep=True).sum() / 1e6
    print(f"\n{ad} ({mb:.1f} MB)")
    print(df.dtypes.to_string())

baslik("4. Eksik veriler (NaN)")
for ad, df in dfs.items():
    eksik = df.isna().sum()
    eksik = eksik[eksik > 0]
    print(f"{ad:18s}", "yok" if eksik.empty else eksik.to_dict())

print("\nTarih serisinde eksik günler:")
for ad, df in dfs.items():
    if "date" not in df:
        continue
    tarihler = pd.to_datetime(df["date"])
    tam = pd.date_range(tarihler.min(), tarihler.max())
    eksik_gun = tam.difference(tarihler.unique())
    ornek = [d.strftime("%Y-%m-%d") for d in eksik_gun[:6]]
    print(f"{ad:18s} {len(eksik_gun):4d} gün eksik  örnek: {ornek}")

oil = dfs["oil"]
eksik_petrol = pd.to_datetime(oil.loc[oil["dcoilwtico"].isna(), "date"])
print("\nPetrol fiyatı NaN olan günlerin haftanın günü dağılımı:")
print(eksik_petrol.dt.day_name().value_counts().to_string())

tr = dfs["transactions"]
beklenen = pd.to_datetime(tr["date"]).nunique() * tr["store_nbr"].nunique()
print(f"\ntransactions: {len(tr)} kayıt / olası {beklenen} tarih-mağaza kombinasyonu "
      f"({beklenen - len(tr)} eksik)")

baslik("5. Tekrarlanan kayıtlar")
anahtarlar = {
    "train": ["date", "store_nbr", "family"],
    "test": ["date", "store_nbr", "family"],
    "stores": ["store_nbr"],
    "transactions": ["date", "store_nbr"],
    "oil": ["date"],
    "holidays_events": ["date", "type", "locale", "locale_name", "description"],
    "sample_submission": ["id"],
}
for ad, anahtar in anahtarlar.items():
    df = dfs[ad]
    print(f"{ad:18s} tam satır tekrarı: {df.duplicated().sum():3d}   "
          f"anahtar tekrarı: {df.duplicated(subset=anahtar).sum()}")

hol = dfs["holidays_events"]
ayni_gun = hol[hol["date"].duplicated(keep=False)].sort_values("date")
print(f"\nholidays_events: aynı tarihte birden fazla kayıt olan {ayni_gun['date'].nunique()} gün var. Örnek:")
print(ayni_gun.head(6).to_string(index=False))

baslik("6. Benzersiz mağaza ve kategoriler")
train, test, stores = dfs["train"], dfs["test"], dfs["stores"]
print("Mağaza sayısı  train:", train["store_nbr"].nunique(), " test:", test["store_nbr"].nunique(),
      " stores.csv:", stores["store_nbr"].nunique())
print("Kategori sayısı train:", train["family"].nunique(), " test:", test["family"].nunique())
print("train'de olup stores.csv'de olmayan mağaza:", set(train["store_nbr"]) - set(stores["store_nbr"]) or "yok")
print("test kategorileri train ile aynı mı:", set(test["family"]) == set(train["family"]))
print("Seri sayısı (mağaza x kategori):", train.groupby(["store_nbr", "family"]).ngroups)
print("\nKategoriler:", sorted(train["family"].unique()))
print("\nMağaza tipleri:", stores["type"].value_counts().to_dict())
print("Şehir sayısı:", stores["city"].nunique(), " Eyalet sayısı:", stores["state"].nunique())
print("Tatil tipleri:", hol["type"].value_counts().to_dict())
print("Tatil kapsamı:", hol["locale"].value_counts().to_dict())
print("Ertelenmiş (transferred=True) tatil:", int(hol["transferred"].sum()))

baslik("7. Tarih aralıkları")
for ad, df in dfs.items():
    if "date" in df:
        t = pd.to_datetime(df["date"])
        print(f"{ad:18s} {t.min().date()} → {t.max().date()}  ({t.nunique()} farklı gün)")

