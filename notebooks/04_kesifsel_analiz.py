import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_engine import analytics
from ml_engine.data_merger import merged_path

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 140)

df = pd.read_parquet(merged_path())
print("Veri:", df.shape, df["date"].min().date(), "→", df["date"].max().date())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=120)
    plt.close(fig)
    print("  grafik:", f"reports/figures/{name}.png")


results = analytics.run_all(df)

print("\n1) En çok satılan 10 kategori\n", results["top_families"])
print("\n2) En az satılan kategoriler\n", results["bottom_families"])
print("\n3) En başarılı 10 mağaza (günlük ortalama)\n", results["store_performance"].head(10))
w = results["weekday_vs_weekend"]
print(f"\n4) Hafta içi ort: {w['weekday_avg']:,.0f}  hafta sonu ort: {w['weekend_avg']:,.0f}  fark: {w['weekend_lift']:+.1%}")
print(w["by_day"])
print("\n5) Yıllık trend\n", results["yearly_trend"])
print("\n6) Kampanya etkisi (en yüksek artış)\n", results["promotion_effect"].head(10))
print("\n7) Tatil etkisi\n", results["holiday_effect"])
print("\n8) En değişken kategoriler\n", results["family_volatility"].head(10))
print("\n9) Mevsimselliği en güçlü kategoriler\n", results["family_seasonality"].head(10))
print("\n10) Son 90 günde geçen yıla göre en çok düşen kategoriler\n", results["recent_decline"].head(10))

monthly = results["monthly_trend"]
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(monthly["month"], monthly["avg_daily_sales"], marker="o", markersize=3)
ax.set(title="Aylık satış trendi (günlük ortalama)", xlabel="Ay", ylabel="Satış")
save(fig, "01_aylik_trend")

totals = df.groupby("family", observed=True)["sales"].sum().sort_values()
fig, ax = plt.subplots(figsize=(8, 9))
ax.barh(totals.index.astype(str), totals.values)
ax.set(title="Kategorilere göre toplam satış", xlabel="Toplam satış")
save(fig, "02_kategori_siralamasi")

daily_total = df.groupby("date")["sales"].sum()
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(daily_total, bins=60)
axes[0].set(title="Günlük toplam satış dağılımı", xlabel="Satış", ylabel="Gün sayısı")
axes[1].hist(np.log1p(df.loc[df["sales"] > 0, "sales"]), bins=60)
axes[1].set(title="Satır bazında satış (log1p, sıfırlar hariç)", xlabel="log(1 + satış)")
save(fig, "03_satis_dagilimi")

store_day = df.groupby(["date", "store_nbr"], observed=True).agg(
    sales=("sales", "sum"), onpromotion=("onpromotion", "sum"),
    transactions=("transactions", "first"), is_holiday=("is_holiday", "max"))
daily = store_day.groupby("date").agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum"),
                                      transactions=("transactions", "sum"), is_holiday=("is_holiday", "mean"))
daily["dcoilwtico"] = df.groupby("date")["dcoilwtico"].first()
daily["day_of_week"] = daily.index.day_of_week
daily["month"] = daily.index.month
corr = daily.corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im)
ax.set_title("Günlük değişkenler arası korelasyon")
save(fig, "04_korelasyon")

promo = results["promotion_effect"].dropna().set_index("family").head(12)
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(promo))
ax.bar(x - 0.2, promo["no_promo_avg"], 0.4, label="Kampanyasız")
ax.bar(x + 0.2, promo["promo_avg"], 0.4, label="Kampanyalı")
ax.set_xticks(x, promo.index.astype(str), rotation=45, ha="right")
ax.set(title="Kampanyalı ve kampanyasız ortalama satış (en yüksek artışlı 12 kategori)", ylabel="Ortalama satış")
ax.legend()
save(fig, "05_kampanya_etkisi")

stores = results["store_performance"]
fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(stores["store_nbr"].astype(str), stores["avg_daily_sales"])
ax.set(title="Mağazalara göre günlük ortalama satış", xlabel="Mağaza", ylabel="Satış")
save(fig, "06_magaza_karsilastirma")

weekly = daily_total.resample("W").sum()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(weekly.index, weekly.values)
ax.set(title="Haftalık toplam satış", xlabel="Hafta", ylabel="Satış")
save(fig, "07_haftalik_satis")

by_day = w["by_day"]
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(by_day["day_name"], by_day["avg_daily_sales"])
ax.set(title="Haftanın günlerine göre ortalama satış", ylabel="Satış")
save(fig, "08_gunlere_gore")

biggest = df.groupby(["store_nbr", "family"], observed=True)["sales"].sum().idxmax()
series = df[(df["store_nbr"] == biggest[0]) & (df["family"] == biggest[1])].sort_values("date")
out = series[series["is_outlier"] == 1]
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(series["date"], series["sales"], linewidth=0.7, label="Satış")
ax.scatter(out["date"], out["sales"], color="red", s=12, label="Aykırı")
ax.set(title=f"Aykırı değerler – mağaza {biggest[0]}, {biggest[1]}", xlabel="Tarih", ylabel="Satış")
ax.legend()
save(fig, "09_aykiri_degerler")

hol = results["holiday_effect"]
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(hol["day_type"], hol["avg_store_day_sales"])
ax.set(title="Gün tipine göre mağaza-gün ortalama satışı", ylabel="Satış")
save(fig, "10_tatil_etkisi")

for name, value in results.items():
    table = value["by_day"] if isinstance(value, dict) else value
    table.to_csv(ROOT / "reports" / f"analiz_{name}.csv", index=False)
print("Analiz tabloları reports/ altına kaydedildi.")
