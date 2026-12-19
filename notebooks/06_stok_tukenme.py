import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from ml_engine import inventory, predictor
from ml_engine.data_merger import merged_path

STORE = 44
HORIZON = 30
pd.set_option("display.width", 160)

df = pd.read_parquet(merged_path())
store_sales = df[df["store_nbr"] == STORE]

inv = inventory.generate_demo_inventory(store_sales)
demo_path = ROOT / "data" / "demo" / f"inventory_store{STORE}.csv"
inv.to_csv(demo_path, index=False)
print(f"Demo stok verisi: {demo_path.relative_to(ROOT)} ({len(inv)} ürün)")
print(inv.head())

model = predictor.Predictor()
forecasts, sources = {}, {}
for family, history in store_sales.groupby("family", observed=True):
    history = history.sort_values("date")
    if model.has_model(STORE, family):
        result = model.predict(STORE, family, history, horizon=HORIZON)
        sources[family] = "tensorflow"
    else:
        result = predictor.seasonal_naive_forecast(history, HORIZON)
        sources[family] = "baseline"
    forecasts[str(family)] = result.set_index("date")["predicted_sales"]
print("Tahmin kaynağı:", pd.Series(sources).value_counts().to_dict())

report = inventory.stockout_report(inv, forecasts)
cols = ["product_name", "available_stock", "avg_daily_forecast", "stockout_date",
        "days_until_stockout", "lead_time", "stockout_before_lead_time"]
print("\nTükenme sırasına göre ürünler:")
print(report[cols].to_string(index=False))
print(f"\n{HORIZON} gün içinde tükenecek ürün: {report['stockout_date'].notna().sum()}")
print("Tedarik süresinden önce tükenecek (acil):", int(report["stockout_before_lead_time"].sum()))

report.to_csv(ROOT / "reports" / f"stockout_store{STORE}.csv", index=False)
