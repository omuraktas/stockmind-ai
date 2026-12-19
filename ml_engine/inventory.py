from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd


@dataclass
class InventoryItem:
    product_id: int
    product_name: str
    current_stock: float
    unit_cost: float
    selling_price: float
    lead_time: int
    safety_stock: float
    incoming_stock: float = 0.0
    reserved_stock: float = 0.0

    @property
    def available_stock(self):
        return self.current_stock + self.incoming_stock - self.reserved_stock


INVENTORY_COLUMNS = [f.name for f in fields(InventoryItem)]


def items_from_frame(df):
    return [InventoryItem(**{c: row[c] for c in INVENTORY_COLUMNS}) for _, row in df.iterrows()]


def generate_demo_inventory(sales, seed=42, recent_days=30):
    rng = np.random.default_rng(seed)
    recent = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=recent_days)]
    stats = recent.groupby("family", observed=True)["sales"].agg(["mean", "std"]).fillna(0)
    n = len(stats)
    lead_time = rng.integers(2, 15, n)
    current = np.ceil(stats["mean"].to_numpy() * rng.integers(3, 61, n))
    unit_cost = rng.uniform(0.5, 20, n).round(2)
    return pd.DataFrame({
        "product_id": np.arange(1, n + 1),
        "product_name": stats.index.astype(str),
        "current_stock": current,
        "unit_cost": unit_cost,
        "selling_price": (unit_cost * rng.uniform(1.2, 1.6, n)).round(2),
        "lead_time": lead_time,
        "safety_stock": np.ceil(1.65 * stats["std"].to_numpy() * np.sqrt(lead_time)),
        "incoming_stock": np.where(rng.random(n) < 0.3, np.ceil(stats["mean"].to_numpy() * 7), 0),
        "reserved_stock": np.floor(current * rng.uniform(0, 0.1, n)),
    })


def stockout_date(available_stock, forecast):
    if forecast.sum() <= 0:
        return None
    if available_stock <= 0:
        return forecast.index[0]
    cumulative = forecast.cumsum()
    hit = cumulative[cumulative >= available_stock]
    return hit.index[0] if len(hit) else None


def stockout_report(inventory, forecasts):
    rows = []
    for item in items_from_frame(inventory):
        forecast = forecasts.get(item.product_name)
        if forecast is None:
            continue
        date = stockout_date(item.available_stock, forecast)
        days = None if date is None else (date - forecast.index[0]).days + 1
        rows.append({
            **asdict(item),
            "available_stock": item.available_stock,
            "forecast_total": float(forecast.sum()),
            "avg_daily_forecast": float(forecast.mean()),
            "stockout_date": date,
            "days_until_stockout": days,
            "stockout_before_lead_time": days is not None and days <= item.lead_time,
        })
    report = pd.DataFrame(rows)
    return report.sort_values("days_until_stockout", na_position="last").reset_index(drop=True)
