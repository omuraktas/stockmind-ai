import numpy as np
import pandas as pd

DAY_NAMES = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]


def _daily_total(df, by=()):
    return df.groupby(["date", *by], observed=True)["sales"].sum().reset_index()


def top_families(df, n=10):
    totals = df.groupby("family", observed=True)["sales"].sum().sort_values(ascending=False)
    out = totals.head(n).rename("total_sales").reset_index()
    out["share"] = out["total_sales"] / totals.sum()
    return out


def bottom_families(df, n=5):
    totals = df.groupby("family", observed=True)["sales"].sum().sort_values()
    out = totals.head(n).rename("total_sales").reset_index()
    out["share"] = out["total_sales"] / totals.sum()
    return out


def store_performance(df):
    out = df.groupby("store_nbr", observed=True).agg(total_sales=("sales", "sum"), active_days=("date", "nunique"))
    out["avg_daily_sales"] = out["total_sales"] / out["active_days"]
    info_cols = [c for c in ("city", "store_type", "cluster") if c in df.columns]
    if info_cols:
        out = out.join(df.drop_duplicates("store_nbr").set_index("store_nbr")[info_cols])
    return out.sort_values("avg_daily_sales", ascending=False).reset_index()


def weekday_vs_weekend(df):
    daily = _daily_total(df)
    by_day = daily.groupby(daily["date"].dt.day_of_week)["sales"].mean()
    table = pd.DataFrame({"day_of_week": by_day.index, "day_name": [DAY_NAMES[d] for d in by_day.index],
                          "avg_daily_sales": by_day.values})
    weekday, weekend = by_day.loc[0:4].mean(), by_day.loc[5:6].mean()
    return {"by_day": table, "weekday_avg": float(weekday), "weekend_avg": float(weekend),
            "weekend_lift": float(weekend / weekday - 1)}


def monthly_trend(df):
    daily = _daily_total(df).set_index("date")["sales"]
    monthly = daily.resample("MS").agg(["sum", "mean"]).rename(columns={"sum": "total_sales", "mean": "avg_daily_sales"})
    return monthly.rename_axis("month").reset_index()


def yearly_trend(df):
    daily = _daily_total(df)
    out = daily.groupby(daily["date"].dt.year)["sales"].agg(total_sales="sum", days="count", avg_daily_sales="mean")
    out["growth"] = out["avg_daily_sales"].pct_change()
    return out.rename_axis("year").reset_index()


def promotion_effect(df):
    promo = (df["onpromotion"] > 0).rename("promo")
    table = df.groupby(["family", promo], observed=True)["sales"].mean().unstack().reindex(columns=[False, True])
    table = table.rename(columns={False: "no_promo_avg", True: "promo_avg"})
    table["lift"] = table["promo_avg"] / table["no_promo_avg"] - 1
    return table.sort_values("lift", ascending=False).reset_index()


def holiday_effect(df):
    store_day = df.groupby(["date", "store_nbr"], observed=True).agg(
        sales=("sales", "sum"), is_holiday=("is_holiday", "max"), is_event=("is_event", "max"))
    day_type = np.select([store_day["is_holiday"] == 1, store_day["is_event"] == 1], ["holiday", "event"], "normal")
    out = store_day.groupby(day_type)["sales"].agg(avg_store_day_sales="mean", store_days="count")
    out["lift_vs_normal"] = out["avg_store_day_sales"] / out.loc["normal", "avg_store_day_sales"] - 1
    return out.rename_axis("day_type").reset_index()


def family_volatility(df):
    daily = _daily_total(df, ["family"])
    out = daily.groupby("family", observed=True)["sales"].agg(["mean", "std"])
    out["cv"] = out["std"] / out["mean"]
    return out.sort_values("cv", ascending=False).reset_index()


def family_seasonality(df):
    daily = _daily_total(df, ["family"])
    year_mean = daily.groupby(["family", daily["date"].dt.year], observed=True)["sales"].transform("mean")
    daily["relative"] = daily["sales"] / year_mean.replace(0, np.nan)
    month_profile = daily.groupby(["family", daily["date"].dt.month], observed=True)["relative"].mean().unstack()
    week_profile = daily.groupby(["family", daily["date"].dt.day_of_week], observed=True)["relative"].mean().unstack()
    out = pd.DataFrame({
        "monthly_seasonality": month_profile.std(axis=1),
        "peak_month": month_profile.idxmax(axis=1),
        "weekly_seasonality": week_profile.std(axis=1),
        "peak_day": week_profile.idxmax(axis=1).map(lambda d: DAY_NAMES[int(d)] if pd.notna(d) else None),
    })
    return out.sort_values("monthly_seasonality", ascending=False).reset_index()


def recent_decline(df, days=90):
    end = df["date"].max()
    start = end - pd.Timedelta(days=days - 1)
    prev_start, prev_end = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)
    recent = df[df["date"].between(start, end)].groupby("family", observed=True)["sales"].sum()
    previous = df[df["date"].between(prev_start, prev_end)].groupby("family", observed=True)["sales"].sum()
    out = pd.DataFrame({"recent_sales": recent, "previous_year_sales": previous})
    out["change"] = out["recent_sales"] / out["previous_year_sales"].replace(0, np.nan) - 1
    return out.sort_values("change").reset_index()


ANALYSES = {
    "top_families": top_families,
    "bottom_families": bottom_families,
    "store_performance": store_performance,
    "weekday_vs_weekend": weekday_vs_weekend,
    "monthly_trend": monthly_trend,
    "yearly_trend": yearly_trend,
    "promotion_effect": promotion_effect,
    "holiday_effect": holiday_effect,
    "family_volatility": family_volatility,
    "family_seasonality": family_seasonality,
    "recent_decline": recent_decline,
}


def run_all(df):
    return {name: fn(df) for name, fn in ANALYSES.items()}
