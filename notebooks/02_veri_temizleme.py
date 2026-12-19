import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_engine import data_cleaner, data_loader, data_validator

NROWS = None
raw = data_loader.load_raw(nrows=NROWS)

for name, df in raw.items():
    report = data_validator.validate(df, name)
    report.pop("missing_dates", None)
    print(name, report)

train = raw["train"]
print("Negatif satış:", int((train["sales"] < 0).sum()))
print("Sıfır satış oranı:", round((train["sales"] == 0).mean(), 3))
zero_by_family = train.assign(zero=train["sales"] == 0).groupby("family", observed=True)["zero"].mean()
print("En çok sıfır satan kategoriler:\n", zero_by_family.sort_values(ascending=False).head(8).round(3))

totals = train.groupby(["store_nbr", "family"], observed=True)["sales"].sum()
print("Hiç satışı olmayan seri:", int((totals == 0).sum()))

store_day = train.groupby(["store_nbr", "date"])["sales"].sum()
print("Mağazanın tamamen sıfır sattığı gün sayısı:", int((store_day == 0).sum()))

clean, log = data_cleaner.clean_sales(train)
print("Temizleme logu:", log)

holidays = data_cleaner.clean_holidays(raw["holidays_events"])
national_days = set(holidays.loc[holidays["locale"] == "National", "date"])

clean["promo"] = clean["onpromotion"] > 0
clean["national_holiday"] = clean["date"].isin(national_days)
print("Aykırı oranı – kampanyalı:", round(clean.loc[clean["promo"], "is_outlier"].mean(), 4),
      " kampanyasız:", round(clean.loc[~clean["promo"], "is_outlier"].mean(), 4))
print("Aykırı oranı – ulusal tatil:", round(clean.loc[clean["national_holiday"], "is_outlier"].mean(), 4),
      " normal gün:", round(clean.loc[~clean["national_holiday"], "is_outlier"].mean(), 4))

top_days = clean[clean["is_outlier"] == 1].groupby("date").size().sort_values(ascending=False).head(10)
descriptions = holidays.groupby("date")["description"].first()
print("En çok aykırı değer olan günler:")
for day, count in top_days.items():
    print(f"  {day.date()}  {count:4d} seri  {descriptions.get(day, '')}")

