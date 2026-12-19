import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.dataset import MODEL_FEATURES, StandardScaler, model_frame

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
SUPPORTED_HORIZONS = (7, 15, 30)


def model_key(store_nbr, family):
    return f"store{int(store_nbr)}_" + re.sub(r"[^a-z0-9]+", "_", str(family).lower()).strip("_")


def save_model(model, store_nbr, family, scaler, window, metrics=None, model_name=None, models_dir=MODELS_DIR):
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    key = model_key(store_nbr, family)
    model.save(models_dir / f"{key}.keras")
    meta = {
        "store_nbr": int(store_nbr), "family": str(family), "model_name": model_name,
        "window": int(window), "features": MODEL_FEATURES, "scaler": scaler.to_dict(), "metrics": metrics or {},
    }
    (models_dir / f"{key}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return models_dir / f"{key}.keras"


def recursive_forecast(model, window_values, future_frame, scaler):
    window_values = np.array(window_values, dtype="float32")
    predictions = []
    for row in future_frame.to_numpy():
        scaled = float(model(window_values[None], training=False).numpy()[0, 0])
        pred = max(0.0, float(scaler.inverse_target(scaled)))
        predictions.append(pred)
        row = row.copy()
        row[0] = pred
        window_values = np.vstack([window_values[1:], scaler.transform(row[None]).astype("float32")])
    return np.array(predictions)


def future_frame(last_date, horizon, future=None):
    days = pd.DataFrame({"date": pd.date_range(pd.Timestamp(last_date) + pd.Timedelta(days=1), periods=horizon)})
    if future is not None:
        cols = [c for c in ("onpromotion", "is_holiday") if c in future]
        known = future[["date", *cols]].assign(date=pd.to_datetime(future["date"]))
        days = days.merge(known, on="date", how="left")
    return model_frame(days.fillna({"onpromotion": 0, "is_holiday": 0}))


def seasonal_naive_forecast(history, horizon):
    history = history.sort_values("date")
    last7 = history["sales"].to_numpy(dtype=float)[-7:]
    dates = pd.date_range(pd.to_datetime(history["date"]).max() + pd.Timedelta(days=1), periods=horizon)
    return pd.DataFrame({"date": dates, "predicted_sales": np.resize(last7, horizon)})


class Predictor:
    def __init__(self, models_dir=MODELS_DIR):
        self.models_dir = Path(models_dir)
        self._cache = {}

    def available(self):
        return sorted(p.stem for p in self.models_dir.glob("*.json"))

    def has_model(self, store_nbr, family):
        return (self.models_dir / f"{model_key(store_nbr, family)}.json").exists()

    def _load(self, key):
        if key not in self._cache:
            from tensorflow import keras

            meta = json.loads((self.models_dir / f"{key}.json").read_text())
            if meta["features"] != MODEL_FEATURES:
                raise ValueError(f"{key} modeli farklı özellik sırasıyla eğitilmiş: {meta['features']}")
            model = keras.models.load_model(self.models_dir / f"{key}.keras")
            self._cache[key] = (model, meta, StandardScaler.from_dict(meta["scaler"]))
        return self._cache[key]

    def predict(self, store_nbr, family, history, horizon=7, future=None):
        if horizon not in SUPPORTED_HORIZONS:
            raise ValueError(f"horizon {SUPPORTED_HORIZONS} değerlerinden biri olmalı")
        key = model_key(store_nbr, family)
        if not (self.models_dir / f"{key}.json").exists():
            raise FileNotFoundError(f"{key} için eğitilmiş model yok")
        model, meta, scaler = self._load(key)

        history = history.sort_values("date")
        window = meta["window"]
        if len(history) < window:
            raise ValueError(f"En az {window} günlük geçmiş gerekli, {len(history)} verildi")
        past = model_frame(history.tail(window))
        if past["sales"].isna().any():
            raise ValueError("Geçmiş satışlarda boş değer var")
        upcoming = future_frame(past.index[-1], horizon, future)
        preds = recursive_forecast(model, scaler.transform(past.to_numpy()), upcoming, scaler)
        return pd.DataFrame({"date": upcoming.index, "predicted_sales": preds})
