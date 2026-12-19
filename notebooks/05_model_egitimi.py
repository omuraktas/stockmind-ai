import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from ml_engine import dataset, evaluation, models, predictor
from ml_engine.data_merger import merged_path

STORE, FAMILY = 44, "GROCERY I"
WINDOW = 30
EPOCHS, BATCH_SIZE = 100, 32
CONFIGS = {
    "dense": [{"units": (64, 32), "lr": 1e-3}, {"units": (128,), "lr": 1e-3}],
    "lstm": [{"units": (64, 32), "lr": 1e-3}, {"units": (32,), "lr": 5e-3}],
    "gru": [{"units": (64, 32), "lr": 1e-3}, {"units": (32,), "lr": 5e-3}],
}

tf.random.set_seed(42)
np.random.seed(42)
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(merged_path())
series = df[(df["store_nbr"] == STORE) & (df["family"] == FAMILY)].sort_values("date")
print(f"Seri: mağaza {STORE}, {FAMILY} – {len(series)} gün")

frame = dataset.model_frame(series)
values = frame.to_numpy()
n_train, n_val = dataset.split_sizes(len(values))
print(f"Eğitim {n_train} gün, doğrulama {n_val} gün, test {len(values) - n_train - n_val} gün")
print("Test dönemi:", frame.index[n_train + n_val].date(), "→", frame.index[-1].date())

scaler = dataset.StandardScaler().fit(values[:n_train])
scaled = scaler.transform(values)
X, y, t = dataset.make_windows(scaled, WINDOW)
splits = dataset.split_windows(X, y, t, n_train, n_val)
X_train, y_train, _ = splits["train"]
X_val, y_val, t_val = splits["val"]
X_test, y_test, t_test = splits["test"]
n_features = X.shape[2]
sales = values[:, 0]
y_val_true, y_test_true = sales[t_val], sales[t_test]

test_predictions = evaluation.baseline_predictions(sales, t_test)
print("\nBaseline sonuçları (test):")
print(evaluation.compare(test_predictions, y_test_true).round(2))

def predict_sales(model, X_):
    return np.clip(scaler.inverse_target(model.predict(X_, verbose=0).ravel()), 0, None)


trained = {}
for name, configs in CONFIGS.items():
    for cfg in configs:
        model = models.BUILDERS[name](WINDOW, n_features, units=cfg["units"], lr=cfg["lr"])
        history = models.train(model, (X_train, y_train), (X_val, y_val), epochs=EPOCHS, batch_size=BATCH_SIZE)
        val_mae = evaluation.mae(y_val_true, predict_sales(model, X_val))
        print(f"{name:5s} {cfg} epoch={len(history.history['loss'])} doğrulama MAE={val_mae:.2f}")
        if name not in trained or val_mae < trained[name][3]:
            trained[name] = (model, history, cfg, val_mae)

for name, (model, _, cfg, _) in trained.items():
    test_predictions[f"{name} {cfg['units']}"] = predict_sales(model, X_test)
comparison = evaluation.compare(test_predictions, y_test_true)
print("\nTest karşılaştırması:\n", comparison.round(3))
(ROOT / "reports").mkdir(exist_ok=True)
comparison.to_csv(ROOT / "reports" / "model_comparison.csv")

fig, axes = plt.subplots(1, len(trained), figsize=(5 * len(trained), 3.5), sharey=True)
for ax, (name, (_, history, cfg, _)) in zip(np.atleast_1d(axes), trained.items()):
    ax.plot(history.history["loss"], label="eğitim")
    ax.plot(history.history["val_loss"], label="doğrulama")
    ax.set(title=f"{name} {cfg['units']}", xlabel="epoch", ylabel="MSE (ölçekli)")
    ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "11_kayip_egrileri.png", dpi=120)
plt.close(fig)

best_type = min(trained, key=lambda n: trained[n][3])
best_model, _, best_cfg, best_val_mae = trained[best_type]
test_dates = frame.index[t_test]
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(test_dates, y_test_true, label="Gerçek satış")
ax.plot(test_dates, predict_sales(best_model, X_test), label=f"Tahmin ({best_type})")
ax.plot(test_dates, test_predictions["same_day_last_week"], label="Baseline: geçen hafta", alpha=0.5)
ax.set(title=f"Mağaza {STORE}, {FAMILY} – test dönemi", xlabel="Tarih", ylabel="Satış")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "12_gercek_vs_tahmin.png", dpi=120)
plt.close(fig)

best_metrics = evaluation.all_metrics(y_test_true, predict_sales(best_model, X_test))
path = predictor.save_model(best_model, STORE, FAMILY, scaler, WINDOW, metrics=best_metrics,
                            model_name=f"{best_type} {best_cfg['units']}")
print(f"\nEn iyi model: {best_type} {best_cfg} (doğrulama MAE {best_val_mae:.2f}) -> {path.relative_to(ROOT)}")

HORIZON = 30
test_start = n_train + n_val
errors = []
for origin in range(test_start, len(values) - HORIZON + 1):
    preds = predictor.recursive_forecast(best_model, scaled[origin - WINDOW:origin],
                                         frame.iloc[origin:origin + HORIZON], scaler)
    actual = sales[origin:origin + HORIZON]
    errors.append(np.abs(actual - preds))
if not errors:
    sys.exit(f"Test dönemi {HORIZON} günlük ufuk analizi için çok kısa (deneme verisi). Tam veriyle çalıştır.")
errors = np.array(errors)
step_mae = errors.mean(axis=0)
for h in predictor.SUPPORTED_HORIZONS:
    print(f"{h:2d} günlük tahmin: ortalama MAE {errors[:, :h].mean():.2f}  (yalnızca {h}. gün: {step_mae[h - 1]:.2f})")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, HORIZON + 1), step_mae, marker="o", markersize=3)
ax.set(title=f"Tahmin ufkuna göre hata ({len(errors)} başlangıç noktası)", xlabel="Kaç gün sonrası", ylabel="MAE")
fig.tight_layout()
fig.savefig(FIG_DIR / "13_ufuk_hatasi.png", dpi=120)
plt.close(fig)
print("Grafikler reports/figures/ altına kaydedildi.")
