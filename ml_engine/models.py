from functools import partial

from tensorflow import keras
from tensorflow.keras import layers


def _compile(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model


def build_dense(window, n_features, horizon=1, units=(64, 32), dropout=0.1, lr=1e-3):
    inputs = keras.Input((window, n_features))
    x = layers.Flatten()(inputs)
    for u in units:
        x = layers.Dense(u, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
    return _compile(keras.Model(inputs, layers.Dense(horizon)(x), name="dense"), lr)


def _build_recurrent(cell, name, window, n_features, horizon=1, units=(64, 32), dropout=0.2, lr=1e-3):
    inputs = keras.Input((window, n_features))
    x = inputs
    for i, u in enumerate(units):
        x = cell(u, return_sequences=i < len(units) - 1)(x)
        x = layers.Dropout(dropout)(x)
    return _compile(keras.Model(inputs, layers.Dense(horizon)(x), name=name), lr)


build_lstm = partial(_build_recurrent, layers.LSTM, "lstm")
build_gru = partial(_build_recurrent, layers.GRU, "gru")

BUILDERS = {"dense": build_dense, "lstm": build_lstm, "gru": build_gru}


def train(model, train_data, val_data, epochs=100, batch_size=32, patience=10):
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    X, y = train_data
    return model.fit(X, y, validation_data=val_data, epochs=epochs, batch_size=batch_size,
                     callbacks=[early_stop], verbose=0)
