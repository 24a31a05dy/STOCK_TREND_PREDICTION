"""
model.py
Defines the LSTM architecture. Only builds and compiles; does NOT train.
"""
from tensorflow import keras
from tensorflow.keras import layers

import config


def build_lstm_model(lookback: int = config.LOOKBACK_WINDOW,
                     n_features: int = 1,
                     lstm_units: int = config.LSTM_UNITS,
                     dense_units: int = config.DENSE_UNITS,
                     dropout: float = config.DROPOUT_RATE,
                     learning_rate: float = config.LEARNING_RATE) -> keras.Model:
    """
    Stacked LSTM:
      Input (lookback, 1)
      -> LSTM(units, return_sequences=True) -> Dropout
      -> LSTM(units)                        -> Dropout
      -> Dense(dense_units, relu)
      -> Dense(1)   # next-day scaled price
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(lookback, n_features)),
            layers.LSTM(lstm_units, return_sequences=True),
            layers.Dropout(dropout),
            layers.LSTM(lstm_units),
            layers.Dropout(dropout),
            layers.Dense(dense_units, activation="relu"),
            layers.Dense(1),
        ],
        name="stock_lstm",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=["mae"],
    )
    return model