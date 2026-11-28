"""
preprocessing.py
Turns a raw price DataFrame into LSTM-ready arrays.

Pipeline:  DataFrame -> chronological split -> scale (fit on train only)
           -> sliding windows -> X, y arrays
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import config


@dataclass
class PreparedData:
    """Everything the training and evaluation steps need, in one object."""
    X_train: np.ndarray        # shape (samples, lookback, 1), scaled
    y_train: np.ndarray        # shape (samples,), scaled
    X_test: np.ndarray         # shape (samples, lookback, 1), scaled
    y_test: np.ndarray         # shape (samples,), scaled
    scaler: MinMaxScaler       # fitted on training data only
    test_dates: pd.DatetimeIndex   # date of each test target
    y_test_actual: np.ndarray  # real (unscaled) test prices, shape (samples,)
    lookback: int
    split_index: int           # row where the test period starts


def create_sequences(scaled: np.ndarray, start: int, end: int, lookback: int):
    """
    Build sliding windows.
    For each target position i in [start, end), the input is the previous
    `lookback` scaled values and the output is the value at position i.
    """
    X, y = [], []
    for i in range(start, end):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])
    X = np.array(X).reshape(-1, lookback, 1)   # LSTM needs 3D input
    y = np.array(y)
    return X, y


def prepare_data(df: pd.DataFrame,
                 lookback: int = config.LOOKBACK_WINDOW,
                 train_split: float = config.TRAIN_SPLIT,
                 feature: str = config.FEATURE_COLUMN) -> PreparedData:
    """Split, scale, and window the data. No shuffling (time series)."""
    if feature not in df.columns:
        raise ValueError(f"Column '{feature}' not found in data.")

    values = df[[feature]].to_numpy(dtype=float)          # shape (n, 1)
    n = len(values)
    split_index = int(n * train_split)

    if split_index <= lookback:
        raise ValueError(
            f"Not enough data: {n} rows with lookback {lookback}. "
            "Use an earlier start date or a smaller lookback."
        )
    if n - split_index < 10:
        raise ValueError("Test set is too small. Use more data.")

    # Fit the scaler on TRAINING rows only to avoid data leakage
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(values[:split_index])
    scaled = scaler.transform(values)

    # Train targets: positions lookback .. split_index-1
    X_train, y_train = create_sequences(scaled, lookback, split_index, lookback)
    # Test targets: positions split_index .. n-1
    # (their windows may reach back into the training period, which is fine)
    X_test, y_test = create_sequences(scaled, split_index, n, lookback)

    return PreparedData(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        test_dates=df.index[split_index:],
        y_test_actual=values[split_index:, 0],
        lookback=lookback,
        split_index=split_index,
    )


def inverse_scale(scaled_values: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """Convert scaled values (0-1) back to real prices. Returns a 1D array."""
    arr = np.asarray(scaled_values, dtype=float).reshape(-1, 1)
    return scaler.inverse_transform(arr).ravel()


def get_last_window(df: pd.DataFrame, scaler: MinMaxScaler,
                    lookback: int = config.LOOKBACK_WINDOW,
                    feature: str = config.FEATURE_COLUMN) -> np.ndarray:
    """
    Scaled most-recent `lookback` prices, shaped (1, lookback, 1).
    Used by predict.py to forecast future days.
    """
    if len(df) < lookback:
        raise ValueError(f"Need at least {lookback} rows to build a window.")
    last = df[[feature]].to_numpy(dtype=float)[-lookback:]
    return scaler.transform(last).reshape(1, lookback, 1)