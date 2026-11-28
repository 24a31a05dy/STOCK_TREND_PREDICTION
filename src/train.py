"""
train.py
Trains the LSTM, saves the best model + scaler, and reloads them later.
No Streamlit imports: the dashboard passes an optional callback instead.
"""
import joblib
from tensorflow import keras

import config
from src.model import build_lstm_model
from src.preprocessing import PreparedData
from src.utils import get_model_path, get_scaler_path, set_seeds


class EpochProgress(keras.callbacks.Callback):
    """Calls fn(current_epoch, total_epochs, logs) after every epoch."""

    def __init__(self, fn, total_epochs: int):
        super().__init__()
        self.fn = fn
        self.total_epochs = total_epochs

    def on_epoch_end(self, epoch, logs=None):
        self.fn(epoch + 1, self.total_epochs, logs or {})


def train_model(prepared: PreparedData,
                ticker: str,
                epochs: int = config.EPOCHS,
                batch_size: int = config.BATCH_SIZE,
                progress_fn=None):
    """
    Train a new model for `ticker`.

    Returns
    -------
    model   : the best model (lowest validation loss)
    history : dict with 'loss' and 'val_loss' lists (and mae)
    """
    set_seeds()

    model = build_lstm_model(lookback=prepared.lookback)
    model_path = get_model_path(ticker)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    if progress_fn is not None:
        callbacks.append(EpochProgress(progress_fn, epochs))

    history = model.fit(
        prepared.X_train,
        prepared.y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=config.VALIDATION_SPLIT,  # last 10% of train, in time order
        shuffle=False,                              # keep time order
        callbacks=callbacks,
        verbose=0,
    )

    # Reload the best checkpoint so we always return the best model
    best_model = keras.models.load_model(model_path)
    joblib.dump(prepared.scaler, get_scaler_path(ticker))

    return best_model, history.history


def model_exists(ticker: str) -> bool:
    """True if both the model and scaler files exist for this ticker."""
    return get_model_path(ticker).exists() and get_scaler_path(ticker).exists()


def load_model_and_scaler(ticker: str):
    """Load a previously trained model and its scaler."""
    if not model_exists(ticker):
        raise FileNotFoundError(
            f"No saved model for '{ticker}'. Train a model first."
        )
    model = keras.models.load_model(get_model_path(ticker))
    scaler = joblib.load(get_scaler_path(ticker))
    return model, scaler