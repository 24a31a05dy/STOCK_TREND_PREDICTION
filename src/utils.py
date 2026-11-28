"""
utils.py
Small helper functions used by other modules.
"""
import random
from pathlib import Path

import numpy as np

import config


def ensure_dir(path: Path) -> Path:
    """Create a directory if it does not exist and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_name(ticker: str) -> str:
    """Make a ticker safe for file names (e.g. ^GSPC -> GSPC, TCS.NS -> TCS_NS)."""
    return ticker.upper().replace("^", "").replace(".", "_")


def get_model_path(ticker: str) -> Path:
    """Path where the trained model for a ticker is saved."""
    ensure_dir(config.MODEL_DIR)
    return config.MODEL_DIR / f"{_safe_name(ticker)}_model.keras"


def get_scaler_path(ticker: str) -> Path:
    """Path where the fitted scaler for a ticker is saved."""
    ensure_dir(config.MODEL_DIR)
    return config.MODEL_DIR / f"{_safe_name(ticker)}_scaler.pkl"


def set_seeds(seed: int = config.RANDOM_SEED) -> None:
    """Set random seeds so results are more reproducible."""
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def format_price(value: float, symbol: str = "$") -> str:
    """Format a number as a price, e.g. 1234.5 -> $1,234.50"""
    return f"{symbol}{value:,.2f}"


def format_percent(value: float) -> str:
    """Format a number as a percentage with sign, e.g. 2.345 -> +2.35%"""
    return f"{value:+.2f}%"