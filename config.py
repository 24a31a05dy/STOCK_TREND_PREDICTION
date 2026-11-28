"""
config.py
Central place for all project settings.
Change values here instead of editing other files.
"""
from pathlib import Path

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"

# ---------- Data settings ----------
DEFAULT_TICKER = "AAPL"
POPULAR_TICKERS = {
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "Google (GOOGL)": "GOOGL",
    "Amazon (AMZN)": "AMZN",
    "Tesla (TSLA)": "TSLA",
    "NVIDIA (NVDA)": "NVDA",
    "Reliance (RELIANCE.NS)": "RELIANCE.NS",
    "TCS (TCS.NS)": "TCS.NS",
    "Infosys (INFY.NS)": "INFY.NS",
    "S&P 500 (^GSPC)": "^GSPC",
}
DEFAULT_START_DATE = "2015-01-01"
MIN_DATA_ROWS = 200          # minimum rows needed to train

# ---------- Preprocessing settings ----------
FEATURE_COLUMN = "Close"
LOOKBACK_WINDOW = 60         # days of history used to predict the next day
TRAIN_SPLIT = 0.8            # 80% train, 20% test (chronological)

# ---------- Model settings ----------
LSTM_UNITS = 50
DENSE_UNITS = 25
DROPOUT_RATE = 0.2
LEARNING_RATE = 0.001

# ---------- Training settings ----------
EPOCHS = 30
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.1
EARLY_STOPPING_PATIENCE = 5
RANDOM_SEED = 42

# ---------- Forecast settings ----------
DEFAULT_FORECAST_DAYS = 7
MAX_FORECAST_DAYS = 30

# ---------- Chart settings ----------
MA_SHORT = 50
MA_LONG = 200