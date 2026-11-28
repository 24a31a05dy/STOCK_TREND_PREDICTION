"""
data_loader.py
Downloads and validates historical stock data from Yahoo Finance.
This file does NOT import Streamlit; caching is handled in app.py.
"""
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

import config

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class DataLoadError(Exception):
    """Raised when stock data cannot be loaded or is not usable."""


def load_stock_data(ticker: str, start: str = config.DEFAULT_START_DATE,
                    end: str | None = None) -> pd.DataFrame:
    """
    Download daily OHLCV data for a ticker.

    Parameters
    ----------
    ticker : stock symbol, e.g. "AAPL" or "TCS.NS"
    start  : start date "YYYY-MM-DD"
    end    : end date "YYYY-MM-DD" (inclusive). None = today.

    Returns
    -------
    DataFrame indexed by Date with Open, High, Low, Close, Volume.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise DataLoadError("Please enter a stock ticker symbol.")

    # yfinance treats 'end' as exclusive, so add one day to include it
    end_param = None
    if end:
        end_param = (datetime.strptime(str(end), "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        df = yf.download(
            ticker,
            start=start,
            end=end_param,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise DataLoadError(
            f"Could not download data for '{ticker}'. Check your internet connection. ({exc})"
        ) from exc

    if df is None or df.empty:
        raise DataLoadError(
            f"No data found for '{ticker}'. Check the symbol "
            f"(Indian stocks need a suffix like .NS, e.g. TCS.NS)."
        )

    return _clean_dataframe(df, ticker)


def _clean_dataframe(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Flatten columns, keep OHLCV, remove bad rows, and validate size."""
    # Newer yfinance versions return MultiIndex columns like ('Close', 'AAPL')
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataLoadError(f"Downloaded data is missing columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()

    # Remove timezone info, sort by date, drop duplicates and empty rows
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna()
    df = df[df["Close"] > 0]

    if len(df) < config.MIN_DATA_ROWS:
        raise DataLoadError(
            f"Only {len(df)} rows found for '{ticker}'. "
            f"At least {config.MIN_DATA_ROWS} are needed. Try an earlier start date."
        )

    return df


def get_company_info(ticker: str) -> dict:
    """
    Get basic company details for the Overview tab.
    Never raises: falls back to defaults if Yahoo does not respond.
    """
    ticker = ticker.strip().upper()
    info = {"name": ticker, "currency": "USD", "sector": "N/A", "exchange": "N/A"}
    try:
        raw = yf.Ticker(ticker).info
        info["name"] = raw.get("longName") or raw.get("shortName") or ticker
        info["currency"] = raw.get("currency", "USD")
        info["sector"] = raw.get("sector", "N/A")
        info["exchange"] = raw.get("exchange", "N/A")
    except Exception:
        pass
    return info