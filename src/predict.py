"""
predict.py
Forecasts future prices recursively and labels the trend.

Recursive forecasting: predict day 1, append it to the window,
drop the oldest day, then predict day 2, and so on.
"""
import numpy as np
import pandas as pd

import config
from src.preprocessing import get_last_window, inverse_scale


def forecast_future(model, scaler, df: pd.DataFrame,
                    days: int = config.DEFAULT_FORECAST_DAYS,
                    lookback: int = config.LOOKBACK_WINDOW) -> dict:
    """
    Forecast the next `days` trading days.

    Returns
    -------
    dict with:
      forecast_df : DataFrame (index = Date, column = Predicted Close)
      last_close  : latest real closing price
      end_price   : forecast price on the final day
      change_pct  : % change from last_close to end_price
      trend       : "Bullish" or "Bearish"
    """
    days = int(max(1, min(days, config.MAX_FORECAST_DAYS)))

    window = get_last_window(df, scaler, lookback)    # shape (1, lookback, 1)
    scaled_preds = []

    for _ in range(days):
        next_scaled = float(model.predict(window, verbose=0)[0, 0])
        scaled_preds.append(next_scaled)
        # slide the window: drop oldest value, add the new prediction
        window = np.append(window[:, 1:, :], [[[next_scaled]]], axis=1)

    prices = inverse_scale(np.array(scaled_preds), scaler)

    # Future dates: business days after the last date in the data
    last_date = df.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=days)

    forecast_df = pd.DataFrame({"Predicted Close": prices}, index=future_dates)
    forecast_df.index.name = "Date"

    last_close = float(df[config.FEATURE_COLUMN].iloc[-1])
    end_price = float(prices[-1])
    change_pct = (end_price - last_close) / last_close * 100

    return {
        "forecast_df": forecast_df,
        "last_close": last_close,
        "end_price": end_price,
        "change_pct": float(change_pct),
        "trend": "Bullish" if end_price > last_close else "Bearish",
    }