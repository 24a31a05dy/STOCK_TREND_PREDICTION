"""
visualization.py
Builds all Plotly figures. Every function takes data and returns a figure.
No Streamlit imports: app.py displays the figures with st.plotly_chart().
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config

TEMPLATE = "plotly_white"
COLOR_UP = "#26a69a"
COLOR_DOWN = "#ef5350"
COLOR_ACTUAL = "#1f77b4"
COLOR_PRED = "#ff7f0e"
COLOR_FORECAST = "#d62728"


def candlestick_chart(df: pd.DataFrame, ticker: str,
                      ma_short: int = config.MA_SHORT,
                      ma_long: int = config.MA_LONG) -> go.Figure:
    """Candlestick chart with short and long moving averages."""
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing_line_color=COLOR_UP,
        decreasing_line_color=COLOR_DOWN,
        name="Price",
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"].rolling(ma_short).mean(),
        mode="lines", name=f"{ma_short}-day MA",
        line=dict(color="#ff9800", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"].rolling(ma_long).mean(),
        mode="lines", name=f"{ma_long}-day MA",
        line=dict(color="#7b1fa2", width=1.5),
    ))
    fig.update_layout(
        title=f"{ticker} Price with Moving Averages",
        xaxis_title="Date", yaxis_title="Price",
        template=TEMPLATE, height=520,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified",
    )
    return fig


def volume_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Bar chart of trading volume, coloured by up/down day."""
    colors = [COLOR_UP if c >= o else COLOR_DOWN
              for o, c in zip(df["Open"], df["Close"])]
    fig = go.Figure(go.Bar(x=df.index, y=df["Volume"],
                           marker_color=colors, name="Volume"))
    fig.update_layout(
        title=f"{ticker} Trading Volume",
        xaxis_title="Date", yaxis_title="Shares traded",
        template=TEMPLATE, height=300, showlegend=False,
    )
    return fig


def loss_curve(history: dict) -> go.Figure:
    """Training vs validation loss per epoch."""
    epochs = list(range(1, len(history["loss"]) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=history["loss"], mode="lines+markers",
                             name="Training loss", line=dict(color=COLOR_ACTUAL)))
    if "val_loss" in history:
        fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"], mode="lines+markers",
                                 name="Validation loss", line=dict(color=COLOR_PRED)))
    fig.update_layout(
        title="Model Loss During Training",
        xaxis_title="Epoch", yaxis_title="Loss (MSE, scaled data)",
        template=TEMPLATE, height=380,
        legend=dict(orientation="h", y=1.1, x=0),
    )
    return fig


def actual_vs_predicted_chart(dates, actual, predicted, ticker: str) -> go.Figure:
    """Real prices vs model predictions on the test set."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=actual, mode="lines",
                             name="Actual", line=dict(color=COLOR_ACTUAL, width=2)))
    fig.add_trace(go.Scatter(x=dates, y=predicted, mode="lines",
                             name="Predicted", line=dict(color=COLOR_PRED, width=2)))
    fig.update_layout(
        title=f"{ticker}: Actual vs Predicted Price (Test Set)",
        xaxis_title="Date", yaxis_title="Price",
        template=TEMPLATE, height=450,
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified",
    )
    return fig


def forecast_chart(df: pd.DataFrame, forecast_df: pd.DataFrame,
                   ticker: str, history_days: int = 90) -> go.Figure:
    """Recent real prices followed by the forecast (dashed line)."""
    recent = df["Close"].iloc[-history_days:]
    last_date, last_close = recent.index[-1], float(recent.iloc[-1])

    # Start the forecast line at the last real point so the lines connect
    fx = [last_date] + list(forecast_df.index)
    fy = [last_close] + list(forecast_df["Predicted Close"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.index, y=recent.values, mode="lines",
                             name="Recent actual",
                             line=dict(color=COLOR_ACTUAL, width=2)))
    fig.add_trace(go.Scatter(x=fx, y=fy, mode="lines+markers",
                             name="Forecast",
                             line=dict(color=COLOR_FORECAST, width=2, dash="dash")))
    fig.update_layout(
        title=f"{ticker}: {len(forecast_df)}-Day Forecast",
        xaxis_title="Date", yaxis_title="Price",
        template=TEMPLATE, height=450,
        legend=dict(orientation="h", y=1.08, x=0),
        hovermode="x unified",
    )
    return fig