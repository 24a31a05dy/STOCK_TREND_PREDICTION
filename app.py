"""
app.py - Streamlit dashboard (modern UI). Run with: streamlit run app.py
"""
import html
from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import config
from src import visualization as viz
from src.auth import authenticate, register_user
from src.data_loader import DataLoadError, get_company_info, load_stock_data
from src.evaluate import evaluate_model
from src.predict import forecast_future
from src.preprocessing import create_sequences, prepare_data
from src.styles import CSS, hero, steps, ticker_strip, trend_card
from src.train import load_model_and_scaler, model_exists, train_model
from src.utils import format_percent

st.set_page_config(page_title="LSTM Stock Trend Predictor", page_icon="📈", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

HISTORY = {"3 Years": 3, "5 Years": 5, "10 Years": 10, "Max": None}
PULSE = ("AAPL", "MSFT", "TSLA", "NVDA", "^GSPC")


# ---------------- Cached helpers ----------------
@st.cache_data(show_spinner=False, ttl=3600)
def get_data(ticker, start, end):
    return load_stock_data(ticker, start, end)


@st.cache_data(show_spinner=False, ttl=3600)
def get_info(ticker):
    return get_company_info(ticker)


@st.cache_data(show_spinner=False, ttl=600)
def get_market_pulse(symbols):
    rows = []
    try:
        close = yf.download(list(symbols), period="7d", auto_adjust=True, progress=False)["Close"]
        for s in symbols:
            c = close[s].dropna()
            rows.append((s, float(c.iloc[-1]), float((c.iloc[-1] / c.iloc[-2] - 1) * 100)))
    except Exception:
        pass
    return rows


# ---------------- Chart helpers ----------------
def style(fig):
    """Dark, transparent look so charts blend into the page."""
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(255,255,255,0.03)", font=dict(family="Inter"),
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


def add_range_buttons(fig):
    fig.update_xaxes(rangeselector=dict(
        bgcolor="rgba(99,102,241,.25)",
        buttons=[dict(count=1, label="1M", step="month", stepmode="backward"),
                 dict(count=6, label="6M", step="month", stepmode="backward"),
                 dict(count=1, label="1Y", step="year", stepmode="backward"),
                 dict(step="all", label="All")]))
    return fig


def line_chart(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close",
                             line=dict(color="#8b5cf6", width=2)))
    for n, color in ((config.MA_SHORT, "#f59e0b"), (config.MA_LONG, "#06b6d4")):
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(n).mean(),
                                 name=f"{n}-day MA", line=dict(color=color, width=1.4)))
    fig.update_layout(title=f"{ticker} Closing Price", height=520, hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


def area_chart(df, ticker):
    recent = df["Close"].iloc[-252:]
    fig = go.Figure(go.Scatter(x=recent.index, y=recent.values, mode="lines", fill="tozeroy",
                               line=dict(color="#8b5cf6", width=2.5),
                               fillcolor="rgba(139,92,246,0.18)", name="Close"))
    fig.update_yaxes(range=[recent.min() * 0.97, recent.max() * 1.02])
    fig.update_layout(title=f"{ticker}: Last 12 Months", height=340, hovermode="x unified")
    return fig


# ---------------- Authentication gate ----------------
if not st.session_state.get("logged_in"):
    st.markdown(hero("Stock Trend Predictor",
                     "Sign in to train LSTM models and forecast market trends.",
                     "🔐 Secure access"), unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        login_tab, register_tab = st.tabs(["🔑 Login", "📝 Register"])
        with login_tab:
            with st.form("login_form"):
                login_email = st.text_input("Email")
                login_password = st.text_input("Password", type="password")
                if st.form_submit_button("Login", type="primary", width="stretch"):
                    ok, name = authenticate(login_email, login_password)
                    if ok:
                        st.session_state["logged_in"] = True
                        st.session_state["username"] = name
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")
        with register_tab:
            with st.form("register_form"):
                reg_name = st.text_input("Username")
                reg_email = st.text_input("Email ")
                reg_password = st.text_input("Password ", type="password")
                reg_confirm = st.text_input("Confirm password", type="password")
                if st.form_submit_button("Create account", type="primary", width="stretch"):
                    if reg_password != reg_confirm:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = register_user(reg_name, reg_email, reg_password)
                        (st.success if ok else st.error)(msg)
    st.stop()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown(f"<div class='user-card'>👤 <b>{html.escape(st.session_state['username'])}</b>"
                f"<br><span>● Signed in</span></div>", unsafe_allow_html=True)
    if st.button("Logout", width="stretch"):
        st.session_state.clear()
        st.rerun()

    st.markdown("#### 📊 Stock")
    choice = st.selectbox("Choose a stock", list(config.POPULAR_TICKERS) + ["Custom..."])
    if choice == "Custom...":
        ticker = st.text_input("Enter ticker", value="AAPL").strip().upper()
    else:
        ticker = config.POPULAR_TICKERS[choice]
    history_label = st.select_slider("History", options=list(HISTORY), value="10 Years")

    st.markdown("#### 🧠 Model")
    lookback = st.slider("Lookback window (days)", 30, 120, config.LOOKBACK_WINDOW, 10)
    epochs = st.slider("Epochs", 5, 100, config.EPOCHS, 5)
    batch_size = st.selectbox("Batch size", [16, 32, 64], index=1)

    st.markdown("#### 🔮 Forecast")
    forecast_days = st.slider("Forecast days", 1, config.MAX_FORECAST_DAYS,
                              config.DEFAULT_FORECAST_DAYS)

    st.markdown("---")
    train_clicked = st.button("🚀 Train Model", type="primary", width="stretch")
    load_clicked = st.button("📂 Load Saved Model", width="stretch",
                             disabled=not (ticker and model_exists(ticker)))

years = HISTORY[history_label]
today = pd.Timestamp.today().normalize()
start_date = (today - pd.DateOffset(years=years)) if years else pd.Timestamp("2005-01-01")
end_date = today

# ---------------- Header ----------------
st.markdown(hero("Stock Market Trend Prediction",
                 "LSTM neural network · live Yahoo Finance data · 1 to 30 day forecasts",
                 "🤖 AI-powered"), unsafe_allow_html=True)

pulse = get_market_pulse(PULSE)
if pulse:
    st.markdown(ticker_strip(pulse), unsafe_allow_html=True)

# ---------------- Load data ----------------
try:
    df = get_data(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
except DataLoadError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Unexpected error while loading data: {e}")
    st.stop()

if st.session_state.get("ticker") != ticker:
    st.session_state.pop("results", None)
    st.session_state["ticker"] = ticker

# ---------------- Train / Load actions ----------------
if train_clicked:
    try:
        prepared = prepare_data(df, lookback=lookback)
        bar = st.sidebar.progress(0.0, text="Training...")

        def on_epoch(e, total, logs):
            bar.progress(e / total, text=f"Epoch {e}/{total}  val_loss={logs.get('val_loss', 0):.5f}")

        with st.spinner("Training LSTM... this can take a few minutes"):
            model, history = train_model(prepared, ticker, epochs=epochs,
                                         batch_size=batch_size, progress_fn=on_epoch)
        bar.empty()
        st.session_state["results"] = {
            "model": model, "prepared": prepared, "history": history,
            "eval": evaluate_model(model, prepared), "lookback": lookback,
        }
        st.toast("Training complete! Open the next tabs.", icon="🚀")
    except Exception as e:
        st.sidebar.error(f"Training failed: {e}")

if load_clicked:
    try:
        model, scaler = load_model_and_scaler(ticker)
        lb = int(model.input_shape[1])
        prepared = prepare_data(df, lookback=lb)
        scaled = scaler.transform(df[[config.FEATURE_COLUMN]].to_numpy(dtype=float))
        X_test, y_test = create_sequences(scaled, prepared.split_index, len(df), lb)
        prepared = replace(prepared, scaler=scaler, X_test=X_test, y_test=y_test)
        st.session_state["results"] = {
            "model": model, "prepared": prepared, "history": None,
            "eval": evaluate_model(model, prepared), "lookback": lb,
        }
        st.toast("Saved model loaded!", icon="📂")
    except Exception as e:
        st.sidebar.error(f"Could not load model: {e}")

results = st.session_state.get("results")

# ---------------- Tabs ----------------
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Overview", "📊 Data Explorer",
                                  "🧠 Training & Evaluation", "🔮 Forecast"])

with tab1:
    info = get_info(ticker)
    title = ticker if info["name"] == ticker else f"{info['name']} ({ticker})"
    st.subheader(title)
    last, prev = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest close", f"{last:,.2f} {info['currency']}",
              format_percent((last - prev) / prev * 100))
    c2.metric("52-week high", f"{df['High'].iloc[-252:].max():,.2f}")
    c3.metric("52-week low", f"{df['Low'].iloc[-252:].min():,.2f}")
    c4.metric("Data rows", f"{len(df):,}")
    st.plotly_chart(style(area_chart(df, ticker)), width="stretch")
    st.caption(f"Sector: {info['sector']}  |  Exchange: {info['exchange']}  |  "
               f"Data: {df.index[0].date()} to {df.index[-1].date()}")
    st.markdown("##### ⚡ How it works")
    st.markdown(steps(), unsafe_allow_html=True)
    st.info("👈 Use the sidebar to **Train Model**, then open the Training and Forecast tabs.")

with tab2:
    kind = st.radio("Chart type", ["Candlestick", "Line"], horizontal=True)
    fig = viz.candlestick_chart(df, ticker) if kind == "Candlestick" else line_chart(df, ticker)
    st.plotly_chart(add_range_buttons(style(fig)), width="stretch")
    st.plotly_chart(style(viz.volume_chart(df, ticker)), width="stretch")
    with st.expander("📄 Raw data"):
        st.dataframe(df.sort_index(ascending=False), width="stretch")

with tab3:
    if results is None:
        st.info("Click **Train Model** (or **Load Saved Model**) in the sidebar.")
    else:
        m = results["eval"]["metrics"]
        cols = st.columns(5)
        cols[0].metric("RMSE", f"{m['RMSE']:.2f}")
        cols[1].metric("MAE", f"{m['MAE']:.2f}")
        cols[2].metric("MAPE", f"{m['MAPE (%)']:.2f}%")
        cols[3].metric("R²", f"{m['R2']:.3f}")
        cols[4].metric("Direction acc.", f"{m['Directional Accuracy (%)']:.1f}%")
        r2 = m["R2"]
        quality = "🟢 Excellent fit" if r2 > 0.95 else "🟡 Good fit" if r2 > 0.85 else "🟠 Needs more training"
        st.info(f"**Model quality:** {quality} (R² = {r2:.3f}). Directional accuracy near 50% "
                f"is normal for price-only LSTM models.")
        if results["history"]:
            st.plotly_chart(style(viz.loss_curve(results["history"])), width="stretch")
        ev = results["eval"]
        st.plotly_chart(style(viz.actual_vs_predicted_chart(
            ev["dates"], ev["actual"], ev["predicted"], ticker)), width="stretch")

with tab4:
    if results is None:
        st.info("Train or load a model first.")
    else:
        with st.spinner("Forecasting..."):
            fc = forecast_future(results["model"], results["prepared"].scaler, df,
                                 days=forecast_days, lookback=results["lookback"])
        c1, c2, c3 = st.columns([1.5, 1, 1])
        with c1:
            st.markdown(trend_card(fc["trend"], fc["change_pct"], fc["end_price"],
                                   fc["last_close"], forecast_days), unsafe_allow_html=True)
        c2.metric("Last close", f"{fc['last_close']:,.2f}")
        c3.metric(f"Price in {forecast_days} days", f"{fc['end_price']:,.2f}",
                  format_percent(fc["change_pct"]))
        st.plotly_chart(style(viz.forecast_chart(df, fc["forecast_df"], ticker)),
                        width="stretch")
        st.dataframe(fc["forecast_df"].style.format("{:,.2f}"), width="stretch")
        st.download_button("⬇️ Download forecast CSV", fc["forecast_df"].to_csv().encode(),
                           file_name=f"{ticker}_forecast.csv", mime="text/csv")
        st.warning("Recursive forecasts get less reliable the further ahead they go. "
                   "Educational use only; not financial advice.")