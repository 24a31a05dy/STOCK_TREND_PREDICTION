"""
app.py
Streamlit dashboard. Run with:  streamlit run app.py
"""
from dataclasses import replace
from src.auth import authenticate, register_user

import pandas as pd
import streamlit as st

import config
from src.data_loader import DataLoadError, get_company_info, load_stock_data
from src.evaluate import evaluate_model
from src.predict import forecast_future
from src.preprocessing import create_sequences, prepare_data
from src.train import load_model_and_scaler, model_exists, train_model
from src.utils import format_percent
from src import visualization as viz

st.set_page_config(page_title="LSTM Stock Trend Predictor", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False, ttl=3600)
def get_data(ticker, start, end):
    return load_stock_data(ticker, start, end)


@st.cache_data(show_spinner=False, ttl=3600)
def get_info(ticker):
    return get_company_info(ticker)

# ---------------- Authentication gate ----------------
if not st.session_state.get("logged_in"):
    st.title("🔐 LSTM Stock Trend Predictor")
    st.caption("Please log in or create an account to continue.")
    login_tab, register_tab = st.tabs(["Login", "Register"])

    with login_tab:
        with st.form("login_form"):
            login_email = st.text_input("Email")
            login_password = st.text_input("Password", type="password")
            if st.form_submit_button("Login", type="primary"):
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
            if st.form_submit_button("Create account"):
                if reg_password != reg_confirm:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = register_user(reg_name, reg_email, reg_password)
                    (st.success if ok else st.error)(msg)

    st.stop()   # nothing below runs until the user is logged in

with st.sidebar:
    st.write(f"👤 Logged in as **{st.session_state['username']}**")
    if st.button("Logout", width="stretch"):
        st.session_state.clear()
        st.rerun()


# ---------------- Sidebar ----------------
st.sidebar.title("⚙️ Settings")
choice = st.sidebar.selectbox("Stock", list(config.POPULAR_TICKERS) + ["Custom..."])
if choice == "Custom...":
    ticker = st.sidebar.text_input("Enter ticker", value="AAPL").strip().upper()
else:
    ticker = config.POPULAR_TICKERS[choice]

start_date = st.sidebar.date_input("Start date", pd.to_datetime(config.DEFAULT_START_DATE))
end_date = st.sidebar.date_input("End date", pd.Timestamp.today())
lookback = st.sidebar.slider("Lookback window (days)", 30, 120, config.LOOKBACK_WINDOW, 10)
epochs = st.sidebar.slider("Epochs", 5, 100, config.EPOCHS, 5)
batch_size = st.sidebar.selectbox("Batch size", [16, 32, 64], index=1)
forecast_days = st.sidebar.slider("Forecast days", 1, config.MAX_FORECAST_DAYS,
                                  config.DEFAULT_FORECAST_DAYS)
train_clicked = st.sidebar.button("🚀 Train Model", type="primary", width="stretch")
load_clicked = st.sidebar.button("📂 Load Saved Model", width="stretch",
                                 disabled=not (ticker and model_exists(ticker)))

st.title("📈 Stock Market Trend Prediction Using LSTM")
st.caption("Educational project. Not financial advice.")

# ---------------- Load data ----------------
try:
    df = get_data(ticker, str(start_date), str(end_date))
except DataLoadError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"Unexpected error while loading data: {e}")
    st.stop()

# Forget old results if the ticker changed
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

        with st.spinner("Training LSTM..."):
            model, history = train_model(prepared, ticker, epochs=epochs,
                                         batch_size=batch_size, progress_fn=on_epoch)
        bar.empty()
        st.session_state["results"] = {
            "model": model, "prepared": prepared, "history": history,
            "eval": evaluate_model(model, prepared), "lookback": lookback,
        }
        st.sidebar.success("Training complete!")
    except Exception as e:
        st.sidebar.error(f"Training failed: {e}")

if load_clicked:
    try:
        model, scaler = load_model_and_scaler(ticker)
        lb = int(model.input_shape[1])
        prepared = prepare_data(df, lookback=lb)
        # Use the SAVED scaler so inputs match what the model was trained on
        scaled = scaler.transform(df[[config.FEATURE_COLUMN]].to_numpy(dtype=float))
        X_test, y_test = create_sequences(scaled, prepared.split_index, len(df), lb)
        prepared = replace(prepared, scaler=scaler, X_test=X_test, y_test=y_test)
        st.session_state["results"] = {
            "model": model, "prepared": prepared, "history": None,
            "eval": evaluate_model(model, prepared), "lookback": lb,
        }
        st.sidebar.success("Saved model loaded!")
    except Exception as e:
        st.sidebar.error(f"Could not load model: {e}")

results = st.session_state.get("results")

# ---------------- Tabs ----------------
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Data Explorer", "Training & Evaluation", "Forecast"])

with tab1:
    info = get_info(ticker)
    st.subheader(f"{info['name']} ({ticker})")
    last, prev = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest close", f"{last:,.2f} {info['currency']}",
              format_percent((last - prev) / prev * 100))
    c2.metric("52-week high", f"{df['High'].iloc[-252:].max():,.2f}")
    c3.metric("52-week low", f"{df['Low'].iloc[-252:].min():,.2f}")
    c4.metric("Data rows", f"{len(df):,}")
    st.write(f"**Sector:** {info['sector']}  |  **Exchange:** {info['exchange']}  |  "
             f"**Data:** {df.index[0].date()} to {df.index[-1].date()}")
    st.info("**How it works:** download prices → scale → build 60-day windows → train a "
            "2-layer LSTM → test on unseen data → forecast future days. "
            "Use the sidebar to train a model.")

with tab2:
    st.plotly_chart(viz.candlestick_chart(df, ticker), width="stretch")
    st.plotly_chart(viz.volume_chart(df, ticker), width="stretch")
    with st.expander("Raw data"):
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
        if results["history"]:
            st.plotly_chart(viz.loss_curve(results["history"]), width="stretch")
        else:
            st.caption("Loss curve is only available right after training.")
        ev = results["eval"]
        st.plotly_chart(
            viz.actual_vs_predicted_chart(ev["dates"], ev["actual"], ev["predicted"], ticker),
            width="stretch")

with tab4:
    if results is None:
        st.info("Train or load a model first.")
    else:
        with st.spinner("Forecasting..."):
            fc = forecast_future(results["model"], results["prepared"].scaler, df,
                                 days=forecast_days, lookback=results["lookback"])
        icon = "🟢" if fc["trend"] == "Bullish" else "🔴"
        c1, c2, c3 = st.columns(3)
        c1.metric("Trend", f"{icon} {fc['trend']}")
        c2.metric("Last close", f"{fc['last_close']:,.2f}")
        c3.metric(f"Price in {forecast_days} days", f"{fc['end_price']:,.2f}",
                  format_percent(fc["change_pct"]))
        st.plotly_chart(viz.forecast_chart(df, fc["forecast_df"], ticker), width="stretch")
        st.dataframe(fc["forecast_df"].style.format("{:,.2f}"), width="stretch")
        st.warning("Recursive forecasts get less reliable the further ahead they go. "
                   "Educational use only; not financial advice.")