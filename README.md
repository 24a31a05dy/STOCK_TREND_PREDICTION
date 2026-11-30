# 📈 Stock Market Trend Prediction Using LSTM Networks

An interactive web application that downloads historical stock data, trains an **LSTM (Long Short-Term Memory)** neural network, evaluates it on unseen data, and forecasts future prices with a **Bullish / Bearish** trend label. Built with Python, TensorFlow/Keras, and Streamlit.

**🔗 Live demo:** https://stocktrendprediction-ckbphcj2hxdzylyipejbjr.streamlit.app/
**💻 Source code:** https://github.com/24a31a05dy/STOCK_TREND_PREDICTION

---

## Table of Contents

1. [Features](#-features)
2. [Tech Stack](#-tech-stack)
3. [System Architecture](#-system-architecture)
4. [Folder Structure](#-folder-structure)
5. [How the LSTM Pipeline Works](#-how-the-lstm-pipeline-works)
6. [Model Architecture](#-model-architecture)
7. [Evaluation Metrics](#-evaluation-metrics)
8. [Dashboard Guide](#-dashboard-guide)
9. [Authentication](#-authentication)
10. [Installation and Setup](#-installation-and-setup)
11. [Deployment](#-deployment)
12. [Configuration](#-configuration)
13. [Limitations](#-limitations)
14. [Future Improvements](#-future-improvements)
15. [Screenshots](#-screenshots)
16. [Author](#-author)

---

## ✨ Features

- **Live data:** downloads daily OHLCV data from Yahoo Finance (US stocks, Indian `.NS` stocks, and indices).
- **User accounts:** register and log in with email and password (salted and hashed).
- **Interactive charts:** candlestick chart with 50/200-day moving averages, volume chart, loss curves, and actual vs predicted plots (Plotly).
- **Configurable training:** choose the lookback window, epochs, and batch size from the sidebar.
- **Model evaluation:** RMSE, MAE, MAPE, R², and directional accuracy on a held-out test set.
- **Future forecast:** predicts the next 1 to 30 trading days and labels the trend as Bullish or Bearish.
- **Model persistence:** trained models and scalers are saved per ticker and can be reloaded without retraining.
- **Error handling:** friendly messages for invalid tickers, empty data, and network failures.

---

## 🛠 Tech Stack

| Library | Purpose |
|---|---|
| **Python 3.10 – 3.13** | Programming language (3.11 recommended for deployment) |
| **Streamlit** | Web dashboard |
| **TensorFlow / Keras** | LSTM model |
| **Pandas, NumPy** | Data handling and array operations |
| **scikit-learn** | `MinMaxScaler` and error metrics |
| **yfinance** | Stock data download |
| **Plotly** | Interactive charts |
| **joblib** | Saving and loading the scaler |
| **SQLite** (built-in) | User account storage |

---

## 🏗 System Architecture

The project follows a **layered, modular design**. Each file has one job, and the Streamlit UI contains no machine-learning logic.

### 1. Overall System Architecture

```mermaid
flowchart TB
    U(["👤 User (Browser)"]) --> G{"Logged in?"}
    G -- No --> A["🔐 Authentication<br/>src/auth.py + SQLite"]
    A --> G
    G -- Yes --> APP["🖥 Presentation Layer<br/>app.py (Streamlit)"]

    APP --> CFG["⚙️ config.py<br/>Settings and defaults"]
    APP --> DL["📥 data_loader.py<br/>Download and validate"]
    APP --> PRE["🧹 preprocessing.py<br/>Scale, window, split"]
    APP --> TR["🏋 train.py<br/>Train, save, load"]
    APP --> EV["📏 evaluate.py<br/>Test metrics"]
    APP --> PR["🔮 predict.py<br/>Recursive forecast"]
    APP --> VIZ["📊 visualization.py<br/>Plotly charts"]

    DL --> YF[("☁️ Yahoo Finance<br/>yfinance API")]
    TR --> MD["🧠 model.py<br/>LSTM architecture"]
    TR --> SM[("💾 saved_models/<br/>model.keras + scaler.pkl")]
    PR --> SM
    A --> DB[("🗄 users.db<br/>SQLite")]
    UT["🛠 utils.py<br/>Paths, seeds, formatting"] -.-> TR
    UT -.-> PRE
```

### 2. ML Pipeline Workflow

```mermaid
flowchart LR
    A["Yahoo Finance<br/>OHLCV data"] --> B["Clean and validate<br/>(data_loader)"]
    B --> C["Chronological split<br/>80% train / 20% test"]
    C --> D["MinMax scaling<br/>(fit on train only)"]
    D --> E["Sliding windows<br/>60 days → next day"]
    E --> F["LSTM training<br/>EarlyStopping + Checkpoint"]
    F --> G["Test-set evaluation<br/>RMSE, MAE, MAPE, R², Direction"]
    F --> H["Recursive forecast<br/>next 1 to 30 days"]
    H --> I["Trend label<br/>Bullish / Bearish"]
    G --> J["Plotly dashboard"]
    I --> J
```

### 3. Layers and Responsibilities

| Layer | Files | Responsibility |
|---|---|---|
| **Presentation** | `app.py` | Sidebar, tabs, login screen, displays charts and metrics. The only file that imports Streamlit. |
| **Security** | `src/auth.py`, `users.db` | Registration and login with salted PBKDF2 password hashing. |
| **Data** | `src/data_loader.py`, `src/preprocessing.py` | Downloads, cleans, scales, windows, and splits the data. |
| **Model** | `src/model.py`, `src/train.py` | Defines the LSTM, trains it, saves and loads models and scalers. |
| **Evaluation and Prediction** | `src/evaluate.py`, `src/predict.py` | Test-set metrics, recursive forecasting, trend labelling. |
| **Visualization** | `src/visualization.py` | Builds all Plotly figures. |
| **Support** | `config.py`, `src/utils.py` | Central settings, file paths, random seeds, formatting helpers. |

### 4. How the Files Interact

```
app.py
  ├─► auth.py              login / register
  ├─► config.py            reads defaults
  ├─► data_loader.py       → DataFrame
  ├─► preprocessing.py     → X_train, y_train, X_test, y_test, scaler
  ├─► train.py             → uses model.py, saves model + scaler via utils.py
  ├─► evaluate.py          → metrics + predictions
  ├─► predict.py           → future prices + trend
  └─► visualization.py     → Plotly figures
```

**Data flow:**
`DataFrame → scaled array → (X, y) sequences → trained model → predictions → inverse-scaled prices → charts`

**Design rules**

- `app.py` is the only file that imports Streamlit.
- Modules in `src/` never import `app.py`.
- All settings come from `config.py` instead of being hardcoded.
- Modules exchange data through function arguments and return values, not global variables.

---

## 📁 Folder Structure

```
STOCK_TREND_PREDICTION/
│
├── app.py                  # Streamlit dashboard (entry point)
├── config.py               # Global settings and defaults
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore              # Files excluded from Git
│
├── src/                    # Core logic package
│   ├── __init__.py         # Makes src a package
│   ├── data_loader.py      # Download and validate stock data
│   ├── preprocessing.py    # Scale, window, and split the data
│   ├── model.py            # LSTM architecture
│   ├── train.py            # Training, saving, loading
│   ├── evaluate.py         # Test-set metrics
│   ├── predict.py          # Recursive future forecasting
│   ├── visualization.py    # Plotly chart builders
│   ├── utils.py            # Small helper functions
│   └── auth.py             # Registration and login (SQLite)
│
├── saved_models/           # Auto-created at runtime (not in Git)
│   ├── <TICKER>_model.keras
│   └── <TICKER>_scaler.pkl
│
└── users.db                # Auto-created at runtime (not in Git)
```

**15 files are written by hand.** `saved_models/` and `users.db` are generated by the program.

### File responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Builds the sidebar, tabs, and login screen; calls the `src` modules in order; displays charts and metrics. |
| `config.py` | Single source of truth for constants (ticker list, lookback, split ratio, epochs, LSTM units, dropout, paths). |
| `data_loader.py` | Downloads data with yfinance, flattens columns, removes bad rows, validates minimum size, and fetches company info. |
| `preprocessing.py` | Chronological train/test split, `MinMaxScaler` fitted on training data only, sliding-window sequence builder, inverse scaling. |
| `model.py` | Defines and compiles the stacked LSTM. Does not train it. |
| `train.py` | Trains with EarlyStopping and ModelCheckpoint, reports per-epoch progress, saves and loads the model and scaler. |
| `evaluate.py` | Predicts on the test set and computes RMSE, MAE, MAPE, R², and directional accuracy. |
| `predict.py` | Forecasts the next N days recursively and labels the trend. |
| `visualization.py` | Builds all Plotly figures. |
| `utils.py` | Directory creation, safe file names, random seeds, number formatting. |
| `auth.py` | User registration and login with salted PBKDF2 password hashing. |

---

## 🧠 How the LSTM Pipeline Works

### 1. Data collection
yfinance downloads Open, High, Low, Close, and Volume for the chosen ticker and date range. The loader rejects empty results, invalid tickers, and datasets with fewer than 200 rows.

### 2. Preprocessing
- **Feature:** the `Close` price.
- **Scaling:** values are scaled to the 0–1 range with `MinMaxScaler`, **fitted only on the training portion** to prevent data leakage.
- **Sliding window:** the previous **60 days** are used to predict day 61.
- **Split:** chronological **80% train / 20% test**. Time-series data is never shuffled.
- **Shape:** inputs are reshaped to `(samples, 60, 1)`, the 3D format LSTM layers require.

### 3. Training
- Up to 30 epochs (configurable), batch size 32.
- The last 10% of the training windows (in time order) is used for validation.
- **EarlyStopping** stops training when validation loss stops improving.
- **ModelCheckpoint** keeps the best weights.
- The best model and its scaler are saved per ticker.

### 4. Testing
The model predicts the unseen 20% test set. Predictions are inverse-transformed to real prices, and metrics are computed.

### 5. Forecasting
The most recent 60 days form the input window. The model predicts day 1, the prediction is appended to the window (dropping the oldest day), and the process repeats for N days. This is called **recursive forecasting**.

**Trend label:** if the forecast end price is above the latest close, the trend is **Bullish**. Otherwise it is **Bearish**.

---

## 🏛 Model Architecture

```
Input (60, 1)
  → LSTM(50, return_sequences=True) → Dropout(0.2)
  → LSTM(50)                        → Dropout(0.2)
  → Dense(25, relu)
  → Dense(1)                        # next-day scaled price

Loss: Mean Squared Error | Optimizer: Adam (lr = 0.001)
```

---

## 📊 Evaluation Metrics

| Metric | Meaning |
|---|---|
| **RMSE** | Root mean squared error, in price units. Penalizes large mistakes. |
| **MAE** | Average absolute error, in price units. |
| **MAPE** | Average percentage error. Easy to compare across stocks. |
| **R²** | How much of the price variation the model explains (1.0 is perfect). |
| **Directional Accuracy** | How often the model correctly predicts up vs. down. The most relevant metric for *trend* prediction. |

---

## 🖥 Dashboard Guide

**Sidebar controls:** stock selector (or custom ticker), start and end dates, lookback window, epochs, batch size, forecast days, **Train Model** and **Load Saved Model** buttons, and Logout.

| Tab | What it shows |
|---|---|
| **Overview** | Company name, latest close and daily change, 52-week high and low, data range, and a short workflow summary. |
| **Data Explorer** | Candlestick chart with 50/200-day moving averages, volume chart, and a raw data table. |
| **Training & Evaluation** | Metric cards, training vs validation loss curve, and actual vs predicted chart. |
| **Forecast** | Trend label, last close, projected price, forecast chart, and forecast table. |

**Behavior**

- `st.cache_data` caches downloaded data so changing a widget does not re-download it.
- `st.session_state` keeps the trained model and results across reruns.
- A progress bar shows each training epoch.

---

## 🔐 Authentication

- Users register with a username, email, and password, then log in to access the dashboard.
- Passwords are **never stored in plain text**. Each is salted (16 random bytes) and hashed with **PBKDF2-SHA256 (200,000 iterations)**.
- Credentials are stored in a local **SQLite** database (`users.db`).
- Password comparison uses `hmac.compare_digest` to avoid timing attacks.

---

## ⚙️ Installation and Setup

**Prerequisites:** Python 3.10 or newer (3.11 recommended) and Git.

```bash
# 1. Clone the repository
git clone https://github.com/24a31a05dy/STOCK_TREND_PREDICTION.git
cd STOCK_TREND_PREDICTION

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

### Quick usage

1. Register an account and log in.
2. Pick a stock in the sidebar (for example, Apple).
3. Set **Epochs to 10** for a fast first run, then click **Train Model**.
4. Review the **Training & Evaluation** and **Forecast** tabs.
5. Next time, click **Load Saved Model** to skip retraining.

> **Indian stocks** need the `.NS` suffix (for example, `TCS.NS`). Select **Custom...** in the stock dropdown to enter any ticker.

---
## 🔧 Configuration

Edit `config.py` to change defaults without touching other files:

| Setting | Default | Description |
|---|---|---|
| `DEFAULT_TICKER` | `AAPL` | Starting stock |
| `DEFAULT_START_DATE` | `2015-01-01` | Start of the data range |
| `LOOKBACK_WINDOW` | `60` | Days of history per prediction |
| `TRAIN_SPLIT` | `0.8` | Train/test ratio |
| `LSTM_UNITS` | `50` | Units in each LSTM layer |
| `DROPOUT_RATE` | `0.2` | Dropout between layers |
| `EPOCHS` | `30` | Maximum training epochs |
| `BATCH_SIZE` | `32` | Training batch size |
| `EARLY_STOPPING_PATIENCE` | `5` | Epochs without improvement before stopping |
| `MAX_FORECAST_DAYS` | `30` | Longest allowed forecast |

---

## ⚠️ Limitations

- **Price-only model:** it uses only the closing price, ignoring news, earnings, and market sentiment.
- **Directional accuracy is near 50%:** predicting next-day direction is very hard for any price-only model.
- **Forecast error compounds:** recursive forecasts become less reliable the further ahead they go, so the horizon is capped at 30 days.
- **Business days only:** future dates skip weekends but not market holidays.
- **Cloud storage is temporary:** on Streamlit Cloud, saved models and `users.db` are wiped when the app restarts.
- **Data source:** Yahoo Finance can rate-limit requests, so downloads occasionally fail and need a retry.
- **Educational use only:** not financial advice.

---

## 🔮 Future Improvements

- Multi-feature input (Volume, RSI, MACD, moving averages).
- Compare LSTM with GRU, Transformer, and classical models (ARIMA, Prophet).
- Add a news sentiment feature.
- Ship pretrained models for popular tickers.
- Replace SQLite with a hosted database so accounts persist online.
- Add confidence intervals around the forecast.
- Add email verification and password reset.

## 👤 Author

**24a31a05dy**
GitHub: [@24a31a05dy](https://github.com/24a31a05dy)

---

