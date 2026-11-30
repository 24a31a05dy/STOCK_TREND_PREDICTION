# 📈 Stock Market Trend Prediction Using LSTM Networks

<p align="center">
  <strong>An Interactive Deep Learning Application for Stock Market Analysis & Time-Series Forecasting</strong>
</p>

<p align="center">
  <a href="https://stocktrendprediction-ckbphcj2hxdzylyipejbjr.streamlit.app/">
    <strong>🚀 LAUNCH LIVE APPLICATION</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="#-installation--setup">⚙️ Installation</a>
  &nbsp; | &nbsp;
  <a href="#-model-evaluation">📊 Model Evaluation</a>
</p>

---

## 📑 Table of Contents

- [Overview](#-project-overview)
- [Live Application](#-live-application)
- [Key Features](#-key-features)
- [Technology Stack](#-technology-stack)
- [Data Collection](#-data-collection)
- [How It Works](#-how-it-works)
- [LSTM Model Architecture](#-lstm-model-architecture)
- [Model Configuration](#-model-configuration)
- [Model Evaluation](#-model-evaluation)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Application Guide](#-application-guide)
- [Limitations](#-limitations)
- [Future Enhancements](#-future-enhancements)
- [Author](#-author)

---

## 🔍 Project Overview

**Stock Market Trend Prediction Using LSTM Networks** is a Python-based deep learning application that analyzes historical stock market data and forecasts future stock prices using Long Short-Term Memory (LSTM) neural networks.

The application integrates Yahoo Finance for historical stock data retrieval, TensorFlow/Keras for deep learning, and Streamlit for an interactive web-based dashboard.

By learning patterns from historical closing prices, the LSTM model generates future price estimates and identifies potential bullish or bearish trends.

The platform combines data analysis, model training, performance evaluation, and forecasting in one interactive application.

## 🌐 Live Application

**Experience the project here:**

### 🚀 [Open Stock Market Prediction Dashboard](https://stocktrendprediction-ckbphcj2hxdzylyipejbjr.streamlit.app/)

The application provides four main sections:

| Dashboard Section | Functionality |
|---|---|
| 📊 Overview | Company information, latest closing price, 52-week high and low |
| 🔎 Data Explorer | Historical price charts, trading volume and raw data |
| 🧠 Training & Evaluation | LSTM training, performance metrics and prediction comparison |
| 🔮 Forecast | Future price estimates and predicted market direction |

## ✨ Key Features

### 🔐 User Authentication
- User registration and login.
- Password-based authentication.
- Session-based login and logout.

### 📊 Interactive Stock Analysis
- Predefined popular stock selection.
- Custom stock ticker support.
- Historical data retrieval.
- Company information and market statistics.
- Interactive candlestick charts.
- Trading volume visualization.

### 🧠 Deep Learning Integration
- LSTM-based time-series forecasting.
- Configurable training parameters.
- Adjustable lookback window.
- Live training progress.
- Model saving and loading.
- Early stopping configuration.

### 🔮 Intelligent Forecasting
- Future stock price estimation.
- Configurable forecasting period.
- Bullish and bearish trend indication.
- Predicted percentage price change.
- Historical and future price comparison.

### 📈 Performance Analysis
- RMSE, MAE and MAPE.
- R² score.
- Directional accuracy.
- Training and validation loss visualization.
- Actual vs. predicted price comparison.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | TensorFlow, Keras |
| Neural Network | LSTM |
| Web Framework | Streamlit |
| Financial Data | Yahoo Finance, yfinance |
| Data Manipulation | Pandas, NumPy |
| Data Preprocessing | Scikit-learn |
| Data Visualization | Plotly |
| Development Environment | Visual Studio Code |
| Version Control | Git, GitHub |

## 📉 Data Collection

The application retrieves historical stock market data through the **Yahoo Finance API using the yfinance library**.

Users can select predefined stocks or enter their own ticker symbols.

### Supported Stocks and Indices

| Company / Index | Ticker |
|---|---|
| Apple | AAPL |
| Microsoft | MSFT |
| Google | GOOGL |
| Amazon | AMZN |
| Tesla | TSLA |
| NVIDIA | NVDA |
| Reliance Industries | RELIANCE.NS |
| Tata Consultancy Services | TCS.NS |
| Infosys | INFY.NS |
| S&P 500 | ^GSPC |

Users can customize the historical date range to analyze different periods of stock market activity.

**Primary prediction feature:** Closing Price.

## ⚙️ How It Works

The application follows a complete machine learning pipeline:

<p align="center">
  <strong>Stock Selection</strong>
  <br>⬇<br>
  <strong>Historical Data Collection</strong>
  <br>⬇<br>
  <strong>Data Preprocessing & Scaling</strong>
  <br>⬇<br>
  <strong>Sequential Data Preparation</strong>
  <br>⬇<br>
  <strong>LSTM Model Training</strong>
  <br>⬇<br>
  <strong>Model Evaluation</strong>
  <br>⬇<br>
  <strong>Future Price Forecasting</strong>
  <br>⬇<br>
  <strong>Interactive Streamlit Dashboard</strong>
</p>

### Step-by-Step Workflow

1. **Stock Selection:** The user selects a company or enters a custom ticker.
2. **Data Collection:** Historical stock prices are retrieved using yfinance.
3. **Preprocessing:** Closing prices are extracted and scaled.
4. **Sequence Generation:** Historical prices are converted into 60-day input sequences.
5. **Model Training:** The LSTM network learns temporal patterns from the training dataset.
6. **Evaluation:** Predictions are compared with unseen test data.
7. **Forecasting:** The trained model generates future price estimates.
8. **Visualization:** Results are presented through interactive charts and performance indicators.

## 🧠 LSTM Model Architecture

Long Short-Term Memory (LSTM) is a specialized Recurrent Neural Network (RNN) designed to learn long-term dependencies in sequential data.

It uses memory cells and three main gates:

- **Forget Gate:** Determines which information should be discarded.
- **Input Gate:** Controls which new information should be stored.
- **Output Gate:** Determines the information passed to the next stage.

In this project, the LSTM network learns patterns from previous stock closing prices and uses those patterns to estimate future prices.

### Model Pipeline

Historical Closing Prices  
→ Data Scaling  
→ 60-Day Sequences  
→ LSTM Layers  
→ Dense Layer  
→ Predicted Stock Price

## ⚙️ Model Configuration

The model parameters are maintained centrally in `config.py`.

| Parameter | Configuration |
|---|---:|
| Input Feature | Closing Price |
| Lookback Window | 60 Days |
| Training Split | 80% |
| Testing Split | 20% |
| LSTM Units | 50 |
| Dense Units | 25 |
| Dropout Rate | 0.2 |
| Learning Rate | 0.001 |
| Default Epochs | 30 |
| Default Batch Size | 32 |
| Validation Split | 10% |
| Early Stopping Patience | 5 |
| Default Forecast Period | 7 Days |
| Maximum Forecast Period | 30 Days |

*Note: Training parameters can be adjusted through the application settings.*

## 📊 Model Evaluation

Model performance is evaluated using multiple statistical metrics to measure prediction accuracy and forecasting quality.

| Metric | Purpose |
|---|---|
| RMSE | Measures prediction error, penalizing larger errors |
| MAE | Measures average absolute prediction error |
| MAPE | Expresses prediction error as a percentage |
| R² Score | Measures how well predictions explain actual price variation |
| Directional Accuracy | Measures the correctness of predicted price movement direction |

### Performance Visualization

The dashboard provides:

- Actual vs. predicted stock price charts.
- Training and validation loss curves.
- Evaluation metrics.
- Future forecast visualization.

**Important:** Evaluation results depend on the selected stock, historical date range, and training configuration. No fixed accuracy is guaranteed.

## 📁 Project Structure

```text
stock-lstm-predictor/
│
├── app.py                  # Main Streamlit application
├── config.py               # Centralized project configuration
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore              # Git ignored files
│
├── src/
│   ├── __init__.py
│   ├── auth.py              # User authentication
│   ├── data_loader.py      # Stock data retrieval
│   ├── evaluate.py         # Model evaluation
│   ├── model.py            # LSTM model architecture
│   ├── predict.py          # Future price forecasting
│   ├── preprocessing.py    # Data preprocessing
│   ├── train.py            # Model training and loading
│   ├── utils.py            # Helper functions
│   └── visualization.py    # Plotly visualizations
│
├── saved_models/            # Saved model artifacts
│
├── test_step4.py            # Project testing
├── test_step5.py            # Project testing
│
└── venv/                    # Local virtual environment
```

## 🚀 Installation & Setup

Follow these instructions to run the project locally.

### Prerequisites

- Python 3.10 or above
- Git
- Visual Studio Code (recommended)
- Internet connection

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd stock-lstm-predictor
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Launch the Application

```bash
streamlit run app.py
```

The application will open automatically in your default browser.

## 🖥️ Application Guide

1. Open the application.
2. Register a new account or log in.
3. Select a stock from the sidebar or enter a custom ticker.
4. Choose the historical date range.
5. Configure the lookback window and training parameters.
6. Click **Train Model** to train a new LSTM model.
7. Alternatively, load an existing saved model.
8. Explore historical stock data in Data Explorer.
9. Review performance metrics in Training & Evaluation.
10. Open Forecast to view future price estimates.

## ⚠️ Limitations

- The model primarily uses historical closing prices.
- External market factors, breaking news, and economic events are not incorporated.
- Historical price patterns cannot guarantee future performance.
- Market volatility may significantly affect predictions.
- Recursive forecasting can accumulate errors over longer prediction periods.
- Model performance may vary across stocks and time periods.

## 🔮 Future Enhancements

- Integration of technical indicators such as RSI and MACD.
- Comparison with GRU and other forecasting architectures.
- Incorporation of additional financial indicators.
- Hyperparameter optimization.
- Prediction confidence intervals.
- Support for additional financial markets.
- Downloadable prediction reports.
- Enhanced forecasting and model interpretability.

## 🎓 Applications

- Financial time-series analysis.
- Historical stock market trend analysis.
- Deep learning-based forecasting.
- Predictive analytics.
- Academic research in machine learning and financial data.

## 👩‍💻 Author

**Donga Dhanushya**

B.Tech – Computer Science and Engineering  
Pragati Engineering College

GitHub: [24a31a05dy](https://github.com/24a31a05dy)

---

## ⚖️ Disclaimer

This project is developed strictly for educational and academic purposes.

Predictions generated by this application are experimental estimates based on historical stock market data. They should not be treated as guaranteed future prices or investment recommendations.

The application does not provide financial advice. Always conduct independent research before making investment decisions.

---

<p align="center">
  <strong>Built with Python, TensorFlow, LSTM & Streamlit.</strong>
  <br>
  <em>Exploring the intersection of Deep Learning and Financial Analytics.</em>
</p>