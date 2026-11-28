# Stock Market Trend Prediction Using LSTM Networks

Streamlit dashboard that downloads stock data (yfinance), trains an LSTM (TensorFlow/Keras),
evaluates it (RMSE, MAE, MAPE, R², directional accuracy) and forecasts future prices (Plotly charts).

## Run
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Disclaimer
Educational project. Not financial advice.