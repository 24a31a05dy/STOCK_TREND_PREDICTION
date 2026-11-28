"""
evaluate.py
Tests the trained model on unseen data and computes error metrics.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocessing import PreparedData, inverse_scale


def evaluate_model(model, prepared: PreparedData) -> dict:
    """
    Predict on the test set and compute metrics in real price units.

    Returns
    -------
    dict with:
      metrics : RMSE, MAE, MAPE (%), R2, Directional Accuracy (%)
      dates   : test dates
      actual  : real test prices
      predicted : model's predicted prices
    """
    pred_scaled = model.predict(prepared.X_test, verbose=0).ravel()
    predicted = inverse_scale(pred_scaled, prepared.scaler)
    actual = prepared.y_test_actual

    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    r2 = float(r2_score(actual, predicted))
    direction = directional_accuracy(actual, predicted)

    return {
        "metrics": {
            "RMSE": rmse,
            "MAE": mae,
            "MAPE (%)": mape,
            "R2": r2,
            "Directional Accuracy (%)": direction,
        },
        "dates": prepared.test_dates,
        "actual": actual,
        "predicted": predicted,
    }


def directional_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    How often the model gets the direction (up/down) right.
    For each day t, we compare:
        predicted move  = predicted[t] - actual[t-1]
        real move       = actual[t]    - actual[t-1]
    and count how often both have the same sign.
    """
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    real_move = np.sign(actual[1:] - actual[:-1])
    pred_move = np.sign(predicted[1:] - actual[:-1])
    return float(np.mean(real_move == pred_move) * 100)