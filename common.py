"""Shared loading, windowing, evaluation, forecasting and plotting."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).parent
STEP = 60        # days of history per sample
HORIZON = 126    # about 6 months of trading days


def load():
    path = ROOT / "data" / "SBI.csv"
    if not path.exists():
        raise SystemExit("data/SBI.csv not found. Run: python download_data.py")
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return df.sort_index().dropna(subset=["Close"])


def windows(values, step=STEP):
    X = np.array([values[i - step:i] for i in range(step, len(values))])
    return X, values[step:]


def save_plot(name, series):
    plt.figure(figsize=(10, 6))
    for label, s in series.items():
        plt.plot(s.index, s.values, label=label)
    plt.title(name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "results" / f"{name}.png")
    plt.close()


def report(name, metrics):
    print(name, {k: round(float(v), 4) for k, v in metrics.items()})
    pd.DataFrame([metrics]).to_csv(ROOT / "results" / f"{name}_metrics.csv", index=False)


def finish(name, close, actual, predicted, future):
    """Save test metrics, test plot, forecast plot and forecast CSV."""
    mse = mean_squared_error(actual, predicted)
    report(name, {"MAE": mean_absolute_error(actual, predicted), "MSE": mse,
                  "RMSE": np.sqrt(mse), "R2": r2_score(actual, predicted)})
    save_plot(f"{name}_test", {"Actual": actual,
                               "Predicted": pd.Series(predicted, index=actual.index)})
    dates = pd.bdate_range(close.index[-1], periods=len(future) + 1)[1:]
    future = pd.Series(future, index=dates, name="Forecast")
    future.to_csv(ROOT / "results" / f"{name}_forecast.csv", index_label="Date")
    save_plot(f"{name}_forecast", {"Historical": close, "6-Month Forecast": future})


def run_window_model(name, fit, predict):
    """One-step test predictions and recursive forecast for 60-day window models.
    The scaler is fitted on the training part only, to avoid data leakage."""
    close = load()["Close"]
    values = close.to_numpy().reshape(-1, 1)
    split = int((len(close) - STEP) * 0.8)
    scaler = MinMaxScaler().fit(values[:split + STEP])
    scaled = scaler.transform(values).ravel()
    X, y = windows(scaled)
    fit(X[:split], y[:split])
    predicted = scaler.inverse_transform(predict(X[split:]).reshape(-1, 1)).ravel()

    window, future = scaled[-STEP:].copy(), []
    for _ in range(HORIZON):
        p = float(predict(window.reshape(1, -1))[0])
        future.append(p)
        window = np.append(window[1:], p)
    future = scaler.inverse_transform(np.array(future).reshape(-1, 1)).ravel()
    finish(name, close, close.iloc[STEP + split:], predicted, future)


def run_keras(name, layers):
    from tensorflow.keras import Input, Sequential, utils
    from tensorflow.keras.layers import Dense
    utils.set_random_seed(42)
    model = Sequential([Input((STEP, 1)), *layers, Dense(1)])
    model.compile(optimizer="adam", loss="mean_squared_error")
    run_window_model(
        name,
        lambda X, y: model.fit(X[..., None], y, epochs=10, batch_size=32, verbose=0),
        lambda X: model.predict(X[..., None], verbose=0).ravel())


def run_classifier(name, model, X, y):
    """Up/down direction classifier with a chronological 80/20 split."""
    split = int(len(X) * 0.8)
    model.fit(X.iloc[:split], y.iloc[:split])
    true, pred = y.iloc[split:], model.predict(X.iloc[split:])
    report(name, {"Accuracy": accuracy_score(true, pred),
                  "Precision": precision_score(true, pred, zero_division=0),
                  "Recall": recall_score(true, pred, zero_division=0),
                  "F1": f1_score(true, pred, zero_division=0),
                  "AlwaysUpAccuracy": true.mean()})


def direction_data():
    df = load()
    close = df["Close"]
    X = pd.DataFrame({"Return": close.pct_change(),
                      "MA5_ratio": close / close.rolling(5).mean(),
                      "MA10_ratio": close / close.rolling(10).mean(),
                      "Volume_change": df["Volume"].pct_change()})
    X = X.replace([np.inf, -np.inf], np.nan).dropna().iloc[:-1]  # last day has no label
    y = (close.shift(-1) > close).astype(int).loc[X.index]
    return X, y
