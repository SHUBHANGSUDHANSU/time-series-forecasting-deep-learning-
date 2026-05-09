import os
import math
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

from src.model import LSTMModel, GRUModel
from src.preprocessing import create_sequences


def _wmape(y_true, y_pred):
    denom = float(np.abs(y_true).sum())
    if denom == 0.0:
        return 0.0
    return float(np.abs(y_true - y_pred).sum() / denom * 100.0)


def _build_model(model_type):
    model_type = model_type.lower()
    if model_type == "gru":
        return GRUModel(input_size=1, hidden_size=64, num_layers=1)
    if model_type == "lstm":
        return LSTMModel(input_size=1, hidden_size=64, num_layers=1)
    raise ValueError(f"Unsupported backtesting model: {model_type}. Use lstm, gru, or arima.")


def _fit_deep_model(model, X_train, y_train, epochs=50, learning_rate=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()

    return model, device


def _deep_window_forecast(series_values, train_end, test_end, model_type, window_size, epochs, learning_rate):
    train_values = series_values[:train_end].reshape(-1, 1)
    test_values = series_values[train_end:test_end].reshape(-1, 1)

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_values)

    X_train, y_train = create_sequences(train_scaled, window_size)
    if len(X_train) == 0:
        raise ValueError("Not enough training samples for the selected window size.")
    if y_train.ndim == 1:
        y_train = y_train.reshape(-1, 1)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

    model = _build_model(model_type)
    model, device = _fit_deep_model(
        model,
        X_train,
        y_train,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    # Recursive multi-step prediction for this fold's test horizon.
    current_window = train_scaled[-window_size:].reshape(1, window_size, 1)
    preds_scaled = []
    model.eval()
    for _ in range(test_end - train_end):
        x = torch.tensor(current_window, dtype=torch.float32, device=device)
        with torch.no_grad():
            next_scaled = model(x).cpu().numpy()[0, 0]
        preds_scaled.append(next_scaled)
        current_window = np.append(
            current_window[:, 1:, :],
            np.array(next_scaled).reshape(1, 1, 1),
            axis=1,
        )

    y_pred = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).reshape(-1)
    y_true = test_values.reshape(-1)
    return y_true, y_pred


def _arima_window_forecast(series, train_end, test_end, order):
    train_series = series.iloc[:train_end]
    test_series = series.iloc[train_end:test_end]

    freq = series.index.inferred_freq or "W-FRI"
    train_series = train_series.asfreq(freq).ffill()
    test_series = test_series.asfreq(freq).ffill()

    model_fit = ARIMA(train_series, order=order).fit()
    pred = model_fit.forecast(steps=len(test_series))

    y_true = test_series.values.astype(float)
    y_pred = pred.values.astype(float)
    return y_true, y_pred


def walk_forward_backtest(
    df_sd,
    model_type="lstm",
    window_size=12,
    epochs=50,
    learning_rate=0.001,
    n_splits=5,
    test_size=8,
    step_size=4,
    min_train_size=None,
    arima_order=(1, 1, 1),
    save_csv=True,
):
    """
    Rolling walk-forward backtest for LSTM/GRU/ARIMA.

    Returns:
        summary: dict with mean/std metrics
        fold_df: per-window metrics dataframe
        csv_path: saved csv path (or None)
    """
    if "Weekly_Sales" not in df_sd.columns:
        raise ValueError("df_sd must include a 'Weekly_Sales' column.")
    if model_type.lower() not in {"lstm", "gru", "arima"}:
        raise ValueError("walk_forward_backtest supports model_type: lstm, gru, arima.")

    series = df_sd["Weekly_Sales"].sort_index().astype(float)
    n_points = len(series)
    if n_points <= 0:
        raise ValueError("Input series is empty.")

    if min_train_size is None:
        base = n_points - test_size - (n_splits - 1) * step_size
        min_train_size = max(window_size * 4, base)

    if min_train_size < window_size + 1:
        min_train_size = window_size + 1

    max_test_end = min_train_size + (n_splits - 1) * step_size + test_size
    if max_test_end > n_points:
        raise ValueError(
            "Backtest configuration is too large for the available series length. "
            "Reduce n_splits/test_size/step_size."
        )

    rows = []
    series_values = series.values

    for split_id in range(1, n_splits + 1):
        train_end = min_train_size + (split_id - 1) * step_size
        test_end = train_end + test_size

        if model_type.lower() == "arima":
            y_true, y_pred = _arima_window_forecast(
                series,
                train_end=train_end,
                test_end=test_end,
                order=arima_order,
            )
        else:
            y_true, y_pred = _deep_window_forecast(
                series_values,
                train_end=train_end,
                test_end=test_end,
                model_type=model_type,
                window_size=window_size,
                epochs=epochs,
                learning_rate=learning_rate,
            )

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
        wmape = _wmape(y_true, y_pred)

        rows.append(
            {
                "split": split_id,
                "train_end_date": str(series.index[train_end - 1].date()),
                "test_start_date": str(series.index[train_end].date()),
                "test_end_date": str(series.index[test_end - 1].date()),
                "n_train": int(train_end),
                "n_test": int(test_size),
                "mae": mae,
                "rmse": rmse,
                "wmape": wmape,
            }
        )

    fold_df = pd.DataFrame(rows)
    summary = {
        "model": model_type.lower(),
        "n_splits": int(n_splits),
        "test_size": int(test_size),
        "step_size": int(step_size),
        "mae_mean": float(fold_df["mae"].mean()),
        "mae_std": float(fold_df["mae"].std(ddof=0)),
        "rmse_mean": float(fold_df["rmse"].mean()),
        "rmse_std": float(fold_df["rmse"].std(ddof=0)),
        "wmape_mean": float(fold_df["wmape"].mean()),
        "wmape_std": float(fold_df["wmape"].std(ddof=0)),
    }

    csv_path = None
    if save_csv:
        os.makedirs("results/backtesting", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = f"results/backtesting/walk_forward_{summary['model']}_{ts}.csv"
        fold_df.to_csv(csv_path, index=False)
        fold_df.to_csv(f"results/backtesting/walk_forward_{summary['model']}_latest.csv", index=False)

    return summary, fold_df, csv_path
