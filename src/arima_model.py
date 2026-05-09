import os
import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA


def train_arima_forecast(
    df_sd,
    order=(1, 1, 1),
    test_ratio=0.2,
    future_weeks=8,
    show_plot=True,
    return_details=False,
):
    series = df_sd["Weekly_Sales"].sort_index()
    # Ensure a weekly frequency to avoid statsmodels warnings
    freq = "W-FRI"
    try:
        series = series.asfreq(freq).ffill()
    except ValueError:
        inferred = series.index.inferred_freq or freq
        series = series.asfreq(inferred).ffill()

    # Train/test split
    split_index = int(len(series) * (1 - test_ratio))
    train = series.iloc[:split_index].asfreq(series.index.freq).ffill()
    test = series.iloc[split_index:].asfreq(series.index.freq).ffill()

    # Fit ARIMA on train
    model = ARIMA(train, order=order)
    model_fit = model.fit()
    test_pred = model_fit.forecast(steps=len(test))

    rmse = math.sqrt(mean_squared_error(test, test_pred))
    mae = mean_absolute_error(test, test_pred)

    # Fit on full series for future forecast
    final_model = ARIMA(series, order=order).fit()

    freq = series.index.inferred_freq or "W"
    future_dates = pd.date_range(start=series.index[-1], periods=future_weeks + 1, freq=freq)[1:]
    future_forecast = final_model.forecast(steps=future_weeks)

    forecast_df = pd.DataFrame(
        {"Date": future_dates, "Forecasted_Sales": future_forecast.values}
    )

    # Plot
    os.makedirs("results/plots", exist_ok=True)
    fig = plt.figure(figsize=(10, 4))
    plt.plot(series.index, series.values, label="Historical Sales")
    plt.plot(future_dates, future_forecast, marker="o", linestyle="--", label="ARIMA Forecast")
    plt.title("ARIMA Forecast")
    plt.xlabel("Date")
    plt.ylabel("Weekly Sales")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/plots/arima_forecast.png")
    if show_plot:
        plt.show()

    # Error curve (absolute error over test period)
    error_fig = plt.figure(figsize=(10, 3))
    abs_err = (test - test_pred).abs()
    plt.plot(test.index, abs_err, label="Absolute Error")
    plt.title("ARIMA Error Curve")
    plt.xlabel("Date")
    plt.ylabel("Absolute Error")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/plots/arima_error_curve.png")
    if show_plot:
        plt.show()

    error_df = pd.DataFrame(
        {
            "Date": test.index,
            "Actual": test.values,
            "Predicted": test_pred.values,
            "Absolute_Error": abs_err.values,
        }
    )

    if return_details:
        return {
            "rmse": rmse,
            "mae": mae,
            "forecast_df": forecast_df,
            "fig": fig,
            "error_fig": error_fig,
            "error_df": error_df,
            "test_dates": test.index,
            "y_test": test.values,
            "y_pred": test_pred.values,
        }

    return rmse, mae, forecast_df, fig, error_fig, error_df
