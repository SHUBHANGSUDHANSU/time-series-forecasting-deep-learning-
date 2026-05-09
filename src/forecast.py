import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch


def forecast_future(
    model,
    scaled_sales,
    scaler,
    df_sd,
    window_size,
    future_weeks=8,
    show_plot=True
):
    """
    Predict future weekly sales using closed-loop forecasting.
    """

    # 1️⃣ Take the last window of data
    last_window = scaled_sales[-window_size:]
    last_window = last_window.reshape(1, window_size, 1)

    future_predictions = []
    current_window = last_window.copy()

    # 2️⃣ Iteratively predict future weeks
    model.eval()
    device = next(model.parameters()).device
    for _ in range(future_weeks):
        input_tensor = torch.tensor(current_window, dtype=torch.float32, device=device)
        with torch.no_grad():
            next_pred = model(input_tensor).cpu().numpy()
        future_predictions.append(next_pred[0, 0])

        # Slide the window forward
        next_step = next_pred.reshape(1, 1, 1)
        current_window = np.append(
            current_window[:, 1:, :],
            next_step,
            axis=1
        )

    # 3️⃣ Inverse scale predictions
    future_predictions = np.array(future_predictions).reshape(-1, 1)
    future_predictions_inv = scaler.inverse_transform(future_predictions)

    # 4️⃣ Create future dates
    last_date = df_sd.index[-1]
    freq = df_sd.index.inferred_freq or "W"
    future_dates = pd.date_range(start=last_date, periods=future_weeks + 1, freq=freq)[1:]

    # 5️⃣ Store results in DataFrame
    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecasted_Sales": future_predictions_inv.flatten()
    })

    # 6️⃣ Plot future forecast
    plt.figure(figsize=(10, 4))
    plt.plot(df_sd.index, df_sd["Weekly_Sales"], label="Historical Sales")
    plt.plot(
        future_dates,
        future_predictions_inv,
        marker="o",
        linestyle="--",
        label="Forecasted Sales"
    )

    plt.title("Future Sales Forecast")
    plt.xlabel("Date")
    plt.ylabel("Weekly Sales")
    plt.legend()
    plt.grid(True)
    plt.savefig("results/plots/future_forecast.png")
    if show_plot:
        plt.show()

    return forecast_df
