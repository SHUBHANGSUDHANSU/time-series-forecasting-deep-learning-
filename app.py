import os

os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd
import streamlit as st

from src.preprocessing import preprocess_data, load_sales_series
from src.model import LSTMModel, GRUModel
from src.train import train_model
from src.forecast import forecast_future
from src.arima_model import train_arima_forecast
from src.backtesting import walk_forward_backtest
from src.leaderboard import compute_store_predictability_leaderboard


st.set_page_config(page_title="Sales & Demand Forecasting", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=Space+Grotesk:wght@500;700&display=swap');

:root {
  --bg: #f6f3ee;
  --ink: #1c1c1c;
  --muted: #6a6a6a;
  --accent: #e07a5f;
  --card: #ffffff;
  --shadow: rgba(0, 0, 0, 0.08);
}

.stApp {
  background: linear-gradient(160deg, #f6f3ee 0%, #f1ede6 45%, #f9f7f3 100%);
  color: var(--ink);
}

html, body, [class*="css"]  {
  font-family: 'IBM Plex Sans', sans-serif;
}

h1, h2, h3, h4 {
  font-family: 'Space Grotesk', sans-serif;
  letter-spacing: -0.02em;
}

.hero {
  padding: 1.5rem 1.8rem;
  border-radius: 18px;
  background: var(--card);
  box-shadow: 0 12px 30px var(--shadow);
  border: 1px solid #ebe7df;
}

.badge {
  display: inline-block;
  padding: 0.25rem 0.6rem;
  border-radius: 999px;
  background: #f1e7d8;
  color: #5a4b3a;
  font-size: 0.75rem;
  font-weight: 600;
  margin-bottom: 0.6rem;
}

.metric-card {
  padding: 1rem 1.2rem;
  border-radius: 14px;
  background: var(--card);
  box-shadow: 0 10px 20px var(--shadow);
  border: 1px solid #efeae2;
}

.muted {
  color: var(--muted);
}

/* Streamlit metric cards: force dark text for readability on light background */
[data-testid="stMetric"] {
  background: var(--card);
  border: 1px solid #efeae2;
  border-radius: 12px;
  padding: 0.6rem 0.8rem;
}

[data-testid="stMetricLabel"] {
  color: #5f5f5f !important;
}
[data-testid="stMetricLabel"] > div {
  color: #5f5f5f !important;
}

[data-testid="stMetricValue"] {
  color: #1c1c1c !important;
}
[data-testid="stMetricValue"] > div {
  color: #1c1c1c !important;
}

[data-testid="stMetricDelta"] {
  color: #1c1c1c !important;
}
[data-testid="stMetricDelta"] > div {
  color: #1c1c1c !important;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <div class="badge">Sales & Demand Forecasting</div>
  <h1>Time Series Forecasting Using Deep Learning</h1>
  <p class="muted">
    Train deep-learning and statistical models on your time-series data, then forecast future values.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

st.write("")

with st.sidebar:
    st.header("Inputs")
    dataset_choice = st.selectbox("Dataset", ["Walmart", "Amazon", "Custom"])
    if dataset_choice == "Walmart":
        default_csv = "data/raw/walmart_sales.csv"
    elif dataset_choice == "Amazon":
        default_csv = "data/raw/Amazon.csv"
    else:
        default_csv = "data/raw/walmart_sales.csv"
    csv_path = st.text_input("CSV path", default_csv)

    dataset_type = "unknown"
    try:
        header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
        if {"Store", "Dept", "Date", "Weekly_Sales"}.issubset(header_cols):
            dataset_type = "walmart"
        elif {"OrderDate", "TotalAmount"}.issubset(header_cols):
            dataset_type = "amazon"
    except Exception:
        dataset_type = "unknown"

    if dataset_type == "walmart":
        store_id = st.number_input("Store ID", min_value=1, value=1, step=1)
        dept_id = st.number_input("Dept ID", min_value=1, value=1, step=1)
    else:
        store_id = 1
        dept_id = 1
        st.caption("Store/Dept filtering disabled for this dataset schema.")
    window_size = st.slider("Window size (weeks)", min_value=4, max_value=52, value=12)
    future_weeks = st.slider("Forecast horizon (weeks)", min_value=1, max_value=26, value=8)
    epochs = st.slider("Epochs", min_value=1, max_value=1000, value=1000)
    learning_rate = st.number_input("Learning rate", min_value=0.0001, max_value=0.1, value=0.001, step=0.0005, format="%.4f")
    model_type = st.selectbox("Model type", ["LSTM", "GRU", "ARIMA"])
    arima_p = st.number_input("ARIMA p", min_value=0, max_value=5, value=1, step=1)
    arima_d = st.number_input("ARIMA d", min_value=0, max_value=2, value=1, step=1)
    arima_q = st.number_input("ARIMA q", min_value=0, max_value=5, value=1, step=1)
    run_btn = st.button("Run Forecast", use_container_width=True)

    st.markdown("---")
    st.subheader("Walk-forward Backtesting")
    bt_splits = st.number_input("Backtest windows", min_value=2, max_value=20, value=5, step=1)
    bt_test_size = st.number_input("Test size per window", min_value=2, max_value=52, value=8, step=1)
    bt_step_size = st.number_input("Step size", min_value=1, max_value=52, value=4, step=1)
    bt_epochs = st.number_input("Backtest epochs (LSTM/GRU)", min_value=1, max_value=5000, value=100, step=1)
    run_backtest_btn = st.button("Run Walk-forward Backtest", use_container_width=True)

    st.markdown("---")
    st.subheader("Per-store Leaderboard")
    lb_top_k = st.number_input("Top stores", min_value=1, max_value=20, value=5, step=1)
    lb_bottom_k = st.number_input("Bottom stores", min_value=1, max_value=20, value=5, step=1)
    lb_max_stores = st.number_input("Max stores (0 = all)", min_value=0, max_value=100, value=0, step=1)
    lb_min_points = st.number_input("Min points/store", min_value=20, max_value=500, value=80, step=1)
    lb_epochs = st.number_input("Leaderboard epochs (LSTM/GRU)", min_value=1, max_value=5000, value=50, step=1)
    run_leaderboard_btn = st.button("Run Store Leaderboard", use_container_width=True)

col_left, col_right = st.columns([1.2, 1.8], gap="large")

with col_left:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("Run Summary")
    st.caption("Training can take a few moments depending on your hardware.")
    st.markdown("</div>", unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("Forecast Output")
    st.caption("Results will appear here after the model finishes training.")
    st.markdown("</div>", unsafe_allow_html=True)

if run_btn:
    try:
        if model_type == "ARIMA":
            with st.spinner("Loading data..."):
                df_sd = load_sales_series(
                    csv_path=csv_path,
                    store_id=int(store_id),
                    dept_id=int(dept_id),
                )
            with st.spinner("Training ARIMA model..."):
                rmse, mae, forecast_df, fig, error_fig, _ = train_arima_forecast(
                    df_sd,
                    order=(int(arima_p), int(arima_d), int(arima_q)),
                    future_weeks=int(future_weeks),
                    show_plot=False,
                )
        else:
            with st.spinner("Preprocessing data..."):
                df_sd, scaled_sales, scaler, X_train, X_test, y_train, y_test, window_size = preprocess_data(
                    csv_path=csv_path,
                    store_id=int(store_id),
                    dept_id=int(dept_id),
                    window_size=int(window_size),
                )

            with st.spinner(f"Training {model_type} model..."):
                if model_type == "GRU":
                    model = GRUModel(input_size=1, hidden_size=64, num_layers=1)
                else:
                    model = LSTMModel(input_size=1, hidden_size=64, num_layers=1)
                rmse, mae, train_losses = train_model(
                    model,
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    scaler,
                    epochs=int(epochs),
                    learning_rate=float(learning_rate),
                    model_name=model_type,
                    show_plot=False,
                    return_losses=True,
                )

            with st.spinner("Forecasting future sales..."):
                forecast_df = forecast_future(
                    model,
                    scaled_sales,
                    scaler,
                    df_sd,
                    window_size,
                    future_weeks=int(future_weeks),
                    show_plot=False,
                )

        st.success("Run completed.")

        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        metrics_col1.metric("RMSE", f"{rmse:.2f}")
        metrics_col2.metric("MAE", f"{mae:.2f}")
        metrics_col3.metric("Forecast Weeks", f"{future_weeks}")

        avg_sales = float(df_sd["Weekly_Sales"].mean())
        mae_pct = (mae / avg_sales) * 100 if avg_sales else 0.0
        st.markdown(
            f"**Interpretation:** On average, predictions deviate by ±{mae:.2f} weekly sales. "
            f"That is about **{mae_pct:.2f}%** of average weekly sales (avg = {avg_sales:.2f})."
        )

        st.markdown("### Sales Trend + Forecast")
        if model_type == "ARIMA":
            st.pyplot(fig)
        else:
            import matplotlib.pyplot as plt

            fig = plt.figure(figsize=(10, 4))
            plt.plot(df_sd.index, df_sd["Weekly_Sales"], label="Historical Sales")
            plt.plot(
                forecast_df["Date"],
                forecast_df["Forecasted_Sales"],
                marker="o",
                linestyle="--",
                label=f"{model_type} Forecast",
            )
            plt.title(f"{model_type} Forecast")
            plt.xlabel("Date")
            plt.ylabel("Weekly Sales")
            plt.legend()
            plt.grid(True)
            st.pyplot(fig)

        st.markdown("### Loss / Error Curve")
        if model_type == "ARIMA":
            st.pyplot(error_fig)
        else:
            import matplotlib.pyplot as plt

            loss_fig = plt.figure(figsize=(10, 3))
            plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training Loss")
            plt.title(f"{model_type} Training Loss Curve")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(True)
            st.pyplot(loss_fig)

        st.markdown("### Forecast Table")
        st.dataframe(forecast_df, use_container_width=True)

    except Exception as exc:
        st.error(f"Run failed: {exc}")

if run_backtest_btn:
    try:
        with st.spinner("Running walk-forward backtest..."):
            df_sd = load_sales_series(
                csv_path=csv_path,
                store_id=int(store_id),
                dept_id=int(dept_id),
            )
            summary, fold_df, csv_path_out = walk_forward_backtest(
                df_sd=df_sd,
                model_type=model_type.lower(),
                window_size=int(window_size),
                epochs=int(bt_epochs),
                learning_rate=float(learning_rate),
                n_splits=int(bt_splits),
                test_size=int(bt_test_size),
                step_size=int(bt_step_size),
                arima_order=(int(arima_p), int(arima_d), int(arima_q)),
                save_csv=True,
            )

        st.success("Walk-forward backtest completed.")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE (mean ± std)", f"{summary['mae_mean']:.2f} ± {summary['mae_std']:.2f}")
        m2.metric("RMSE (mean ± std)", f"{summary['rmse_mean']:.2f} ± {summary['rmse_std']:.2f}")
        m3.metric("WMAPE (mean ± std)", f"{summary['wmape_mean']:.2f}% ± {summary['wmape_std']:.2f}%")

        st.markdown("### Per-window Backtest Metrics")
        st.dataframe(fold_df, use_container_width=True)

        # Backtest charts (similar to the forecast chart section)
        import matplotlib.pyplot as plt

        plot_df = fold_df.copy()
        plot_df["split_label"] = "S" + plot_df["split"].astype(str)

        st.markdown("### Backtest Error Curves")
        fig_bt_1 = plt.figure(figsize=(10, 4))
        plt.plot(plot_df["split_label"], plot_df["mae"], marker="o", label="MAE")
        plt.plot(plot_df["split_label"], plot_df["rmse"], marker="o", label="RMSE")
        plt.title("Walk-forward: MAE and RMSE by Split")
        plt.xlabel("Split")
        plt.ylabel("Error")
        plt.grid(True)
        plt.legend()
        st.pyplot(fig_bt_1)

        fig_bt_2 = plt.figure(figsize=(10, 3))
        plt.plot(plot_df["split_label"], plot_df["wmape"], marker="o", color="#e07a5f", label="WMAPE (%)")
        plt.title("Walk-forward: WMAPE by Split")
        plt.xlabel("Split")
        plt.ylabel("WMAPE (%)")
        plt.grid(True)
        plt.legend()
        st.pyplot(fig_bt_2)

        if csv_path_out:
            st.caption(f"Saved: {csv_path_out}")

    except Exception as exc:
        st.error(f"Backtest failed: {exc}")

if run_leaderboard_btn:
    try:
        if dataset_type != "walmart":
            raise ValueError("Per-store leaderboard requires Walmart-style columns (Store, Dept, Date, Weekly_Sales).")
        with st.spinner("Building per-store predictability leaderboard..."):
            leaderboard_df, top_df, bottom_df, csv_path_out, meta = compute_store_predictability_leaderboard(
                csv_path=csv_path,
                model_type=model_type.lower(),
                window_size=int(window_size),
                epochs=int(lb_epochs),
                learning_rate=float(learning_rate),
                n_splits=int(bt_splits),
                test_size=int(bt_test_size),
                step_size=int(bt_step_size),
                min_points=int(lb_min_points),
                top_k=int(lb_top_k),
                bottom_k=int(lb_bottom_k),
                max_stores=(None if int(lb_max_stores) <= 0 else int(lb_max_stores)),
                arima_order=(int(arima_p), int(arima_d), int(arima_q)),
                save_csv=True,
            )

        st.success("Store leaderboard completed.")
        st.caption(
            f"Evaluated {meta['stores_evaluated']}/{meta['stores_requested']} stores "
            f"(skipped {meta['stores_skipped']})."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Best Store WMAPE", f"{top_df.iloc[0]['wmape_mean']:.2f}%")
        m2.metric("Worst Store WMAPE", f"{bottom_df.iloc[0]['wmape_mean']:.2f}%")
        m3.metric("Model", f"{meta['model'].upper()}")

        st.markdown("### Top predictable stores (lowest WMAPE)")
        st.dataframe(top_df, use_container_width=True)
        st.markdown("### Bottom predictable stores (highest WMAPE)")
        st.dataframe(bottom_df, use_container_width=True)

        import matplotlib.pyplot as plt

        top_plot = top_df.sort_values("wmape_mean", ascending=True)
        fig_top = plt.figure(figsize=(10, 4))
        plt.bar(top_plot["Store"].astype(str), top_plot["wmape_mean"], color="#2a9d8f")
        plt.title("Top Predictable Stores (Lower WMAPE is Better)")
        plt.xlabel("Store")
        plt.ylabel("WMAPE (%)")
        plt.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig_top)

        bottom_plot = bottom_df.sort_values("wmape_mean", ascending=False)
        fig_bottom = plt.figure(figsize=(10, 4))
        plt.bar(bottom_plot["Store"].astype(str), bottom_plot["wmape_mean"], color="#e76f51")
        plt.title("Bottom Predictable Stores (Higher WMAPE is Worse)")
        plt.xlabel("Store")
        plt.ylabel("WMAPE (%)")
        plt.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig_bottom)

        with st.expander("Full leaderboard table"):
            st.dataframe(leaderboard_df, use_container_width=True)

        if csv_path_out:
            st.caption(f"Saved: {csv_path_out}")

    except Exception as exc:
        st.error(f"Leaderboard failed: {exc}")
