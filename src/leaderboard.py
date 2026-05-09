import os
from datetime import datetime

import pandas as pd

from src.backtesting import walk_forward_backtest


def _store_sales_series(df_raw, store_id):
    df_store = df_raw[df_raw["Store"] == store_id].copy()
    # Aggregate department-level rows into total weekly sales per store.
    df_store = df_store.groupby("Date", as_index=False)["Weekly_Sales"].sum()
    df_store = df_store.sort_values("Date")
    df_store.set_index("Date", inplace=True)
    return df_store[["Weekly_Sales"]]


def compute_store_predictability_leaderboard(
    csv_path="data/raw/walmart_sales.csv",
    model_type="arima",
    window_size=12,
    epochs=50,
    learning_rate=0.001,
    n_splits=5,
    test_size=8,
    step_size=4,
    min_train_size=None,
    min_points=80,
    top_k=5,
    bottom_k=5,
    max_stores=None,
    arima_order=(1, 1, 1),
    save_csv=True,
):
    """
    Rank stores by predictability (lower WMAPE => more predictable).
    """
    df_raw = pd.read_csv(csv_path)
    if "Date" not in df_raw.columns or "Store" not in df_raw.columns or "Weekly_Sales" not in df_raw.columns:
        raise ValueError("CSV must contain Date, Store, and Weekly_Sales columns.")

    df_raw["Date"] = pd.to_datetime(df_raw["Date"])
    store_ids = sorted(df_raw["Store"].dropna().unique().tolist())
    if max_stores is not None and max_stores > 0:
        store_ids = store_ids[:max_stores]

    rows = []
    skipped = 0

    for store_id in store_ids:
        df_sd = _store_sales_series(df_raw, store_id)
        if len(df_sd) < min_points:
            skipped += 1
            continue
        try:
            summary, _, _ = walk_forward_backtest(
                df_sd=df_sd,
                model_type=model_type,
                window_size=window_size,
                epochs=epochs,
                learning_rate=learning_rate,
                n_splits=n_splits,
                test_size=test_size,
                step_size=step_size,
                min_train_size=min_train_size,
                arima_order=arima_order,
                save_csv=False,
            )
            rows.append(
                {
                    "Store": int(store_id),
                    "points": int(len(df_sd)),
                    "mae_mean": float(summary["mae_mean"]),
                    "mae_std": float(summary["mae_std"]),
                    "rmse_mean": float(summary["rmse_mean"]),
                    "rmse_std": float(summary["rmse_std"]),
                    "wmape_mean": float(summary["wmape_mean"]),
                    "wmape_std": float(summary["wmape_std"]),
                }
            )
        except Exception:
            skipped += 1
            continue

    if not rows:
        raise ValueError("No stores could be evaluated. Try reducing splits/test size or min_points.")

    leaderboard_df = pd.DataFrame(rows).sort_values("wmape_mean", ascending=True).reset_index(drop=True)
    top_df = leaderboard_df.head(top_k).copy()
    bottom_df = leaderboard_df.tail(bottom_k).sort_values("wmape_mean", ascending=False).reset_index(drop=True)

    csv_path_out = None
    if save_csv:
        os.makedirs("results/leaderboard", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path_out = f"results/leaderboard/store_leaderboard_{model_type.lower()}_{ts}.csv"
        leaderboard_df.to_csv(csv_path_out, index=False)
        leaderboard_df.to_csv(
            f"results/leaderboard/store_leaderboard_{model_type.lower()}_latest.csv",
            index=False,
        )

    meta = {
        "model": model_type.lower(),
        "stores_requested": int(len(store_ids)),
        "stores_evaluated": int(len(leaderboard_df)),
        "stores_skipped": int(skipped),
        "n_splits": int(n_splits),
        "test_size": int(test_size),
        "step_size": int(step_size),
    }

    return leaderboard_df, top_df, bottom_df, csv_path_out, meta
