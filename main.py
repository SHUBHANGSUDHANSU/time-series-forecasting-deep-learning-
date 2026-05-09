import argparse

from src.preprocessing import preprocess_data, load_sales_series
from src.model import LSTMModel, GRUModel
from src.arima_model import train_arima_forecast
from src.train import train_model
from src.forecast import forecast_future
from src.backtesting import walk_forward_backtest
from src.leaderboard import compute_store_predictability_leaderboard


def main():
    parser = argparse.ArgumentParser(description="Sales & Demand Forecasting")
    parser.add_argument("--model", choices=["lstm", "gru", "arima"], default="lstm", help="Model type to train")
    parser.add_argument("--epochs", type=int, default=1000, help="Training epochs")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--arima-p", type=int, default=1, help="ARIMA p")
    parser.add_argument("--arima-d", type=int, default=1, help="ARIMA d")
    parser.add_argument("--arima-q", type=int, default=1, help="ARIMA q")
    parser.add_argument("--walk-forward", action="store_true", help="Run walk-forward backtesting and exit")
    parser.add_argument("--bt-splits", type=int, default=5, help="Number of walk-forward windows")
    parser.add_argument("--bt-test-size", type=int, default=8, help="Test horizon per backtest window (weeks)")
    parser.add_argument("--bt-step-size", type=int, default=4, help="Window shift per backtest split (weeks)")
    parser.add_argument(
        "--bt-min-train-size",
        type=int,
        default=0,
        help="Initial training size for first split (0 = auto)",
    )
    parser.add_argument("--bt-epochs", type=int, default=100, help="Epochs per fold for LSTM/GRU backtesting")
    parser.add_argument("--store-leaderboard", action="store_true", help="Run per-store predictability leaderboard and exit")
    parser.add_argument("--lb-top-k", type=int, default=5, help="Top predictable stores to show")
    parser.add_argument("--lb-bottom-k", type=int, default=5, help="Bottom predictable stores to show")
    parser.add_argument("--lb-max-stores", type=int, default=0, help="Limit stores evaluated (0 = all)")
    parser.add_argument("--lb-min-points", type=int, default=80, help="Minimum points required per store")
    parser.add_argument("--lb-epochs", type=int, default=50, help="Epochs per store for LSTM/GRU leaderboard")
    args = parser.parse_args()

    print("🔹 Starting Sales & Demand Forecasting Project")

    if args.walk_forward:
        print("🔹 Running walk-forward backtesting...")
        df_sd = load_sales_series(
            csv_path="data/raw/walmart_sales.csv",
            store_id=1,
            dept_id=1,
        )
        summary, fold_df, csv_path = walk_forward_backtest(
            df_sd=df_sd,
            model_type=args.model,
            window_size=12,
            epochs=args.bt_epochs,
            learning_rate=args.learning_rate,
            n_splits=args.bt_splits,
            test_size=args.bt_test_size,
            step_size=args.bt_step_size,
            min_train_size=(None if args.bt_min_train_size <= 0 else args.bt_min_train_size),
            arima_order=(args.arima_p, args.arima_d, args.arima_q),
            save_csv=True,
        )

        print("\n📊 Per-window metrics:")
        print(fold_df.to_string(index=False))
        print("\n📌 Walk-forward summary (mean ± std):")
        print(f"MAE   : {summary['mae_mean']:.2f} ± {summary['mae_std']:.2f}")
        print(f"RMSE  : {summary['rmse_mean']:.2f} ± {summary['rmse_std']:.2f}")
        print(f"WMAPE : {summary['wmape_mean']:.2f}% ± {summary['wmape_std']:.2f}%")
        if csv_path:
            print(f"💾 Backtest table saved: {csv_path}")
        return

    if args.store_leaderboard:
        print("🔹 Running per-store predictability leaderboard...")
        _, top_df, bottom_df, csv_path, meta = compute_store_predictability_leaderboard(
            csv_path="data/raw/walmart_sales.csv",
            model_type=args.model,
            window_size=12,
            epochs=args.lb_epochs,
            learning_rate=args.learning_rate,
            n_splits=args.bt_splits,
            test_size=args.bt_test_size,
            step_size=args.bt_step_size,
            min_train_size=(None if args.bt_min_train_size <= 0 else args.bt_min_train_size),
            min_points=args.lb_min_points,
            top_k=args.lb_top_k,
            bottom_k=args.lb_bottom_k,
            max_stores=(None if args.lb_max_stores <= 0 else args.lb_max_stores),
            arima_order=(args.arima_p, args.arima_d, args.arima_q),
            save_csv=True,
        )
        print(
            f"✅ Evaluated {meta['stores_evaluated']}/{meta['stores_requested']} stores "
            f"(skipped {meta['stores_skipped']})."
        )
        print("\n🏆 Top predictable stores (lower WMAPE):")
        print(top_df.to_string(index=False))
        print("\n⚠️ Bottom predictable stores:")
        print(bottom_df.to_string(index=False))
        if csv_path:
            print(f"\n💾 Leaderboard saved: {csv_path}")
        return

    # 1️⃣ Data Preprocessing
    print("🔹 Preprocessing data...")
    if args.model == "arima":
        df_sd = load_sales_series(
            csv_path="data/raw/walmart_sales.csv",
            store_id=1,
            dept_id=1,
        )
    else:
        df_sd, scaled_sales, scaler, X_train, X_test, y_train, y_test, window_size = preprocess_data(
            csv_path="data/raw/walmart_sales.csv",
            store_id=1,
            dept_id=1,
            window_size=12
        )

    print("✅ Data preprocessing completed")

    if args.model == "arima":
        print("🔹 Training ARIMA model...")
        rmse, mae, forecast_df, _, _, _ = train_arima_forecast(
            df_sd,
            order=(args.arima_p, args.arima_d, args.arima_q),
            future_weeks=8
        )
    else:
        # 2️⃣ Model Initialization
        print(f"🔹 Building {args.model.upper()} model...")
        if args.model == "gru":
            model = GRUModel(
                input_size=1,
                hidden_size=64,
                num_layers=1
            )
        else:
            model = LSTMModel(
                input_size=1,
                hidden_size=64,
                num_layers=1
            )

        print("✅ Model created")

        # 3️⃣ Model Training & Evaluation
        print("🔹 Training model...")
        rmse, mae = train_model(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            scaler,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            model_name=args.model.upper()
        )

        # 4️⃣ Future Sales Forecasting
        print("🔹 Forecasting future sales...")
        forecast_df = forecast_future(
            model,
            scaled_sales,
            scaler,
            df_sd,
            window_size,
            future_weeks=8
        )

    avg_sales = float(df_sd["Weekly_Sales"].mean())
    mae_pct = (mae / avg_sales) * 100 if avg_sales else 0.0
    print(f"📌 Interpretation: On average, predictions deviate by ±{mae:.2f} weekly sales.")
    print(f"📌 That is about {mae_pct:.2f}% of average weekly sales (avg = {avg_sales:.2f}).")

    print("✅ Future forecasting completed")
    print("\n📈 Forecasted Sales:")
    print(forecast_df)

    print("\n🎉 Project execution completed successfully!")


if __name__ == "__main__":
    main()
