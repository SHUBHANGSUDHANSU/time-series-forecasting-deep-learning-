import os
os.environ.setdefault("MPLBACKEND", "Agg")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.preprocessing import preprocess_data, load_sales_series
from src.model import LSTMModel, GRUModel
from src.train import train_model
from src.forecast import forecast_future
from src.arima_model import train_arima_forecast
from src.backtesting import walk_forward_backtest
from src.leaderboard import compute_store_predictability_leaderboard


class ForecastRequest(BaseModel):
    csv_path: str = "data/raw/walmart_sales.csv"
    store_id: int = 1
    dept_id: int = 1
    window_size: int = 12
    future_weeks: int = 8
    model: str = "lstm"  # lstm | gru | arima
    epochs: int = 20
    learning_rate: float = 0.001
    arima_p: int = 1
    arima_d: int = 1
    arima_q: int = 1


class BacktestRequest(BaseModel):
    csv_path: str = "data/raw/walmart_sales.csv"
    store_id: int = 1
    dept_id: int = 1
    model: str = "lstm"  # lstm | gru | arima
    window_size: int = 12
    epochs: int = 10
    learning_rate: float = 0.001
    n_splits: int = 5
    test_size: int = 8
    step_size: int = 4
    min_train_size: int | None = None
    arima_p: int = 1
    arima_d: int = 1
    arima_q: int = 1


class LeaderboardRequest(BaseModel):
    csv_path: str = "data/raw/walmart_sales.csv"
    model: str = "arima"  # arima | lstm | gru
    window_size: int = 12
    epochs: int = 5
    learning_rate: float = 0.001
    n_splits: int = 5
    test_size: int = 8
    step_size: int = 4
    min_train_size: int | None = None
    min_points: int = 80
    top_k: int = 5
    bottom_k: int = 5
    max_stores: int | None = None
    arima_p: int = 1
    arima_d: int = 1
    arima_q: int = 1


app = FastAPI(title="Sales Forecast API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {"status": "ok", "service": "Sales Forecast API"}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    model_type = req.model.lower()

    if model_type == "arima":
        df_sd = load_sales_series(req.csv_path, req.store_id, req.dept_id)
        history = df_sd.tail(200)
        rmse, mae, forecast_df, _, _, error_df = train_arima_forecast(
            df_sd,
            order=(req.arima_p, req.arima_d, req.arima_q),
            future_weeks=req.future_weeks,
            show_plot=False,
        )
        avg_sales = float(df_sd["Weekly_Sales"].mean())
        mae_pct = (mae / avg_sales) * 100 if avg_sales else 0.0

        return {
            "model": "arima",
            "rmse": rmse,
            "mae": mae,
            "avg_sales": avg_sales,
            "mae_pct": mae_pct,
            "history": [
                {"date": str(idx.date()), "value": float(val)}
                for idx, val in history["Weekly_Sales"].items()
            ],
            "forecast": [
                {"date": str(r.Date.date()), "value": float(r.Forecasted_Sales)}
                for r in forecast_df.itertuples()
            ],
            "error_curve": [
                {"date": str(r.Date.date()), "value": float(r.Absolute_Error)}
                for r in error_df.itertuples()
            ],
        }

    # LSTM / GRU
    df_sd, scaled_sales, scaler, X_train, X_test, y_train, y_test, window_size = preprocess_data(
        csv_path=req.csv_path,
        store_id=req.store_id,
        dept_id=req.dept_id,
        window_size=req.window_size,
    )
    history = df_sd.tail(200)

    if model_type == "gru":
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
        epochs=req.epochs,
        learning_rate=req.learning_rate,
        model_name=model_type.upper(),
        show_plot=False,
        return_losses=True,
    )

    forecast_df = forecast_future(
        model,
        scaled_sales,
        scaler,
        df_sd,
        window_size,
        future_weeks=req.future_weeks,
        show_plot=False,
    )

    avg_sales = float(df_sd["Weekly_Sales"].mean())
    mae_pct = (mae / avg_sales) * 100 if avg_sales else 0.0

    return {
        "model": model_type,
        "rmse": rmse,
        "mae": mae,
        "avg_sales": avg_sales,
        "mae_pct": mae_pct,
        "history": [
            {"date": str(idx.date()), "value": float(val)}
            for idx, val in history["Weekly_Sales"].items()
        ],
        "forecast": [
            {"date": str(r.Date.date()), "value": float(r.Forecasted_Sales)}
            for r in forecast_df.itertuples()
        ],
        "loss_curve": [{"epoch": i + 1, "value": float(v)} for i, v in enumerate(train_losses)],
    }


@app.post("/backtest")
def backtest(req: BacktestRequest):
    model_type = req.model.lower()
    df_sd = load_sales_series(req.csv_path, req.store_id, req.dept_id)
    summary, fold_df, csv_path = walk_forward_backtest(
        df_sd=df_sd,
        model_type=model_type,
        window_size=req.window_size,
        epochs=req.epochs,
        learning_rate=req.learning_rate,
        n_splits=req.n_splits,
        test_size=req.test_size,
        step_size=req.step_size,
        min_train_size=req.min_train_size,
        arima_order=(req.arima_p, req.arima_d, req.arima_q),
        save_csv=True,
    )

    return {
        "summary": summary,
        "windows": [
            {
                "split": int(r.split),
                "train_end_date": r.train_end_date,
                "test_start_date": r.test_start_date,
                "test_end_date": r.test_end_date,
                "n_train": int(r.n_train),
                "n_test": int(r.n_test),
                "mae": float(r.mae),
                "rmse": float(r.rmse),
                "wmape": float(r.wmape),
            }
            for r in fold_df.itertuples()
        ],
        "csv_path": csv_path,
    }


@app.post("/leaderboard")
def leaderboard(req: LeaderboardRequest):
    leaderboard_df, top_df, bottom_df, csv_path, meta = compute_store_predictability_leaderboard(
        csv_path=req.csv_path,
        model_type=req.model.lower(),
        window_size=req.window_size,
        epochs=req.epochs,
        learning_rate=req.learning_rate,
        n_splits=req.n_splits,
        test_size=req.test_size,
        step_size=req.step_size,
        min_train_size=req.min_train_size,
        min_points=req.min_points,
        top_k=req.top_k,
        bottom_k=req.bottom_k,
        max_stores=req.max_stores,
        arima_order=(req.arima_p, req.arima_d, req.arima_q),
        save_csv=True,
    )

    return {
        "meta": meta,
        "top_stores": [
            {
                "store": int(r.Store),
                "points": int(r.points),
                "mae_mean": float(r.mae_mean),
                "mae_std": float(r.mae_std),
                "rmse_mean": float(r.rmse_mean),
                "rmse_std": float(r.rmse_std),
                "wmape_mean": float(r.wmape_mean),
                "wmape_std": float(r.wmape_std),
            }
            for r in top_df.itertuples()
        ],
        "bottom_stores": [
            {
                "store": int(r.Store),
                "points": int(r.points),
                "mae_mean": float(r.mae_mean),
                "mae_std": float(r.mae_std),
                "rmse_mean": float(r.rmse_mean),
                "rmse_std": float(r.rmse_std),
                "wmape_mean": float(r.wmape_mean),
                "wmape_std": float(r.wmape_std),
            }
            for r in bottom_df.itertuples()
        ],
        "rows": [
            {
                "store": int(r.Store),
                "points": int(r.points),
                "mae_mean": float(r.mae_mean),
                "mae_std": float(r.mae_std),
                "rmse_mean": float(r.rmse_mean),
                "rmse_std": float(r.rmse_std),
                "wmape_mean": float(r.wmape_mean),
                "wmape_std": float(r.wmape_std),
            }
            for r in leaderboard_df.itertuples()
        ],
        "csv_path": csv_path,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
