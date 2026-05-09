import argparse
import math
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.model import GRUModel, LSTMModel
from src.preprocessing import preprocess_data


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inverse_scale(values: np.ndarray, scaler) -> np.ndarray:
    n_features = getattr(scaler, "n_features_in_", 1)
    if n_features > 1:
        padded = np.zeros((values.shape[0], n_features), dtype=values.dtype)
        padded[:, 0] = values[:, 0]
        return scaler.inverse_transform(padded)[:, 0].reshape(-1, 1)
    return scaler.inverse_transform(values)


def timed_train_eval(
    model,
    model_name: str,
    X_train,
    y_train,
    X_test,
    y_test,
    scaler,
    learning_rate: float,
    budget_seconds: float,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)

    epoch = 0
    losses = []
    start = time.time()
    deadline = start + budget_seconds
    next_log = start + 60

    while time.time() < deadline:
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()

        epoch += 1
        losses.append(float(loss.item()))

        now = time.time()
        if now >= next_log:
            elapsed = now - start
            remaining = max(0.0, deadline - now)
            print(
                f"[{model_name}] epoch={epoch} loss={loss.item():.6f} "
                f"elapsed={elapsed/60:.1f}m remaining={remaining/60:.1f}m",
                flush=True,
            )
            next_log += 60

    elapsed = time.time() - start

    model.eval()
    with torch.no_grad():
        y_pred_t = model(X_test_t)

    y_test_np = y_test_t.cpu().numpy()
    y_pred_np = y_pred_t.cpu().numpy()

    y_test_inv = inverse_scale(y_test_np, scaler)
    y_pred_inv = inverse_scale(y_pred_np, scaler)

    rmse = math.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
    mae = mean_absolute_error(y_test_inv, y_pred_inv)

    return {
        "Model": model_name,
        "Epochs_Trained": epoch,
        "Train_Duration_Min": elapsed / 60.0,
        "RMSE": rmse,
        "MAE": mae,
        "Final_Train_Loss": losses[-1] if losses else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description="Timed LSTM vs GRU comparison.")
    parser.add_argument("--csv-path", type=str, default="data/raw/walmart_sales.csv")
    parser.add_argument("--store-id", type=int, default=1)
    parser.add_argument("--dept-id", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--total-minutes", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("Loading and preprocessing data...", flush=True)
    _, _, scaler, X_train, X_test, y_train, y_test, _ = preprocess_data(
        csv_path=args.csv_path,
        store_id=args.store_id,
        dept_id=args.dept_id,
        window_size=args.window_size,
    )
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}", flush=True)

    seconds_per_model = (args.total_minutes * 60.0) / 2.0
    print(
        f"Total budget: {args.total_minutes:.2f} min "
        f"({seconds_per_model/60.0:.2f} min per model).",
        flush=True,
    )

    results = []
    for model_name, model_cls in [("LSTM", LSTMModel), ("GRU", GRUModel)]:
        set_seed(args.seed)
        print(f"Starting {model_name} timed training...", flush=True)
        model = model_cls(
            input_size=1,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
        )
        metrics = timed_train_eval(
            model=model,
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            scaler=scaler,
            learning_rate=args.learning_rate,
            budget_seconds=seconds_per_model,
        )

        model_path = f"models/{model_name.lower()}_timed_model.pth"
        torch.save(model.state_dict(), model_path)
        metrics["Model_Path"] = model_path
        results.append(metrics)

        print(
            f"{model_name} done: epochs={metrics['Epochs_Trained']}, "
            f"RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}",
            flush=True,
        )

    df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = f"results/lstm_gru_1h_comparison_{timestamp}.csv"
    df.to_csv(out_csv, index=False)
    df.to_csv("results/lstm_gru_1h_comparison_latest.csv", index=False)

    print("\nFinal comparison:")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print("Saved: results/lstm_gru_1h_comparison_latest.csv")


if __name__ == "__main__":
    main()
