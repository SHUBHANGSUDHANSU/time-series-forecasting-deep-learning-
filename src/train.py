import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error


def train_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    scaler,
    epochs=50,
    learning_rate=0.001,
    model_name=None,
    show_plot=True,
    return_losses=False,
    return_predictions=False
):
    # Select device (CPU/GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Loss function & optimizer
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Convert numpy arrays to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train, dtype=torch.float32).to(device)

    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test = torch.tensor(y_test, dtype=torch.float32).to(device)

    train_losses = []

    # 🔁 Training loop
    for epoch in range(epochs):
        model.train()

        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

    # 🔍 Evaluation
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test)

    # Convert predictions to numpy
    y_test_np = y_test.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()

    # Inverse scaling (handle multi-feature scaler)
    n_features = getattr(scaler, "n_features_in_", 1)
    if n_features > 1:
        pad_test = np.zeros((y_test_np.shape[0], n_features), dtype=y_test_np.dtype)
        pad_pred = np.zeros((y_pred_np.shape[0], n_features), dtype=y_pred_np.dtype)
        pad_test[:, 0] = y_test_np[:, 0]
        pad_pred[:, 0] = y_pred_np[:, 0]
        y_test_inv = scaler.inverse_transform(pad_test)[:, 0].reshape(-1, 1)
        y_pred_inv = scaler.inverse_transform(pad_pred)[:, 0].reshape(-1, 1)
    else:
        y_test_inv = scaler.inverse_transform(y_test_np)
        y_pred_inv = scaler.inverse_transform(y_pred_np)

    # Metrics
    rmse = math.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
    mae = mean_absolute_error(y_test_inv, y_pred_inv)

    print(f"\nRMSE: {rmse}")
    print(f"MAE: {mae}")

    # Normalize model label for reporting and filenames
    label = model_name or model.__class__.__name__
    if label.lower().endswith("model"):
        label = label[:-5]
    safe_label = label.lower()

    # 💾 Save trained model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), f"models/{safe_label}_model.pth")

    # 📉 Plot training loss
    os.makedirs("results/plots", exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{label} Training Loss Curve")
    plt.legend()
    plt.savefig(f"results/plots/{safe_label}_loss_curve.png")
    if show_plot:
        plt.show()

    if return_losses and return_predictions:
        return rmse, mae, train_losses, y_test_inv.flatten(), y_pred_inv.flatten()
    if return_losses:
        return rmse, mae, train_losses
    if return_predictions:
        return rmse, mae, y_test_inv.flatten(), y_pred_inv.flatten()
    return rmse, mae
