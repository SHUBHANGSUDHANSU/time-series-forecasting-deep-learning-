import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_sales_series(csv_path="data/raw/walmart_sales.csv", store_id=1, dept_id=1):
    # Load raw data
    df = pd.read_csv(csv_path)

    # Walmart-style schema
    walmart_cols = {"Store", "Dept", "Date", "Weekly_Sales"}
    if walmart_cols.issubset(df.columns):
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date")
        df_sd = df[(df["Store"] == store_id) & (df["Dept"] == dept_id)]
        df_sd = df_sd[["Date", "Weekly_Sales"]]
        df_sd.set_index("Date", inplace=True)
    # Amazon-style schema (aggregate order rows into daily total sales)
    elif {"OrderDate", "TotalAmount"}.issubset(df.columns):
        df["OrderDate"] = pd.to_datetime(df["OrderDate"])
        df_sd = (
            df.groupby("OrderDate", as_index=False)["TotalAmount"]
            .sum()
            .sort_values("OrderDate")
            .rename(columns={"OrderDate": "Date", "TotalAmount": "Weekly_Sales"})
        )
        df_sd.set_index("Date", inplace=True)
    else:
        raise ValueError(
            "Unsupported dataset schema. Expected Walmart columns "
            "(Store, Dept, Date, Weekly_Sales) or Amazon columns "
            "(OrderDate, TotalAmount)."
        )

    # Handle missing values
    df_sd["Weekly_Sales"] = df_sd["Weekly_Sales"].ffill()

    return df_sd


def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)


def preprocess_data(
    csv_path="data/raw/walmart_sales.csv",
    store_id=1,
    dept_id=1,
    window_size=12
):
    df_sd = load_sales_series(csv_path=csv_path, store_id=store_id, dept_id=dept_id)

    # Scale data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_sales = scaler.fit_transform(df_sd[["Weekly_Sales"]])

    # Create sliding window sequences
    X, y = create_sequences(scaled_sales, window_size)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    # Time-based train-test split
    split_index = int(0.8 * len(X))
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    # Reshape for LSTM
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    return df_sd, scaled_sales, scaler, X_train, X_test, y_train, y_test, window_size
