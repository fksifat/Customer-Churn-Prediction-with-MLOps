import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

RAW_PATH = "data/raw/Telco-Customer-Churn.csv"
OUTPUT_PATH = "data/processed/cleaned.csv"


def load_data(path):
    return pd.read_csv(path)


def fix_types(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def handle_missing(df):
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    return df


def drop_columns(df):
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    return df


def encode_target(df):
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def encode_features(df):
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


def scale_features(df):
    scaler = StandardScaler()

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df


def save_data(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def main():
    df = load_data(RAW_PATH)

    df = fix_types(df)
    df = handle_missing(df)
    df = drop_columns(df)
    df = encode_target(df)
    df = encode_features(df)
    df = scale_features(df)

    save_data(df, OUTPUT_PATH)

    print("✅ Preprocessing complete.")


if __name__ == "__main__":
    main()
