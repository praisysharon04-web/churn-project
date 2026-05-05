from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler

TARGET = "Churn"
ID_COL = "customerID"

BINARY_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

CATEGORICAL_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
    "tenure_group",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges", "avg_revenue_per_month"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=["0-12", "12-24", "24-48", "48-60", "60+"],
    )
    df["avg_revenue_per_month"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )
    return df


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in BINARY_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0, "Male": 1, "Female": 0})
    return df


def build_preprocessor(scaler: str = "standard") -> Pipeline:
    if scaler == "minmax":
        scaler_cls = MinMaxScaler()
    else:
        scaler_cls = StandardScaler()

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    transformer = ColumnTransformer(
        transformers=[
            ("onehot", encoder, CATEGORICAL_COLUMNS),
            ("scale", scaler_cls, NUMERIC_COLUMNS),
        ],
        remainder="passthrough",
    )
    pipeline = Pipeline(steps=[("transformer", transformer)])
    return pipeline


def prepare_data(path: str, scaler: str = "standard"):
    df = load_data(path)
    df = clean_total_charges(df)
    df = engineer_features(df)
    df = encode_binary(df)

    X = df.drop(columns=[ID_COL, TARGET])
    y = (df[TARGET] == "Yes").astype(int)

    return X, y, df


def save_preprocessor(preprocessor: Pipeline, path: str):
    import joblib

    joblib.dump(preprocessor, Path(path))
