import json
import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.preprocessing import (
    ID_COL,
    TARGET,
    build_preprocessor,
    clean_total_charges,
    engineer_features,
    encode_binary,
    load_data,
)

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None


def prepare_data(path: str, test_size: float = 0.2, random_state: int = 42):
    df = load_data(path)
    df = clean_total_charges(df)
    df = engineer_features(df)
    df = encode_binary(df)

    X = df.drop(columns=[ID_COL, TARGET])
    y = (df[TARGET] == "Yes").astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_val, y_train, y_val, df


def build_models(random_state: int = 42):
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=random_state),
    }

    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(
            n_estimators=200,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_state,
        )

    if LGBMClassifier is not None:
        models["lightgbm"] = LGBMClassifier(n_estimators=200, random_state=random_state)

    if CatBoostClassifier is not None:
        models["catboost"] = CatBoostClassifier(
            iterations=200,
            verbose=0,
            random_state=random_state,
        )

    return models


def train_and_save_models(
    data_path: str,
    output_dir: str = "models",
    scaler: str = "standard",
    test_size: float = 0.2,
    random_state: int = 42,
):
    X_train, X_val, y_train, y_val, df = prepare_data(data_path, test_size, random_state)
    preprocessor = build_preprocessor(scaler=scaler)
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_val_transformed = preprocessor.transform(X_val)

    models = build_models(random_state=random_state)
    evaluation = {}

    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(preprocessor, Path(output_dir) / "preprocessor.joblib")

    for name, model in models.items():
        model.fit(X_train_transformed, y_train)
        y_pred = model.predict(X_val_transformed)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_val_transformed)[:, 1]
        else:
            y_prob = model.predict(X_val_transformed)

        evaluation[name] = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, y_prob),
            "report": classification_report(y_val, y_pred, output_dict=True),
        }

        joblib.dump(model, Path(output_dir) / f"{name}.joblib")

    with open(Path(output_dir) / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    predictions = models["random_forest"].predict(X_val_transformed)
    probabilities = models["random_forest"].predict_proba(X_val_transformed)[:, 1]
    save_predictions_sqlite(
        df.loc[X_val.index, [ID_COL, "MonthlyCharges"]].assign(
            churn_probability=probabilities,
            churn_flag=(predictions == 1).astype(int),
        ),
        Path(output_dir).parent / "sql" / "predictions.db",
    )

    return evaluation


def save_predictions_sqlite(df: pd.DataFrame, db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    df.to_sql("predictions", conn, if_exists="replace", index=False)
    conn.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train churn models and save artifacts.")
    parser.add_argument("--data", default="data/telco.csv", help="Path to telco CSV file.")
    parser.add_argument("--output", default="models", help="Directory to write model artifacts.")
    parser.add_argument("--scaler", default="standard", choices=["standard", "minmax"], help="Scaler to use in preprocessing.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split size.")
    args = parser.parse_args()

    report = train_and_save_models(
        data_path=args.data,
        output_dir=args.output,
        scaler=args.scaler,
        test_size=args.test_size,
    )

    print("Training complete. Model evaluation summary:")
    for model_name, metrics in report.items():
        print(f"\n{model_name}")
        print(
            f"accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, "
            f"f1={metrics['f1']:.4f}, "
            f"roc_auc={metrics['roc_auc']:.4f}"
        )
        print(pd.DataFrame(metrics["report"]).transpose())
