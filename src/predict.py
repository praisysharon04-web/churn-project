import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.preprocessing import clean_total_charges, engineer_features, encode_binary, load_data

MODEL_DIR = Path("models")
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
EVALUATION_PATH = MODEL_DIR / "evaluation.json"


def load_artifacts(model_name: str):
    model_path = MODEL_DIR / f"{model_name}.joblib"
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(model_path)
    return preprocessor, model


def prepare_new_rows(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data = clean_total_charges(data)
    data = engineer_features(data)
    data = encode_binary(data)
    return data


def score_customer(data: pd.DataFrame, preprocessor, model):
    processed = preprocessor.transform(data)
    probabilities = model.predict_proba(processed)[:, 1]
    predictions = model.predict(processed)
    return pd.DataFrame(
        {
            "customerID": data.index,
            "prediction": predictions,
            "churn_probability": probabilities,
        }
    )


def load_metrics():
    if EVALUATION_PATH.exists():
        with open(EVALUATION_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Score churn customers using a trained model.")
    parser.add_argument("model", choices=["logistic_regression", "random_forest", "xgboost", "lightgbm", "catboost"], help="Model artifact name to use for scoring.")
    parser.add_argument("--input", default="data/telco.csv", help="Input CSV file with customer data.")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV file for churn scores.")
    parser.add_argument("--sample-size", type=int, default=100, help="Number of rows to score from the input dataset.")
    args = parser.parse_args()

    metrics = load_metrics()
    if args.model not in metrics:
        raise ValueError(f"No evaluation metrics found for model {args.model}. Run training first.")

    print(f"Using model: {args.model}")
    print("Evaluation metrics:")
    for metric, value in metrics[args.model].items():
        if metric != "report":
            print(f"  {metric}: {value:.4f}")

    df = pd.read_csv(args.input).set_index("customerID")
    df = df.head(args.sample_size)
    sample = df.drop(columns=["Churn"], errors="ignore")

    sample = prepare_new_rows(sample)
    preprocessor, model = load_artifacts(args.model)
    scored = score_customer(sample, preprocessor, model)
    scored.to_csv(args.output, index=False)

    print(f"Saved scored predictions to {args.output}")


if __name__ == "__main__":
    main()
