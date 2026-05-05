import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import *
import pandas as pd

def main():
    # Load metrics and generate sample
    metrics = load_metrics()
    if 'random_forest' in metrics:
        print('✓ Generating 500 sample predictions for Power BI...')
        df = pd.read_csv('../data/telco.csv').set_index('customerID')
        df = df.head(500)
        sample = prepare_new_rows(df.drop(columns=['Churn'], errors='ignore'))
        preprocessor, model = load_artifacts('random_forest')
        scored = score_customer(sample, preprocessor, model)
        scored.to_csv('sample_predictions.csv', index=False)
        print('✓ Saved to powerbi/sample_predictions.csv')
        print(f'Sample contains {len(scored)} customers')
        print('Columns:', list(scored.columns))
    else:
        print('✗ Run training first: python -m src.train_model --data data/telco.csv --output models --scaler standard')

if __name__ == "__main__":
    main()