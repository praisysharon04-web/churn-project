<<<<<<< HEAD
# Telco Churn Project

This project is structured for a full churn analytics pipeline:

- `data/` - source dataset files
- `notebooks/` - EDA and analysis notebooks
- `src/` - preprocessing, training, and evaluation code
- `models/` - saved model and preprocessing artifacts
- `sql/` - SQL query examples and SQLite export targets
- `powerbi/` - Power BI dashboard guidance
- `app.py` - Streamlit app for customer churn prediction

## Setup

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Train the models:

```bash
python -m src.train_model --data data/telco.csv --output models --scaler standard
```

3. Score sample customers:

```bash
python -m src.predict random_forest --input data/telco.csv --output predictions.csv --sample-size 100
```

4. Run the Streamlit app:

```bash
streamlit run app.py
```

## Notes

- `src/preprocessing.py` handles missing values, total charges cleaning, tenure groups, revenue features, categorical encoding, and scaling.
- `src/train_model.py` trains logistic regression, random forest, and optionally XGBoost/LightGBM if installed.
- `sql/queries.sql` includes example risk and revenue-at-risk queries for the predictions database.
- `powerbi/README.md` contains suggested KPI cards and visuals.
=======
# churn-project
>>>>>>> 21a771dfa1cc0d2d64c99b561271044503db56e3
