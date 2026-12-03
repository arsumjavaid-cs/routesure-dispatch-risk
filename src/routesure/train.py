"""
Step 4 of the pipeline: train the model on the past.

    python -m routesure.train

1. Load the feature table (build it first if it doesn't exist yet).
2. Split by time: train = before SPLIT_DATE.
3. Learn the preprocessing rules on train only.
4. Fit a logistic regression (maximum likelihood).
5. Save everything needed to score new dispatches into models/model.joblib.
"""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from routesure import config
from routesure.preprocess import Preprocessor


def load_table():
    if not config.PROCESSED_TABLE.exists():
        from routesure.features import build_model_table
        from routesure.load import load_all
        config.PROCESSED_TABLE.parent.mkdir(parents=True, exist_ok=True)
        build_model_table(load_all()).to_csv(config.PROCESSED_TABLE, index=False)
    return pd.read_csv(config.PROCESSED_TABLE, parse_dates=["actual_departure_at"])


def split_by_time(table):
    train = table[table["actual_departure_at"] < config.SPLIT_DATE].copy()
    test = table[table["actual_departure_at"] >= config.SPLIT_DATE].copy()
    return train, test


def train_model(train):
    prep = Preprocessor().fit(train)
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(prep.transform(train), train["missed"])
    # the supervisors' "crowded route" cut-off is also learned on train only
    crowded_cut = train["planned_stops"].quantile(0.75)
    return {"preprocessor": prep, "model": model, "crowded_cut": crowded_cut}


def risk_scores(bundle, df):
    """Probability that each consignment misses its promise."""
    X = bundle["preprocessor"].transform(df)
    return bundle["model"].predict_proba(X)[:, 1]


if __name__ == "__main__":
    table = load_table()
    train, test = split_by_time(table)
    bundle = train_model(train)
    config.MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODEL_FILE)
    print(f"Trained on {len(train):,} rows (before {config.SPLIT_DATE}), miss rate {train['missed'].mean():.1%}")
    print(f"Saved model to {config.MODEL_FILE}")
