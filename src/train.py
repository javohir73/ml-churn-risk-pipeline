from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, build_preprocessor
from src.generate_data import DATA_PATH, make_dataset

MODEL_PATH = Path("models/churn_pipeline.joblib")


def load_training_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        make_dataset().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def train_model() -> Pipeline:
    data = load_training_data()
    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    x_train, x_test, y_train, y_test = train_test_split(
        data[feature_columns],
        data[TARGET],
        test_size=0.25,
        random_state=42,
        stratify=data[TARGET],
    )

    model = Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    print(classification_report(y_test, predictions))
    print(f"ROC AUC: {roc_auc_score(y_test, probabilities):.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


if __name__ == "__main__":
    train_model()
