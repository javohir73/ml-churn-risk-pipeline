from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.train import MODEL_PATH, train_model

app = FastAPI(title="Churn Risk API")


class CustomerFeatures(BaseModel):
    tenure_months: int = Field(ge=0)
    monthly_spend: float = Field(gt=0)
    support_tickets: int = Field(ge=0)
    days_since_login: int = Field(ge=0)
    plan_type: str


def load_model():
    if not Path(MODEL_PATH).exists():
        return train_model()
    return joblib.load(MODEL_PATH)


@app.post("/predict")
def predict(features: CustomerFeatures) -> dict[str, float | str]:
    model = load_model()
    row = pd.DataFrame([features.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    label = "high_risk" if probability >= 0.5 else "low_risk"
    return {"churn_probability": round(probability, 4), "risk_label": label}
