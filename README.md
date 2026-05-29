# ML Churn Risk Pipeline

End-to-end machine learning project for predicting customer churn risk from tabular product-usage data.

This repo is designed to show practical ML engineering skills:

- Reproducible synthetic dataset generation
- Scikit-learn preprocessing and model pipeline
- Model evaluation with useful classification metrics
- Saved model artifact for inference
- FastAPI prediction endpoint
- Pytest coverage for training and inference code

## Tech Stack

- Python
- pandas
- scikit-learn
- FastAPI
- pytest

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
pytest
uvicorn src.api:app --reload
```

Then call the API:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure_months": 4, "monthly_spend": 19.99, "support_tickets": 5, "days_since_login": 21, "plan_type": "basic"}'
```

## Project Structure

```text
src/
  api.py
  features.py
  generate_data.py
  train.py
tests/
  test_pipeline.py
```

## Why This Project Matters

AI/ML internship teams care about whether you can turn messy business data into a working model and expose it safely. This project demonstrates the full loop from data to model to API.
