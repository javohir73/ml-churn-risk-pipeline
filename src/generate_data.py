from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/churn.csv")


def make_dataset(rows: int = 1200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    plan_type = rng.choice(["basic", "pro", "enterprise"], size=rows, p=[0.55, 0.35, 0.10])
    tenure_months = rng.integers(1, 48, size=rows)
    monthly_spend = rng.normal(45, 18, size=rows).clip(9, 180).round(2)
    support_tickets = rng.poisson(1.5, size=rows)
    days_since_login = rng.integers(0, 45, size=rows)

    risk = (
        -1.5
        - 0.04 * tenure_months
        + 0.08 * support_tickets
        + 0.06 * days_since_login
        + np.where(plan_type == "basic", 0.45, 0)
        + np.where(plan_type == "enterprise", -0.35, 0)
    )
    probability = 1 / (1 + np.exp(-risk))
    churned = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "days_since_login": days_since_login,
            "plan_type": plan_type,
            "churned": churned,
        }
    )


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    make_dataset().to_csv(DATA_PATH, index=False)
    print(f"Wrote {DATA_PATH}")
