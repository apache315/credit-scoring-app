"""
Generates a synthetic credit scoring dataset and saves it to data/credit_data.csv.
Run once before training: python data/generate_data.py
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SAMPLES = 5000


def generate_credit_dataset(n_samples: int = N_SAMPLES, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.RandomState(random_state)

    age = rng.randint(18, 75, n_samples)
    income = rng.normal(55000, 25000, n_samples).clip(15000, 200000)
    loan_amount = rng.uniform(1000, 60000, n_samples)
    loan_duration_months = rng.choice([12, 24, 36, 48, 60, 84, 120], n_samples)
    credit_history_score = rng.normal(650, 100, n_samples).clip(300, 850)
    employment_years = rng.exponential(5, n_samples).clip(0, 40)
    num_existing_loans = rng.randint(0, 8, n_samples)
    debt_to_income_ratio = rng.beta(2, 5, n_samples)

    # Risk score — lower = safer
    risk_score = (
        -0.3 * (credit_history_score - 300) / 550
        + 0.25 * debt_to_income_ratio
        + 0.15 * loan_amount / income
        + 0.10 * num_existing_loans / 8
        - 0.10 * employment_years / 40
        - 0.05 * (age - 18) / 57
        + 0.15 * (loan_duration_months / 120)
        + rng.normal(0, 0.05, n_samples)
    )

    high_risk = (risk_score > risk_score.mean()).astype(int)

    df = pd.DataFrame({
        "age": age,
        "income": income.round(2),
        "loan_amount": loan_amount.round(2),
        "loan_duration_months": loan_duration_months,
        "credit_history_score": credit_history_score.round(0).astype(int),
        "employment_years": employment_years.round(1),
        "num_existing_loans": num_existing_loans,
        "debt_to_income_ratio": debt_to_income_ratio.round(4),
        "high_risk": high_risk,
    })

    return df


if __name__ == "__main__":
    import os

    os.makedirs("data", exist_ok=True)
    df = generate_credit_dataset()
    output_path = "data/credit_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset saved -> {output_path}  ({len(df)} rows)")
    print(f"Class balance:\n{df['high_risk'].value_counts(normalize=True).round(3)}")
