"""
Train a Random Forest credit scoring model.
Run from project root: python model/train.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.generate_data import generate_credit_dataset

FEATURES = [
    "age",
    "income",
    "loan_amount",
    "loan_duration_months",
    "credit_history_score",
    "employment_years",
    "num_existing_loans",
    "debt_to_income_ratio",
]
TARGET = "high_risk"
MODEL_PATH = "model/credit_model.pkl"
RANDOM_STATE = 42


def train() -> None:
    print("Generating synthetic dataset...")
    df = generate_credit_dataset()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    print("Training Random Forest...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    print(f"\nROC-AUC: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Low Risk", "High Risk"]))

    feature_importance = pd.Series(
        pipeline.named_steps["clf"].feature_importances_, index=FEATURES
    ).sort_values(ascending=False)
    print("\nFeature Importance:")
    print(feature_importance.round(4))

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved -> {MODEL_PATH}")


if __name__ == "__main__":
    train()
