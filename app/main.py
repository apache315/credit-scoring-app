import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import CreditApplication, PredictionResponse

MODEL_PATH = Path(__file__).parent.parent / "model" / "credit_model.pkl"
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

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run 'python model/train.py' first."
        )
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    yield
    model = None


app = FastAPI(
    title="Credit Scoring API",
    description="Predicts credit default risk using a trained Random Forest model.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: CreditApplication):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_data = np.array([[
        application.age,
        application.income,
        application.loan_amount,
        application.loan_duration_months,
        application.credit_history_score,
        application.employment_years,
        application.num_existing_loans,
        application.debt_to_income_ratio,
    ]])

    proba = model.predict_proba(input_data)[0]
    prob_low_risk = float(proba[0])
    prob_high_risk = float(proba[1])
    predicted_class = int(model.predict(input_data)[0])

    risk_label = "HIGH RISK" if predicted_class == 1 else "LOW RISK"

    if prob_high_risk >= 0.75:
        confidence = "Very High"
    elif prob_high_risk >= 0.55:
        confidence = "High"
    elif prob_high_risk >= 0.45:
        confidence = "Moderate"
    else:
        confidence = "Low"

    if predicted_class == 1:
        recommendation = "Loan application requires manual review. Consider requesting additional collateral or guarantees."
    else:
        recommendation = "Applicant profile is within acceptable risk parameters. Proceed with standard approval workflow."

    return PredictionResponse(
        risk_label=risk_label,
        probability_high_risk=round(prob_high_risk, 4),
        probability_low_risk=round(prob_low_risk, 4),
        confidence=confidence,
        recommendation=recommendation,
    )
