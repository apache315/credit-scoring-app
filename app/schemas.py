from pydantic import BaseModel, Field


class CreditApplication(BaseModel):
    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    income: float = Field(..., gt=0, description="Annual income in USD")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in USD")
    loan_duration_months: int = Field(..., ge=6, le=120, description="Loan duration in months")
    credit_history_score: int = Field(..., ge=300, le=850, description="Credit score (300-850)")
    employment_years: float = Field(..., ge=0, description="Years at current employer")
    num_existing_loans: int = Field(..., ge=0, description="Number of existing active loans")
    debt_to_income_ratio: float = Field(..., ge=0.0, le=1.0, description="Debt-to-income ratio (0-1)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 35,
                "income": 55000,
                "loan_amount": 12000,
                "loan_duration_months": 36,
                "credit_history_score": 680,
                "employment_years": 5.0,
                "num_existing_loans": 1,
                "debt_to_income_ratio": 0.35,
            }
        }
    }


class PredictionResponse(BaseModel):
    risk_label: str
    probability_high_risk: float
    probability_low_risk: float
    confidence: str
    recommendation: str
