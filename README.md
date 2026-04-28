# 💳 Credit Risk Scoring App

> An end-to-end Machine Learning web application that predicts credit default risk in real time — built with **FastAPI**, **scikit-learn**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B?logo=streamlit&logoColor=white)

---

## Business Value

Financial institutions lose billions annually to credit defaults. This project demonstrates how a **data-driven scoring model** can:

- **Reduce manual review time** by surfacing high-risk applicants automatically
- **Improve approval accuracy** with probability-based decisions instead of rule-based thresholds
- **Provide transparency** — every prediction comes with a confidence score and a human-readable recommendation

---

## Architecture

```
┌─────────────────────┐        HTTP POST /predict        ┌──────────────────────┐
│  Streamlit Dashboard│  ──────────────────────────────▶  │   FastAPI Backend    │
│  (dashboard/)       │  ◀──────────────────────────────  │   (app/main.py)      │
└─────────────────────┘        JSON response              └──────────┬───────────┘
                                                                     │ joblib.load
                                                              ┌──────▼───────────┐
                                                              │  Random Forest   │
                                                              │  (model/*.pkl)   │
                                                              └──────────────────┘
```

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| ML Model | scikit-learn Random Forest | Credit default prediction |
| Model Serialization | joblib | Save / load trained pipeline |
| REST API | FastAPI + Uvicorn | Serve predictions over HTTP |
| Data Validation | Pydantic v2 | Request/response schemas |
| Dashboard | Streamlit | Interactive UI |
| Data Generation | NumPy / Pandas | Synthetic training dataset |

---

## Project Structure

```
credit-scoring-app/
├── app/
│   ├── main.py          # FastAPI app — /predict and /health endpoints
│   └── schemas.py       # Pydantic request/response models
├── model/
│   ├── train.py         # Training script — generates data, fits model, saves .pkl
│   └── credit_model.pkl # Generated after running train.py
├── data/
│   └── generate_data.py # Synthetic credit dataset generator (5 000 rows)
├── dashboard/
│   └── streamlit_app.py # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/credit-scoring-app.git
cd credit-scoring-app
pip install -r requirements.txt
```

### 2. Train the model

```bash
python model/train.py
```

Expected output:
```
ROC-AUC: 0.87xx
Model saved → model/credit_model.pkl
```

### 3. Start the API

```bash
uvicorn app.main:app --reload --port 8000
```

API docs available at `http://localhost:8000/docs`

### 4. Launch the dashboard

Open a **second terminal**:

```bash
streamlit run dashboard/streamlit_app.py
```

Dashboard opens at `http://localhost:8501`

---

## API Reference

### `POST /predict`

**Request body:**

```json
{
  "age": 35,
  "income": 55000,
  "loan_amount": 12000,
  "loan_duration_months": 36,
  "credit_history_score": 680,
  "employment_years": 5.0,
  "num_existing_loans": 1,
  "debt_to_income_ratio": 0.35
}
```

**Response:**

```json
{
  "risk_label": "LOW RISK",
  "probability_high_risk": 0.2341,
  "probability_low_risk": 0.7659,
  "confidence": "High",
  "recommendation": "Applicant profile is within acceptable risk parameters. Proceed with standard approval workflow."
}
```

### `GET /health`

```json
{"status": "ok", "model_loaded": true}
```

---

## Model Performance

Trained on 5 000 synthetic applicants (80/20 split):

| Metric | Value |
|---|---|
| ROC-AUC | ~0.87 |
| Precision (High Risk) | ~0.80 |
| Recall (High Risk) | ~0.79 |

Top predictive features: `credit_history_score`, `debt_to_income_ratio`, `loan_amount/income`

---

## License

MIT
