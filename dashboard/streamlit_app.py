import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"

st.set_page_config(
    page_title="Credit Risk Scoring",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {font-size: 2.2rem; font-weight: 700; color: #1f3c88;}
    .risk-high {background: #ffe0e0; border-left: 5px solid #e74c3c; padding: 1rem; border-radius: 4px;}
    .risk-low  {background: #e0f5e9; border-left: 5px solid #27ae60; padding: 1rem; border-radius: 4px;}
    .metric-card {background: #f8f9fa; padding: 1rem; border-radius: 8px; text-align: center;}
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">💳 Credit Risk Scoring Dashboard</p>', unsafe_allow_html=True)
st.markdown("AI-powered credit default risk prediction using Machine Learning.")
st.divider()

# ── Sidebar: Applicant Form ──────────────────────────────────────────────────
with st.sidebar:
    st.header("📋 Applicant Data")

    age = st.slider("Age", min_value=18, max_value=80, value=35)
    income = st.number_input("Annual Income (USD)", min_value=15000, max_value=500000,
                             value=55000, step=1000, format="%d")
    loan_amount = st.number_input("Loan Amount (USD)", min_value=1000, max_value=100000,
                                  value=12000, step=500, format="%d")
    loan_duration_months = st.selectbox(
        "Loan Duration (months)", options=[12, 24, 36, 48, 60, 84, 120], index=2
    )
    credit_history_score = st.slider("Credit History Score", min_value=300, max_value=850, value=680)
    employment_years = st.number_input("Employment Years", min_value=0.0, max_value=40.0,
                                       value=5.0, step=0.5)
    num_existing_loans = st.number_input("Existing Active Loans", min_value=0, max_value=10,
                                         value=1, step=1)
    debt_to_income_ratio = st.slider(
        "Debt-to-Income Ratio", min_value=0.0, max_value=1.0, value=0.35, step=0.01,
        format="%.2f"
    )

    predict_btn = st.button("🔍 Analyze Risk", use_container_width=True, type="primary")

# ── Main Panel ───────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown('<div class="metric-card"><b>Loan / Income Ratio</b><br>'
                f'<span style="font-size:1.5rem">{loan_amount/income:.1%}</span></div>',
                unsafe_allow_html=True)
with col2:
    st.markdown('<div class="metric-card"><b>Monthly Payment Est.</b><br>'
                f'<span style="font-size:1.5rem">${loan_amount/loan_duration_months:,.0f}</span></div>',
                unsafe_allow_html=True)
with col3:
    score_color = "#27ae60" if credit_history_score >= 700 else ("#f39c12" if credit_history_score >= 580 else "#e74c3c")
    st.markdown(f'<div class="metric-card"><b>Credit Score Band</b><br>'
                f'<span style="font-size:1.5rem; color:{score_color}">{credit_history_score}</span></div>',
                unsafe_allow_html=True)

st.divider()

if predict_btn:
    payload = {
        "age": age,
        "income": float(income),
        "loan_amount": float(loan_amount),
        "loan_duration_months": loan_duration_months,
        "credit_history_score": credit_history_score,
        "employment_years": float(employment_years),
        "num_existing_loans": num_existing_loans,
        "debt_to_income_ratio": float(debt_to_income_ratio),
    }

    with st.spinner("Scoring applicant..."):
        try:
            response = requests.post(API_URL, json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API. Make sure the FastAPI server is running on port 8000.")
            st.stop()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    is_high_risk = result["risk_label"] == "HIGH RISK"
    css_class = "risk-high" if is_high_risk else "risk-low"
    icon = "🔴" if is_high_risk else "🟢"

    st.markdown(
        f'<div class="{css_class}">'
        f'<h2>{icon} Verdict: {result["risk_label"]}</h2>'
        f'<p style="margin:0">{result["recommendation"]}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Risk Probability")
    col_a, col_b = st.columns(2)

    with col_a:
        st.metric("High Risk Probability", f"{result['probability_high_risk']:.1%}")
        st.progress(result["probability_high_risk"])

    with col_b:
        st.metric("Low Risk Probability", f"{result['probability_low_risk']:.1%}")
        st.progress(result["probability_low_risk"])

    st.markdown(f"**Model Confidence:** `{result['confidence']}`")

else:
    st.info("👈 Fill in the applicant details on the left and click **Analyze Risk**.")
    st.markdown("""
    #### How it works
    1. Enter applicant financial data in the sidebar
    2. The dashboard calls a **FastAPI** backend
    3. A trained **Random Forest** model returns the default probability
    4. Result displayed with confidence level and recommendation
    """)
