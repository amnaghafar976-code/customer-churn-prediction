
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)
import sklearn.compose._column_transformer as ct

if not hasattr(ct, '_RemainderColsList'):
    class _RemainderColsList(list):
        pass
    ct._RemainderColsList = _RemainderColsList

import sklearn.compose._column_transformer as ct

if not hasattr(ct, '_RemainderColsList'):
    class _RemainderColsList(list):
        pass
    ct._RemainderColsList = _RemainderColsList

# -------------------------------
# Load Trained Model
# -------------------------------
@st.cache_resource
def load_model():
    model_paths = [
        Path("artifacts/customer_churn_pipeline.joblib"),
        Path("customer_churn_pipeline.joblib")
    ]

    for path in model_paths:
        if path.exists():
            return joblib.load(path)

    raise FileNotFoundError(
        "Model file not found. Please place "
        "customer_churn_pipeline.joblib inside the artifacts folder."
    )

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# -------------------------------
# Application Title
# -------------------------------
st.title("📊 Customer Churn Prediction")
st.write(
    "Enter customer information below to predict "
    "whether the customer is likely to leave the service."
)

st.divider()

# -------------------------------
# Customer Input Form
# -------------------------------
st.subheader("Customer Information")

with st.form("customer_form"):

    tenure_months = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=500,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=50.0,
        step=1.0
    )

    support_calls_6m = st.number_input(
        "Support Calls (Last 6 Months)",
        min_value=0,
        max_value=100,
        value=2
    )

    total_spend_to_date = st.number_input(
        "Total Spend to Date",
        min_value=0.0,
        value=500.0,
        step=10.0
    )

    contract_type = st.text_input(
        "Contract Type",
        value="Month-to-month"
    )

    autopay = st.text_input(
        "AutoPay",
        value="Yes"
    )

    internet_type = st.text_input(
        "Internet Type",
        value="Fiber optic"
    )

    region = st.text_input(
        "Region",
        value="North"
    )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )

# -------------------------------
# Prediction
# -------------------------------
if submitted:

    input_data = pd.DataFrame([{
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "support_calls_6m": support_calls_6m,
        "total_spend_to_date": total_spend_to_date,
        "contract_type": contract_type,
        "autopay": autopay,
        "internet_type": internet_type,
        "region": region
    }])

    try:
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]
        churn_class_index = list(model.classes_).index(1)
        churn_probability = probabilities[churn_class_index]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Customer is Likely to Churn")
        else:
            st.success("✅ Customer is Not Likely to Churn")

        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

        st.progress(float(churn_probability))

        st.caption(
            "This prediction is an estimate based on the trained "
            "machine learning model."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# -------------------------------
# Footer
# -------------------------------
st.divider()
st.caption("Customer Churn Prediction | Machine Learning Project")
