# 📊 Customer Churn Prediction System

An end-to-end machine learning web application built with **Python**, **scikit-learn**, and **Streamlit** to predict whether a telecom/subscription customer is likely to churn based on account and usage metrics.

🔗 **Live Demo:** [https://customer-churn-prediction-ai-2026.streamlit.app](https://customer-churn-prediction-ai-2026.streamlit.app)

---

## ✨ Features
- **Interactive Web Interface:** User-friendly Streamlit dashboard for entering customer attributes (tenure, monthly charges, support calls, total spend, contract type, etc.).
- **End-to-End ML Pipeline:** Uses a serialized preprocessing and classification pipeline (`customer_churn_pipeline.joblib`) for consistent feature transformation and real-time inference.
- **Instant Risk Assessment:** Outputs churn prediction alongside probability scores to support customer retention decisions.

---

## 🛠️ Tech Stack
- **Language:** Python
- **Machine Learning & Data Processing:** `scikit-learn`, `pandas`, `joblib`
- **Frontend & Deployment:** `Streamlit`, Streamlit Community Cloud

---

## 📂 Repository Structure
```text
├── app.py                             # Streamlit web application & inference UI
├── customer_churn_pipeline.joblib     # Serialized preprocessing + ML model pipeline
├── requirements.txt                   # Project dependencies
└── README.md                          # Project documentation

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/amnaghafar976-code/customer-churn-prediction.git](https://github.com/amnaghafar976-code/customer-churn-prediction.git)
   cd customer-churn-prediction
Install dependencies:
pip install -r requirements.txt
Launch the Streamlit app:
streamlit run app.py
