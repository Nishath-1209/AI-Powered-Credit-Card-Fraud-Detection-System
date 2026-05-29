import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="AI Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

model = pickle.load(open("fraud_rf.pkl", "rb"))
scaler = pickle.load(open("fraud_scaler.pkl", "rb"))
columns = pickle.load(open("fraud_columns.pkl", "rb"))

st.title("💳 AI Credit Card Fraud Detection System")

st.write(
    "Predict whether a credit card transaction is fraudulent"
)

st.sidebar.header("Transaction Details")

time = st.sidebar.number_input(
    "Transaction Time",
    min_value=0.0,
    value=10000.0
)

amount = st.sidebar.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=1000.0
)

features = {}

for i in range(1, 29):
    features[f"V{i}"] = st.sidebar.number_input(
        f"V{i}",
        value=0.0,
        format="%.4f"
    )

if st.button("Detect Fraud"):

    input_data = {
        "Time": time,
        "Amount": amount
    }

    input_data.update(features)

    df = pd.DataFrame([input_data])

    df = df.reindex(
        columns=columns,
        fill_value=0
    )

    if "Amount" in df.columns:
        df["Amount"] = scaler.transform(
            df[["Amount"]]
        )

    prediction = model.predict(df)[0]

    probability = (
        model.predict_proba(df)[0][1]
        * 100
    )

    if probability >= 90:
        risk_level = "CRITICAL"
    elif probability >= 70:
        risk_level = "HIGH"
    elif probability >= 40:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Fraud Probability",
            f"{probability:.2f}%"
        )

    with col2:
        st.metric(
            "Risk Level",
            risk_level
        )

    if prediction == 1:
        st.error(
            "⚠️ Fraudulent Transaction Detected"
        )
    else:
        st.success(
            "✅ Legitimate Transaction"
        )

    st.json({
        "fraud_probability":
        round(probability, 2),

        "risk_level":
        risk_level
    })