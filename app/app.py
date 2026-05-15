import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os
from datetime import datetime

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide"
)

# -------------------------
# Load model
# -------------------------
model = joblib.load("models/xgboost.joblib")
amount_scaler = joblib.load("models/scaler_Amount.joblib")
time_scaler = joblib.load("models/scaler_Time.joblib")

LOG_FILE = "app/prediction_log.csv"

# -------------------------
# Helpers
# -------------------------
def generate_transaction_features(amount, time, profile):
    if profile == "Normal Customer":
        v_values = np.random.normal(0, 1, 28)

    elif profile == "Suspicious Activity":
        v_values = np.array([
            -1.5, 2.0, -2.0, 1.5, -1.0, 1.0, -2.5,
            1.5, -1.2, -2.0, 1.0, -1.0, 0.5, -1.5,
            0.8, -1.2, -2.0, 1.0, -0.5, 0.7, -0.8,
            0.9, -0.4, 0.3, -0.2, 0.1, -0.3, 0.2
        ])

    else:
        # Strong fraud-like signature
        v_values = np.array([
            -10.0, 8.0, -12.0, 7.0, -9.0, 5.0, -11.0,
            6.0, -8.0, -13.0, 9.0, -10.0, 4.0, -9.0,
            3.0, -8.0, -12.0, 5.0, -6.0, 4.0, -5.0,
            3.0, -4.0, 2.0, -3.0, 1.5, -2.5, 1.0
        ])

    scaled_amount = amount_scaler.transform([[amount]])[0][0]
    scaled_time = time_scaler.transform([[time]])[0][0]

    input_data = {}

    for i in range(1, 29):
        input_data[f"V{i}"] = [v_values[i - 1]]

    input_data["scaled_Amount"] = [scaled_amount]
    input_data["scaled_Time"] = [scaled_time]

    df = pd.DataFrame(input_data)

    df = df[
        [f"V{i}" for i in range(1, 29)] +
        ["scaled_Amount", "scaled_Time"]
    ]

    return df

def load_logs():
    if os.path.exists(LOG_FILE):
        return pd.read_csv(LOG_FILE)

    return pd.DataFrame(columns=[
        "timestamp",
        "amount",
        "time",
        "risk_profile",
        "fraud_probability",
        "prediction"
    ])


def save_log(row):
    logs = load_logs()
    logs = pd.concat([logs, pd.DataFrame([row])], ignore_index=True)
    logs.to_csv(LOG_FILE, index=False)


# -------------------------
# UI
# -------------------------
st.title("💳 Credit Card Fraud Detection Dashboard")
st.write("Live Fraud Monitoring & Prediction System")

logs = load_logs()

total_tx = len(logs)
fraud_count = len(logs[logs["prediction"] == "Fraud"]) if total_tx > 0 else 0
fraud_rate = (fraud_count / total_tx * 100) if total_tx > 0 else 0

k1, k2, k3 = st.columns(3)

k1.metric("Total Transactions", total_tx)
k2.metric("Fraud Alerts", fraud_count)
k3.metric("Fraud Rate", f"{fraud_rate:.2f}%")

tab1, tab2 = st.tabs(["📊 Analytics", "🚨 Live Prediction"])

# -------------------------
# Analytics
# -------------------------
with tab1:
    if total_tx == 0:
        st.info("No transactions yet. Use Live Prediction to generate analytics.")

    else:
        c1, c2 = st.columns(2)

        with c1:
            fig = px.histogram(
                logs,
                x="fraud_probability",
                nbins=20,
                title="Fraud Probability Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = px.pie(
                logs,
                names="risk_profile",
                title="Risk Profile Distribution"
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Prediction History")
        st.dataframe(
            logs.sort_values("timestamp", ascending=False),
            use_container_width=True
        )

# -------------------------
# Live Prediction
# -------------------------
with tab2:
    st.subheader("Preset Scenarios")

    if "amount" not in st.session_state:
        st.session_state.amount = 100.0
        st.session_state.time = 10000.0
        st.session_state.profile = "Normal Customer"

    c1, c2, c3 = st.columns(3)

    with c1:
        if st.button("🟢 Legit Example"):
            st.session_state.amount = 50.0
            st.session_state.time = 15000.0
            st.session_state.profile = "Normal Customer"

    with c2:
        if st.button("🟠 Suspicious Example"):
            st.session_state.amount = 3000.0
            st.session_state.time = 5000.0
            st.session_state.profile = "Suspicious Activity"

    with c3:
        if st.button("🔴 Fraud Example"):
            st.session_state.amount = 25000.0
            st.session_state.time = 10.0
            st.session_state.profile = "High-Risk Transaction"

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=st.session_state.amount
    )

    time = st.number_input(
        "Transaction Time",
        min_value=0.0,
        value=st.session_state.time
    )

    profile = st.selectbox(
        "Risk Profile",
        [
            "Normal Customer",
            "Suspicious Activity",
            "High-Risk Transaction"
        ],
        index=[
            "Normal Customer",
            "Suspicious Activity",
            "High-Risk Transaction"
        ].index(st.session_state.profile)
    )

    if st.button("Predict Fraud"):
        df = generate_transaction_features(amount, time, profile)

        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]

        label = "Fraud" if prediction == 1 else "Legitimate"

        if prediction == 1:
            st.error("🚨 Fraudulent Transaction Detected")
        else:
            st.success("✅ Legitimate Transaction")

        st.metric("Fraud Probability", f"{probability:.6%}")

        save_log({
            "timestamp": datetime.now(),
            "amount": amount,
            "time": time,
            "risk_profile": profile,
            "fraud_probability": probability,
            "prediction": label
        })