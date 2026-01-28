import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
st.markdown("""
<style>
.big-title {
    font-size: 40px;
    font-weight: 700;
}
.sub-title {
    color: #9aa0a6;
    font-size: 16px;
}
.risk-score {
    font-size: 48px;
    font-weight: bold;
}
.allow {
    background-color: #123f2b;
    padding: 20px;
    border-radius: 10px;
    color: #6dff9f;
    font-size: 22px;
}
.challenge {
    background-color: #3f3512;
    padding: 20px;
    border-radius: 10px;
    color: #ffd36d;
    font-size: 22px;
}
.block {
    background-color: #3f1212;
    padding: 20px;
    border-radius: 10px;
    color: #ff6d6d;
    font-size: 22px;
}
</style>
""", unsafe_allow_html=True)
# =========================
# Page Config
# =========================
st.set_page_config(page_title="Fraud Detection System", layout="centered")

st.title("💳 Real-Time Fraud Detection System")
st.write("Enter transaction details to assess fraud risk")

# =========================
# Sidebar Inputs
# =========================
st.sidebar.header("Transaction Details")

amount = st.sidebar.number_input("Transaction Amount", min_value=1, value=25000)
receiver_id = st.sidebar.text_input("Receiver ID", "R456")
device_id = st.sidebar.selectbox("Device ID", ["D_OLD", "D_NEW"])
location = st.sidebar.selectbox("Location", ["Delhi", "Chennai", "Mumbai", "Bangalore"])
txn_time = st.sidebar.time_input("Transaction Time", datetime.now().time())

# =========================
# Dummy History (same as yours)
# =========================
history_df = pd.DataFrame([
    {
        "amount": 500,
        "timestamp": datetime.now() - timedelta(hours=5),
        "device_id": "D_OLD",
        "location": "Delhi",
        "is_failed": 0,
        "receiver_id": "R001"
    },
    {
        "amount": 700,
        "timestamp": datetime.now() - timedelta(hours=2),
        "device_id": "D_OLD",
        "location": "Delhi",
        "is_failed": 0,
        "receiver_id": "R002"
    }
])

# =========================
# Feature Functions (SHORTENED)
# =========================
def build_features(amount, receiver_id, device_id, location, txn_time, history_df):
    hour = txn_time.hour
    is_night = int(hour < 5)

    avg_amt = history_df["amount"].mean()
    last_txn_time = history_df.iloc[-1]["timestamp"]
    gap = (datetime.now() - last_txn_time).total_seconds()

    return pd.DataFrame([{
        "hour_of_day": hour,
        "is_night_txn": is_night,
        "amount": amount,
        "amount_log": np.log1p(amount),
        "amount_vs_avg": amount / (avg_amt + 1),
        "txn_gap_seconds": gap,
        "device_changed": int(device_id != history_df.iloc[-1]["device_id"]),
        "location_changed": int(location != history_df.iloc[-1]["location"]),
        "first_time_receiver": int(receiver_id not in history_df["receiver_id"].values),
        "failed_attempts_1h": 0,
        "burst_txn_flag": int(gap < 60)
    }])

# =========================
# Fake Model (for demo)
# =========================
def predict_fraud(features):
    risk = (
        (features["amount"].values[0] > 20000)
        + features["is_night_txn"].values[0]
        + features["device_changed"].values[0]
        + features["location_changed"].values[0]
    )
    score = min(risk / 5, 1.0)

    if score < 0.3:
        decision = "ALLOW"
    elif score < 0.7:
        decision = "CHALLENGE"
    else:
        decision = "BLOCK"

    return score, decision

# =========================
# Button Action
# =========================
if st.button("🚀 Check Fraud Risk"):
    features = build_features(
        amount, receiver_id, device_id, location, txn_time, history_df
    )

    score, decision = predict_fraud(features)

    st.subheader("Fraud Analysis Result")
    st.markdown("### Fraud Risk Level")
    st.markdown("### Fraud Risk Level")
    st.progress(score)

    st.metric("Fraud Risk Score", round(score, 2))

    if decision == "ALLOW":
        st.success("✅ Transaction Allowed")
    elif decision == "CHALLENGE":
        st.warning("⚠️ Transaction Needs Verification")
    else:
        st.error("❌ Transaction Blocked")
