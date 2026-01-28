import pandas as pd
import numpy as np
from datetime import timedelta

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score


# =========================
# Incoming Transaction
# =========================
txn = {
    "user_id": "U123",
    "receiver_id": "R456",
    "amount": 25000,
    "timestamp": "2026-01-23 02:14:00",
    "device_id": "D_NEW",
    "location": "Chennai"
}


# =========================
# User Transaction History
# =========================
history_df = pd.DataFrame([
    {
        "user_id": "U123",
        "receiver_id": "R001",
        "amount": 500,
        "timestamp": "2026-01-22 10:00:00",
        "device_id": "D_OLD",
        "location": "Delhi",
        "is_failed": 0
    },
    {
        "user_id": "U123",
        "receiver_id": "R002",
        "amount": 700,
        "timestamp": "2026-01-22 15:30:00",
        "device_id": "D_OLD",
        "location": "Delhi",
        "is_failed": 0
    }
])


# =========================
# Feature Engineering
# =========================
def preprocess_time(txn_time):
    txn_time = pd.to_datetime(txn_time)
    return {
        "hour_of_day": txn_time.hour,
        "day_of_week": txn_time.weekday(),
        "is_night_txn": int(txn_time.hour < 5)
    }


def amount_features(txn_amount, history_df):
    avg_amount = history_df["amount"].mean()
    daily_max = history_df["amount"].max()

    return {
        "amount": txn_amount,
        "amount_log": np.log1p(txn_amount),
        "amount_vs_avg": txn_amount / (avg_amount + 1),
        "amount_vs_daily_max": txn_amount / (daily_max + 1)
    }


def behavioral_features(txn_time, history_df, receiver_id):
    txn_time = pd.to_datetime(txn_time)

    last_24h = history_df[
        history_df["timestamp"] >= txn_time - timedelta(hours=24)
    ]

    receiver_txns = history_df[
        history_df["receiver_id"] == receiver_id
    ]

    return {
        "txn_count_24h": len(last_24h),
        "txn_sum_24h": last_24h["amount"].sum(),
        "avg_txn_amount_7d": history_df["amount"].mean(),
        "std_txn_amount_7d": history_df["amount"].std(),
        "first_time_receiver": int(len(receiver_txns) == 0),
        "receiver_frequency": len(receiver_txns)
    }


def velocity_features(txn_time, history_df):
    txn_time = pd.to_datetime(txn_time)
    history_df = history_df.sort_values("timestamp")

    last_txn_time = history_df.iloc[-1]["timestamp"]
    txn_gap = (txn_time - last_txn_time).total_seconds()

    failed_1h = history_df[
        (history_df["timestamp"] >= txn_time - timedelta(hours=1)) &
        (history_df["is_failed"] == 1)
    ]

    return {
        "txn_gap_seconds": txn_gap,
        "failed_attempts_1h": len(failed_1h),
        "burst_txn_flag": int(txn_gap < 60)
    }


def device_location_features(txn, history_df):
    last_device = history_df.iloc[-1]["device_id"]
    last_location = history_df.iloc[-1]["location"]

    return {
        "device_changed": int(txn["device_id"] != last_device),
        "location_changed": int(txn["location"] != last_location)
    }


def build_features(txn, history_df):
    history_df = history_df.copy()
    history_df["timestamp"] = pd.to_datetime(history_df["timestamp"])

    features = {}
    features.update(preprocess_time(txn["timestamp"]))
    features.update(amount_features(txn["amount"], history_df))
    features.update(behavioral_features(txn["timestamp"], history_df, txn["receiver_id"]))
    features.update(velocity_features(txn["timestamp"], history_df))
    features.update(device_location_features(txn, history_df))

    return pd.DataFrame([features])


# =========================
# Feature Vector
# =========================
feature_vector = build_features(txn, history_df)

print("\nFeature Vector:")
print(feature_vector)


# =========================
# Synthetic Training Data
# =========================
def generate_synthetic_data(n=5000, fraud_ratio=0.08, seed=42):
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "hour_of_day": rng.integers(0, 24, n),
        "day_of_week": rng.integers(0, 7, n),
        "is_night_txn": rng.integers(0, 2, n),
        "amount": rng.lognormal(mean=7.5, sigma=1.0, size=n).astype(int),
        "amount_log": 0,
        "amount_vs_avg": rng.random(n) * 5,
        "amount_vs_daily_max": rng.random(n) * 5,
        "txn_count_24h": rng.integers(0, 20, n),
        "txn_sum_24h": rng.integers(0, 200000, n),
        "avg_txn_amount_7d": rng.integers(200, 5000, n),
        "std_txn_amount_7d": rng.random(n) * 3000,
        "first_time_receiver": rng.integers(0, 2, n),
        "receiver_frequency": rng.integers(0, 50, n),
        "txn_gap_seconds": rng.integers(1, 86400, n),
        "failed_attempts_1h": rng.integers(0, 5, n),
        "burst_txn_flag": rng.integers(0, 2, n),
        "device_changed": rng.integers(0, 2, n),
        "location_changed": rng.integers(0, 2, n),
    })

    df["amount_log"] = np.log1p(df["amount"])

    risk = (
        (df["amount"] > 20000).astype(int)
        + df["is_night_txn"]
        + df["first_time_receiver"]
        + df["device_changed"]
        + df["location_changed"]
        + (df["failed_attempts_1h"] > 0).astype(int)
    )

    threshold = np.quantile(risk, 1 - fraud_ratio)
    df["label"] = (risk >= threshold).astype(int)

    return df


# =========================
# Model Training
# =========================
print("\n=== TRAINING STARTED ===")

data = generate_synthetic_data()

X = data.drop(columns=["label"])
y = data["label"]

FEATURE_COLUMNS = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:, 1]

print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print(classification_report(y_test, (y_prob > 0.5).astype(int)))

print("=== TRAINING COMPLETED ===")


# =========================
# Fraud Decision Engine
# =========================
def fraud_decision(model, feature_vector):
    feature_vector = feature_vector[FEATURE_COLUMNS]
    prob = model.predict_proba(feature_vector)[0, 1]

    if prob < 0.30:
        decision = "ALLOW"
    elif prob < 0.70:
        decision = "CHALLENGE"
    else:
        decision = "BLOCK"

    return prob, decision


risk_score, decision = fraud_decision(model, feature_vector)

print("\nFraud Risk Score:", round(risk_score, 3))
print("Decision:", decision)
