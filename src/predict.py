
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


@lru_cache(maxsize=1)
def load_model():

    model = joblib.load(
        MODEL_DIR / "best_model.pkl"
    )

    feature_names = joblib.load(
        MODEL_DIR / "feature_names.pkl"
    )

    return model, feature_names


def predict_transaction(transaction):

    model, feature_names = load_model()

    # Validate required features
    missing = [
        feature for feature in feature_names
        if feature not in transaction
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    # Prepare input data
    input_data = pd.DataFrame(
        [transaction],
        columns=feature_names
    )

    input_data = input_data.apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(input_data.to_numpy()).all():
        raise ValueError("Invalid numerical values")

    if input_data["Amount"].iloc[0] < 0:
        raise ValueError("Amount cannot be negative")

    if input_data["Time"].iloc[0] < 0:
        raise ValueError("Time cannot be negative")

    # Predict transaction
    prediction = int(
        model.predict(input_data)[0]
    )

    fraud_score = float(
        model.predict_proba(input_data)[0][1]
    )

    risk_score = round(fraud_score * 100, 2)

    # Risk classification
    if fraud_score >= 0.80:
        risk_level = "Critical"

    elif fraud_score >= 0.50:
        risk_level = "High"

    elif fraud_score >= 0.20:
        risk_level = "Medium"

    else:
        risk_level = "Low"

    result = {
        "prediction": prediction,
        "status": (
            "Fraudulent"
            if prediction == 1
            else "Legitimate"
        ),
        "fraud_score": round(fraud_score, 6),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "amount": float(transaction["Amount"]),
        "alert": prediction == 1
    }

    return result
