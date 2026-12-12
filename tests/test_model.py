
import pytest
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

from src.predict import (
    load_model,
    predict_transaction
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "cleaned_creditcard.csv"
)


# Sample transaction fixture

@pytest.fixture
def sample_transaction():

    transaction = {
        "Time": 1000.0,
        "Amount": 150.0
    }

    for i in range(1, 29):
        transaction[f"V{i}"] = 0.0

    return transaction


# Test 1: Model loading

def test_model_loading():

    model, features = load_model()

    assert model is not None

    assert features is not None

    assert len(features) == 30


# Test 2: Prediction functionality

def test_prediction(sample_transaction):

    result = predict_transaction(
        sample_transaction
    )

    assert result["prediction"] in [0, 1]

    assert result["status"] in [
        "Legitimate",
        "Fraudulent"
    ]


# Test 3: Fraud score range

def test_fraud_score(sample_transaction):

    result = predict_transaction(
        sample_transaction
    )

    assert 0 <= result["fraud_score"] <= 1


# Test 4: Risk score range

def test_risk_score(sample_transaction):

    result = predict_transaction(
        sample_transaction
    )

    assert 0 <= result["risk_score"] <= 100


# Test 5: Risk level validation

def test_risk_level(sample_transaction):

    result = predict_transaction(
        sample_transaction
    )

    assert result["risk_level"] in [
        "Low",
        "Medium",
        "High",
        "Critical"
    ]


# Test 6: Missing transaction feature

def test_missing_feature(sample_transaction):

    del sample_transaction["V1"]

    with pytest.raises(ValueError):

        predict_transaction(
            sample_transaction
        )


# Test 7: Invalid numerical input

def test_invalid_input(sample_transaction):

    sample_transaction["Amount"] = "invalid"

    with pytest.raises(ValueError):

        predict_transaction(
            sample_transaction
        )


# Test 8: Negative transaction amount

def test_negative_amount(sample_transaction):

    sample_transaction["Amount"] = -100

    with pytest.raises(ValueError):

        predict_transaction(
            sample_transaction
        )


# Test 9: Negative transaction time

def test_negative_time(sample_transaction):

    sample_transaction["Time"] = -10

    with pytest.raises(ValueError):

        predict_transaction(
            sample_transaction
        )


# Test 10: Missing numerical value

def test_nan_input(sample_transaction):

    sample_transaction["V2"] = np.nan

    with pytest.raises(ValueError):

        predict_transaction(
            sample_transaction
        )


# Test 11: Infinite numerical value

def test_infinite_input(sample_transaction):

    sample_transaction["V3"] = np.inf

    with pytest.raises(ValueError):

        predict_transaction(
            sample_transaction
        )


# Test 12: Prediction status consistency

def test_status_consistency(sample_transaction):

    result = predict_transaction(
        sample_transaction
    )

    expected_status = (
        "Fraudulent"
        if result["prediction"] == 1
        else "Legitimate"
    )

    assert result["status"] == expected_status


# Test 13: Prediction consistency

def test_prediction_consistency(sample_transaction):

    first = predict_transaction(
        sample_transaction
    )

    second = predict_transaction(
        sample_transaction
    )

    assert first["prediction"] == second["prediction"]

    assert first["fraud_score"] == pytest.approx(
        second["fraud_score"]
    )


# Test 14: Held-out model evaluation

def test_model_performance():

    df = pd.read_csv(DATA_PATH)

    model, features = load_model()

    X = df[list(features)]

    y = df["Class"]

    # Reproduce the original 20% test split

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    avg_precision = average_precision_score(
        y_test,
        probabilities
    )

    print("\n--- Model Performance ---")

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

    # Basic minimum performance checks

    assert roc_auc > 0.5

    assert avg_precision > y_test.mean()

    assert recall > 0

    assert f1 > 0
