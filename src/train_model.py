
import pandas as pd
import joblib
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data/processed/cleaned_creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def train_models():

    print("=" * 60)
    print("FinGuard AI - Machine Learning Model Training")
    print("=" * 60)

    # Load cleaned dataset
    df = pd.read_csv(DATA_PATH)

    # Separate features and target
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Split dataset into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create validation dataset for model selection
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )

    print("\nTraining samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    # Define machine learning algorithms
    algorithms = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            n_jobs=-1,
            random_state=42
        ),

        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        )
    }

    results = []
    best_model = None
    best_model_name = None
    best_score = -1

    # Train and compare models
    for name, algorithm in algorithms.items():

        print("\nTraining:", name)

        start_time = time.time()

        # Scaling and SMOTE applied only to training data
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(
                sampling_strategy=0.1,
                random_state=42
            )),
            ("classifier", algorithm)
        ])

        model.fit(X_train, y_train)

        # Validation predictions
        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]

        training_time = time.time() - start_time

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_val, predictions),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, predictions, zero_division=0
            ),
            "ROC AUC": roc_auc_score(
                y_val, probabilities
            ),
            "Average Precision": average_precision_score(
                y_val, probabilities
            ),
            "Training Time": training_time
        }

        results.append(metrics)

        print("Accuracy:", round(metrics["Accuracy"], 4))
        print("Precision:", round(metrics["Precision"], 4))
        print("Recall:", round(metrics["Recall"], 4))
        print("F1 Score:", round(metrics["F1 Score"], 4))
        print("ROC AUC:", round(metrics["ROC AUC"], 4))
        print(
            "Average Precision:",
            round(metrics["Average Precision"], 4)
        )

        # Select best model using Average Precision
        if metrics["Average Precision"] > best_score:
            best_score = metrics["Average Precision"]
            best_model = model
            best_model_name = name

        # Save each trained model
        filename = name.lower().replace(" ", "_") + ".pkl"

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

        print(name, "saved successfully!")

    # Save model comparison report
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nModel Performance Comparison:")
    print(results_df.to_string(index=False))

    # Evaluate selected model on untouched test data
    test_predictions = best_model.predict(X_test)
    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    test_results = {
        "Model": best_model_name,
        "Accuracy": accuracy_score(y_test, test_predictions),
        "Precision": precision_score(
            y_test, test_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, test_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, test_predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(
            y_test, test_probabilities
        ),
        "Average Precision": average_precision_score(
            y_test, test_probabilities
        )
    }

    pd.DataFrame([test_results]).to_csv(
        REPORT_DIR / "test_results.csv",
        index=False
    )

    # Save best model
    joblib.dump(
        best_model,
        MODEL_DIR / "best_model.pkl"
    )

    # Save feature names
    joblib.dump(
        X.columns.tolist(),
        MODEL_DIR / "feature_names.pkl"
    )

    print("\n" + "=" * 60)
    print("BEST MODEL:", best_model_name)
    print("=" * 60)

    print("\nFinal Test Results:")
    for key, value in test_results.items():
        print(key, ":", value)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))

    print("\nBest model saved successfully!")
    print("Model Training Completed!")


if __name__ == "__main__":
    train_models()
