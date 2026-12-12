
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    average_precision_score
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data/processed/cleaned_creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("FinGuard AI - Hyperparameter Tuning")

# Load dataset
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

# Reproduce the original data split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Machine learning pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(
        sampling_strategy=0.1,
        random_state=42
    )),
    ("classifier", XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=2
    ))
])

# Hyperparameter search space
parameters = {
    "classifier__n_estimators": [100, 150, 200],
    "classifier__max_depth": [3, 5, 7],
    "classifier__learning_rate": [0.01, 0.05, 0.1],
    "classifier__subsample": [0.8, 1.0],
    "classifier__colsample_bytree": [0.8, 1.0]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameters,
    n_iter=8,
    scoring="average_precision",
    cv=cv,
    verbose=2,
    n_jobs=1,
    random_state=42
)

print("\nHyperparameter tuning started...")

search.fit(X_train, y_train)

tuned_model = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation Score:")
print(search.best_score_)

# Compare models using validation data
previous_model = joblib.load(
    MODEL_DIR / "best_model.pkl"
)

old_score = average_precision_score(
    y_val,
    previous_model.predict_proba(X_val)[:, 1]
)

new_score = average_precision_score(
    y_val,
    tuned_model.predict_proba(X_val)[:, 1]
)

print("\nPrevious Model Score:", old_score)
print("Tuned XGBoost Score:", new_score)

joblib.dump(
    tuned_model,
    MODEL_DIR / "tuned_xgboost.pkl"
)

if new_score > old_score:
    joblib.dump(
        tuned_model,
        MODEL_DIR / "best_model.pkl"
    )
    print("\nTuned XGBoost selected!")
else:
    print("\nPrevious best model retained.")

pd.DataFrame(search.cv_results_).to_csv(
    REPORT_DIR / "tuning_results.csv",
    index=False
)

print("\nHyperparameter Tuning Completed!")
