
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data/processed/cleaned_creditcard.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
VIS_DIR = REPORT_DIR / "visualizations"

VIS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset and best model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_DIR / "best_model.pkl")

X = df.drop(columns=["Class"])
y = df["Class"]

# Reproduce original test split
_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

sns.set_theme(style="whitegrid")

# 1. Confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"]
)

plt.title("FinGuard AI - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(VIS_DIR / "confusion_matrix.png", dpi=300)
plt.close()

# 2. ROC curve
fpr, tpr, _ = roc_curve(y_test, probabilities)
auc = roc_auc_score(y_test, probabilities)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(VIS_DIR / "roc_curve.png", dpi=300)
plt.close()

# 3. Precision-recall curve
precision, recall, _ = precision_recall_curve(
    y_test, probabilities
)

ap = average_precision_score(
    y_test, probabilities
)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label=f"AP = {ap:.4f}")
plt.axhline(y_test.mean(), linestyle="--")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig(VIS_DIR / "precision_recall_curve.png", dpi=300)
plt.close()

# 4. Baseline model comparison
results = pd.read_csv(
    REPORT_DIR / "model_comparison.csv"
)

metrics = [
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

results.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Baseline Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(VIS_DIR / "model_comparison.png", dpi=300)
plt.close()

# 5. Final classification report
report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / "classification_report.csv"
)

print("\nFinGuard AI - Final Model Evaluation")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("ROC AUC:", auc)
print("Average Precision:", ap)

print("\nAll evaluation reports generated!")
