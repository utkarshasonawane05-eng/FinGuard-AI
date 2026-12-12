
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data/processed/cleaned_creditcard.csv"
REPORT_DIR = BASE_DIR / "reports/visualizations"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("=" * 50)
print("FinGuard AI - Exploratory Data Analysis")
print("=" * 50)

print("\nDataset Shape:", df.shape)
print("\nStatistical Summary:")
print(df.describe())

print("\nTransaction Distribution:")
print(df["Class"].value_counts())


# 1. Transaction Class Distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Class",
    hue="Class",
    palette=["#16a34a", "#dc2626"],
    legend=False
)

plt.yscale("log")
plt.title("Legitimate vs Fraudulent Transactions")
plt.xticks([0, 1], ["Legitimate", "Fraudulent"])
plt.ylabel("Number of Transactions (Log Scale)")
plt.tight_layout()
plt.savefig(REPORT_DIR / "class_distribution.png", dpi=300)
plt.close()


# 2. Fraud Percentage
counts = df["Class"].value_counts().reindex([0, 1])

plt.figure(figsize=(8, 6))
plt.pie(
    counts,
    labels=["Legitimate", "Fraudulent"],
    autopct="%1.3f%%",
    colors=["#16a34a", "#dc2626"],
    explode=[0, 0.1]
)

plt.title("Fraud Transaction Percentage")
plt.tight_layout()
plt.savefig(REPORT_DIR / "fraud_percentage.png", dpi=300)
plt.close()


# 3. Transaction Amount Distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    df["Amount"],
    bins=50,
    color="#2563eb"
)

plt.yscale("log")
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency (Log Scale)")
plt.tight_layout()
plt.savefig(REPORT_DIR / "amount_distribution.png", dpi=300)
plt.close()


# 4. Fraud vs Legitimate Transaction Amount
plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount",
    hue="Class",
    palette=["#16a34a", "#dc2626"],
    legend=False,
    showfliers=False
)

plt.xticks([0, 1], ["Legitimate", "Fraudulent"])
plt.title("Transaction Amount Comparison")
plt.tight_layout()
plt.savefig(REPORT_DIR / "amount_comparison.png", dpi=300)
plt.close()


# 5. Feature Correlation Heatmap
plt.figure(figsize=(16, 12))

sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=300)
plt.close()


# 6. Transaction Time Analysis
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Time",
    hue="Class",
    bins=50,
    stat="density",
    common_norm=False,
    element="step",
    palette=["#16a34a", "#dc2626"]
)

plt.title("Transaction Time Analysis")
plt.xlabel("Time in Seconds")
plt.tight_layout()
plt.savefig(REPORT_DIR / "time_analysis.png", dpi=300)
plt.close()


print("\nAll 6 visualizations generated successfully!")
print("Reports saved at:", REPORT_DIR)
print("\nExploratory Data Analysis Completed!")
