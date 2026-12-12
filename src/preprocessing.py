
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data/raw/creditcard.csv"
PROCESSED_PATH = BASE_DIR / "data/processed/cleaned_creditcard.csv"


def preprocess_data():

    print("=" * 50)
    print("FinGuard AI - Data Preprocessing")
    print("=" * 50)

    # Load dataset
    df = pd.read_csv(RAW_PATH)

    print("\nOriginal Dataset Shape:", df.shape)

    # Display first five records
    print("\nFirst Five Records:")
    print(df.head())

    # Dataset information
    print("\nDataset Information:")
    df.info()

    # Check missing values
    print("\nTotal Missing Values:")
    print(df.isnull().sum().sum())

    # Check duplicate records
    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    # Remove exact duplicate records
    df = df.drop_duplicates().copy()

    # Check class distribution
    print("\nTransaction Distribution:")
    print(df["Class"].value_counts())

    # Calculate fraud percentage
    fraud_percentage = df["Class"].mean() * 100

    print(f"\nFraud Percentage: {fraud_percentage:.4f}%")

    # Create processed data directory
    PROCESSED_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Save cleaned dataset
    df.to_csv(PROCESSED_PATH, index=False)

    print("\nCleaned Dataset Shape:", df.shape)

    print("\nDataset saved successfully!")
    print("Saved at:", PROCESSED_PATH)

    print("\nData Preprocessing Completed!")


if __name__ == "__main__":
    preprocess_data()
