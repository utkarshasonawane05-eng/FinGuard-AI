
import pandas as pd
from pathlib import Path


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "cleaned_creditcard.csv"
)

OUTPUT_DIR = BASE_DIR / "tests" / "samples"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Total transactions:", len(df))


# Separate transaction classes
legitimate = df[df["Class"] == 0]

fraudulent = df[df["Class"] == 1]


# Generate legitimate sample
legitimate_sample = legitimate.sample(
    n=10,
    random_state=42
)


# Generate fraudulent sample
fraud_sample = fraudulent.sample(
    n=10,
    random_state=42
)


# Generate mixed sample
mixed_sample = pd.concat([

    legitimate.sample(
        n=50,
        random_state=42
    ),

    fraudulent.sample(
        n=50,
        random_state=42
    )

]).sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# Save CSV files without target column
samples = {

    "legitimate_sample": legitimate_sample,

    "fraud_sample": fraud_sample,

    "mixed_sample": mixed_sample

}


for name, sample in samples.items():

    features = sample.drop(columns=["Class"])

    features.to_csv(
        OUTPUT_DIR / f"{name}.csv",
        index=False
    )

    # Save actual labels for verification
    sample[["Class"]].to_csv(
        OUTPUT_DIR / f"{name}_labels.csv",
        index=False
    )

    print(f"\n{name}.csv created successfully.")

    print("Total:", len(sample))

    print(
        "Legitimate:",
        int((sample["Class"] == 0).sum())
    )

    print(
        "Fraudulent:",
        int((sample["Class"] == 1).sum())
    )


print("\nAll sample files generated successfully.")

print("Location:", OUTPUT_DIR)
