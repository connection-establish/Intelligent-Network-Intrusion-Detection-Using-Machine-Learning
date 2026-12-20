
import pandas as pd
from pathlib import Path

DATASET_PATH = Path("dataset/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv")


def inspect_dataset():

    print("=" * 60)
    print("INTELLIGENT NETWORK INTRUSION DETECTION")
    print("CIC-IDS2017 DATASET INSPECTION")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print("ERROR: Dataset file not found!")
        return

    print("\nLoading dataset...")

    df = pd.read_csv(DATASET_PATH, low_memory=False)

    # Clean column names
    df.columns = df.columns.str.strip()

    print("\n1. DATASET DIMENSIONS")
    print("-" * 40)
    print("Total records:", df.shape[0])
    print("Total features:", df.shape[1])

    print("\n2. COLUMN NAMES")
    print("-" * 40)

    for column in df.columns:
        print(column)

    print("\n3. FIRST FIVE RECORDS")
    print("-" * 40)
    print(df.head())

    print("\n4. MISSING VALUES")
    print("-" * 40)
    print("Total missing values:", df.isnull().sum().sum())

    print("\n5. DUPLICATE RECORDS")
    print("-" * 40)
    print("Duplicates:", df.duplicated().sum())

    print("\n6. TRAFFIC CLASSIFICATION")
    print("-" * 40)

    if "Label" in df.columns:
        print(df["Label"].value_counts(dropna=False))
    else:
        print("Label column not found!")

    print("\nDATASET INSPECTION COMPLETED.")


if __name__ == "__main__":
    inspect_dataset()
