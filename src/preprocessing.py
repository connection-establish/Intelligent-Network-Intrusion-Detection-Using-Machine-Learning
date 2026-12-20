
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib

# Project paths
DATASET_PATH = Path(
    "dataset/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv"
)

PROCESSED_DIR = Path("dataset/processed")
MODELS_DIR = Path("models")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_data():

    print("=" * 60)
    print("NETWORK INTRUSION DETECTION")
    print("DATA PREPROCESSING")
    print("=" * 60)

    # 1. Load dataset
    print("\n1. Loading dataset...")

    df = pd.read_csv(DATASET_PATH, low_memory=False)
    df.columns = df.columns.str.strip()

    print("Original records:", len(df))

    # 2. Clean labels
    df["Label"] = df["Label"].astype(str).str.strip()

    # Keep only expected classes for this binary experiment
    df = df[df["Label"].isin(["BENIGN", "Bot"])].copy()

    # 3. Remove duplicate records
    print("\n2. Removing duplicate records...")

    duplicates = df.duplicated().sum()
    print("Duplicates found:", duplicates)

    df = df.drop_duplicates().copy()

    print("Records after duplicate removal:", len(df))

    # 4. Separate features and target
    print("\n3. Separating features and labels...")

    X = df.drop(columns=["Label"])

    # Convert all features to numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    # Handle infinite values
    X = X.replace([np.inf, -np.inf], np.nan)

    # Remove columns that contain no usable values
    X = X.dropna(axis=1, how="all")

    y = df["Label"].map({
        "BENIGN": 0,
        "Bot": 1
    })

    # 5. Split dataset BEFORE fitting preprocessing steps
    print("\n4. Splitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # 6. Handle missing values
    print("\n5. Handling missing values...")

    imputer = SimpleImputer(strategy="median")

    X_train = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X.columns,
        index=X_train.index
    )

    X_test = pd.DataFrame(
        imputer.transform(X_test),
        columns=X.columns,
        index=X_test.index
    )

    # 7. Standardize features
    print("\n6. Standardizing features...")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 8. Save prepared data
    print("\n7. Saving processed datasets...")

    np.save(PROCESSED_DIR / "X_train.npy", X_train_scaled)
    np.save(PROCESSED_DIR / "X_test.npy", X_test_scaled)

    np.save(PROCESSED_DIR / "y_train.npy", y_train.to_numpy())
    np.save(PROCESSED_DIR / "y_test.npy", y_test.to_numpy())

    joblib.dump(imputer, MODELS_DIR / "imputer.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    joblib.dump(
        list(X.columns),
        MODELS_DIR / "feature_names.pkl"
    )

    print("\n8. Class distribution")

    print("Training:")
    print(y_train.value_counts().rename(
        index={0: "BENIGN", 1: "Bot"}
    ))

    print("\nTesting:")
    print(y_test.value_counts().rename(
        index={0: "BENIGN", 1: "Bot"}
    ))

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    preprocess_data()
