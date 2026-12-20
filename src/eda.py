
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
DATASET_PATH = Path("dataset/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv")
OUTPUT_DIR = Path("visualizations")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def run_eda():

    print("=" * 60)
    print("NETWORK INTRUSION DETECTION - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Load dataset
    df = pd.read_csv(DATASET_PATH, low_memory=False)

    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()

    print("\nDataset loaded:", df.shape)

    # ---------------------------------
    # 1. Traffic classification
    # ---------------------------------

    print("\n1. TRAFFIC CLASSIFICATION")

    label_counts = df["Label"].value_counts()

    print(label_counts)

    print("\nTraffic percentages:")
    print((label_counts / len(df) * 100).round(2))

    plt.figure(figsize=(9, 6))

    sns.countplot(
        data=df,
        x="Label",
        hue="Label",
        order=label_counts.index,
        legend=False
    )

    plt.title("Network Traffic Classification")
    plt.xlabel("Traffic Category")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "traffic_distribution.png", dpi=300)
    plt.close()

    # ---------------------------------
    # 2. Missing values
    # ---------------------------------

    print("\n2. MISSING VALUES")

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    print(missing if not missing.empty else "No missing values")

    plt.figure(figsize=(10, 5))

    if not missing.empty:
        missing.plot(kind="bar")
        plt.title("Missing Values by Feature")
        plt.xlabel("Feature")
        plt.ylabel("Missing Values")
        plt.xticks(rotation=45, ha="right")
    else:
        plt.text(0.5, 0.5, "No missing values found",
                 ha="center", va="center")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "missing_values.png", dpi=300)
    plt.close()

    # ---------------------------------
    # 3. Numeric feature correlations
    # ---------------------------------

    print("\n3. FEATURE CORRELATION ANALYSIS")

    numeric_df = df.drop(columns=["Label"]).apply(
        pd.to_numeric, errors="coerce"
    )

    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)

    # Select 15 features with highest variance
    variances = numeric_df.var().sort_values(ascending=False)
    selected_features = variances.head(15).index

    correlation = numeric_df[selected_features].corr()

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        linewidths=0.3
    )

    plt.title("Correlation Between Network Traffic Features")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()

    # ---------------------------------
    # 4. Benign vs Bot comparison
    # ---------------------------------

    print("\n4. BENIGN VS BOT ANALYSIS")

    df["Traffic_Type"] = df["Label"].apply(
        lambda label: "Benign" if label == "BENIGN" else "Attack"
    )

    traffic_comparison = df["Traffic_Type"].value_counts()

    print(traffic_comparison)

    plt.figure(figsize=(9, 6))

    sns.countplot(
        data=df,
        x="Traffic_Type",
        hue="Traffic_Type",
        legend=False
    )

    plt.title("Benign Traffic vs Attack Traffic")
    plt.xlabel("Traffic Type")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "benign_vs_attack.png", dpi=300)
    plt.close()

    # ---------------------------------
    # 5. Statistical summary
    # ---------------------------------

    print("\n5. STATISTICAL SUMMARY")

    summary = numeric_df.describe().T

    summary.to_csv(OUTPUT_DIR / "statistical_summary.csv")

    print(summary.head(10))

    print("\nEDA COMPLETED SUCCESSFULLY!")

    print("\nGenerated files:")

    for file in OUTPUT_DIR.iterdir():
        print(file)


if __name__ == "__main__":
    run_eda()
