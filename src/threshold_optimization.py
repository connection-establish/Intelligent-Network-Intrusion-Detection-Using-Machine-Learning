
import numpy as np
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("report")
VIS_DIR = Path("visualizations")

REPORT_DIR.mkdir(exist_ok=True)
VIS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

print("=" * 70)
print("STAGE 8 - CLASSIFICATION THRESHOLD OPTIMIZATION")
print("=" * 70)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("\nTraining records:", len(y_train))
print("Testing records:", len(y_test))

# --------------------------------------------------
# 3. LOAD OPTIMIZED RANDOM FOREST
# --------------------------------------------------

optimized_model = joblib.load(
    MODEL_DIR / "optimized_random_forest.pkl"
)

# --------------------------------------------------
# 4. CREATE VALIDATION SPLIT
# --------------------------------------------------

X_fit, X_validation, y_fit, y_validation = train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train
)

print("\nModel fitting records:", len(y_fit))
print("Validation records:", len(y_validation))

# Train a fresh model without validation records
threshold_model = clone(optimized_model)

print("\nTraining validation model...")
threshold_model.fit(X_fit, y_fit)

# --------------------------------------------------
# 5. GET VALIDATION PROBABILITIES
# --------------------------------------------------

validation_probabilities = threshold_model.predict_proba(
    X_validation
)[:, 1]

# --------------------------------------------------
# 6. TEST DIFFERENT THRESHOLDS
# --------------------------------------------------

thresholds = np.arange(0.10, 0.91, 0.05)

threshold_results = []

for threshold in thresholds:

    predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_validation, predictions, zero_division=0
    )

    recall = recall_score(
        y_validation, predictions, zero_division=0
    )

    f1 = f1_score(
        y_validation, predictions, zero_division=0
    )

    f2 = fbeta_score(
        y_validation, predictions, beta=2, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_validation, predictions, labels=[0, 1]
    ).ravel()

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "F2_Score": f2,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp,
        "True_Negatives": tn
    })

threshold_df = pd.DataFrame(threshold_results)

# --------------------------------------------------
# 7. SELECT BEST THRESHOLD
# --------------------------------------------------

best_index = threshold_df["F2_Score"].idxmax()

best_threshold = float(
    threshold_df.loc[best_index, "Threshold"]
)

print("\n" + "=" * 70)
print("THRESHOLD SELECTION RESULTS")
print("=" * 70)

print(threshold_df.to_string(index=False))

print("\nSelected threshold:", best_threshold)

threshold_df.to_csv(
    REPORT_DIR / "threshold_validation_results.csv",
    index=False
)

# --------------------------------------------------
# 8. SAVE THRESHOLD GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["F1_Score"],
    marker="o",
    label="F1-score"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["F2_Score"],
    marker="o",
    label="F2-score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Selected threshold = {best_threshold:.2f}"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Threshold Optimization on Validation Data")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    VIS_DIR / "threshold_optimization.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. REFIT MODEL ON ALL TRAINING DATA
# --------------------------------------------------

print("\nRefitting optimized model on all training data...")

final_model = clone(optimized_model)
final_model.fit(X_train, y_train)

# --------------------------------------------------
# 10. EVALUATE ON UNTOUCHED TEST DATA
# --------------------------------------------------

test_probabilities = final_model.predict_proba(X_test)[:, 1]

default_predictions = (
    test_probabilities >= 0.50
).astype(int)

optimized_predictions = (
    test_probabilities >= best_threshold
).astype(int)

def evaluate_predictions(name, predictions):

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results = {
        "Method": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1_Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "F2_Score": fbeta_score(
            y_test, predictions, beta=2, zero_division=0
        ),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),
        "True_Negatives": int(tn)
    }

    print("\n" + name)
    print("-" * 50)
    print(pd.Series(results).to_string())

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["BENIGN", "Bot"],
        zero_division=0
    ))

    return results

default_results = evaluate_predictions(
    "Default Threshold (0.50)",
    default_predictions
)

optimized_results = evaluate_predictions(
    f"Optimized Threshold ({best_threshold:.2f})",
    optimized_predictions
)

# --------------------------------------------------
# 11. SAVE FINAL TEST COMPARISON
# --------------------------------------------------

test_results = pd.DataFrame([
    default_results,
    optimized_results
])

test_results.to_csv(
    REPORT_DIR / "threshold_test_comparison.csv",
    index=False
)

# --------------------------------------------------
# 12. CONFUSION MATRIX VISUALIZATION
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, name, predictions in zip(
    axes,
    ["Default Threshold (0.50)",
     f"Optimized Threshold ({best_threshold:.2f})"],
    [default_predictions, optimized_predictions]
):

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["BENIGN", "Bot"],
        yticklabels=["BENIGN", "Bot"],
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()

plt.savefig(
    VIS_DIR / "threshold_confusion_matrix.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 13. SAVE FINAL MODEL AND THRESHOLD
# --------------------------------------------------

joblib.dump(
    final_model,
    MODEL_DIR / "final_intrusion_detection_model.pkl"
)

threshold_config = {
    "model": "Optimized Random Forest",
    "classification_threshold": best_threshold,
    "positive_class": "Bot",
    "negative_class": "BENIGN",
    "selection_metric": "F2-score",
    "validation_split": 0.25,
    "random_state": RANDOM_STATE
}

with open(
    MODEL_DIR / "threshold_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(threshold_config, file, indent=4)

print("\n" + "=" * 70)
print("STAGE 8 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFinal model saved:")
print(MODEL_DIR / "final_intrusion_detection_model.pkl")

print("\nThreshold configuration saved:")
print(MODEL_DIR / "threshold_config.json")

print("\nReports:")
print("- threshold_validation_results.csv")
print("- threshold_test_comparison.csv")

print("\nVisualizations:")
print("- threshold_optimization.png")
print("- threshold_confusion_matrix.png")
