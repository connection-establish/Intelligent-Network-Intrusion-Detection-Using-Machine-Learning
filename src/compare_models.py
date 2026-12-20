
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. DIRECTORIES
# --------------------------------------------------

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("report")
VIS_DIR = Path("visualizations")

REPORT_DIR.mkdir(exist_ok=True)
VIS_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("STAGE 7 - OPTIMIZED MODEL TESTING")
print("=" * 70)

# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("\nTest records:", len(y_test))

# --------------------------------------------------
# 3. LOAD TRAINED MODELS
# --------------------------------------------------

model_files = {
    "Random Forest": "random_forest.pkl",
    "Optimized Random Forest": "optimized_random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Logistic Regression": "logistic_regression.pkl"
}

results = []
predictions_by_model = {}

# --------------------------------------------------
# 4. EVALUATE EACH MODEL
# --------------------------------------------------

for model_name, filename in model_files.items():

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Complete Stage 4 and Stage 6 first."
        )

    print("\n" + "=" * 70)
    print("Evaluating:", model_name)
    print("=" * 70)

    model = joblib.load(model_path)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, probabilities)

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    })

    predictions_by_model[model_name] = predictions

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Bot Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        predictions,
        target_names=["BENIGN", "Bot"],
        zero_division=0
    )
    print(report)

    report_filename = (
        model_name.lower().replace(" ", "_")
        + "_stage7_report.txt"
    )

    (REPORT_DIR / report_filename).write_text(
        report, encoding="utf-8"
    )

# --------------------------------------------------
# 5. SAVE COMPARISON TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
)

results_df.to_csv(
    REPORT_DIR / "stage7_model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# --------------------------------------------------
# 6. CREATE PERFORMANCE COMPARISON CHART
# --------------------------------------------------

metrics = ["Accuracy", "Precision", "Recall", "F1_Score"]

chart_data = results_df.set_index("Model")[metrics]

chart_data.plot(
    kind="bar",
    figsize=(12, 7),
    ylim=(0, 1.05)
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Model")
plt.xticks(rotation=20, ha="right")
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    VIS_DIR / "stage7_performance_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 7. FALSE NEGATIVE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["False_Negatives"]
)

plt.title("False Negative Comparison - Bot Attacks Missed")
plt.xlabel("Machine Learning Model")
plt.ylabel("Number of Missed Bot Attacks")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    VIS_DIR / "stage7_false_negative_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 70)
print("STAGE 7 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nSaved comparison:")
print(REPORT_DIR / "stage7_model_comparison.csv")

print("\nGenerated charts:")
print(VIS_DIR / "stage7_performance_comparison.png")
print(VIS_DIR / "stage7_false_negative_comparison.png")
