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
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# --------------------------------------------------
# 1. DIRECTORIES AND CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("report")
VIS_DIR = Path("visualizations")

REPORT_DIR.mkdir(exist_ok=True)
VIS_DIR.mkdir(exist_ok=True)

model_files = {
    "Random Forest": "random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Logistic Regression": "logistic_regression.pkl"
}

print("=" * 65)
print("STAGE 5 - MODEL EVALUATION AND VISUALIZATION")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

print("\nTest records:", len(y_test))

# --------------------------------------------------
# 3. EVALUATE MODELS
# --------------------------------------------------

evaluation_results = []
roc_data = {}
pr_data = {}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for index, (model_name, filename) in enumerate(model_files.items()):

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing model: {model_path}. Run Stage 4 first."
        )

    print("\n" + "=" * 65)
    print("Evaluating:", model_name)
    print("=" * 65)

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
    pr_auc = average_precision_score(y_test, probabilities)

    evaluation_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    })

    print("\nAccuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))
    print("PR-AUC   :", round(pr_auc, 4))

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        predictions,
        target_names=["BENIGN", "Bot"],
        zero_division=0
    )
    print(report)

    # Save classification report
    report_path = REPORT_DIR / (
        model_name.lower().replace(" ", "_")
        + "_classification_report.txt"
    )
    report_path.write_text(report, encoding="utf-8")

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["BENIGN", "Bot"],
        yticklabels=["BENIGN", "Bot"],
        ax=axes[index]
    )

    axes[index].set_title(model_name)
    axes[index].set_xlabel("Predicted Label")
    axes[index].set_ylabel("Actual Label")

    # ROC curve data
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_data[model_name] = (fpr, tpr, roc_auc)

    # Precision-recall curve data
    pr_precision, pr_recall, _ = precision_recall_curve(
        y_test, probabilities
    )
    pr_data[model_name] = (
        pr_recall, pr_precision, pr_auc
    )

# Save confusion matrix comparison
plt.tight_layout()
plt.savefig(
    VIS_DIR / "confusion_matrix_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# --------------------------------------------------
# 4. SAVE METRIC COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(evaluation_results)
results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
)

results_df.to_csv(
    REPORT_DIR / "detailed_model_evaluation.csv",
    index=False
)

print("\nFINAL EVALUATION RESULTS")
print(results_df.to_string(index=False))

# --------------------------------------------------
# 5. ROC CURVE
# --------------------------------------------------

plt.figure(figsize=(9, 6))

for name, (fpr, tpr, auc_value) in roc_data.items():
    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_value:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    VIS_DIR / "roc_curve_comparison.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 6. PRECISION-RECALL CURVE
# --------------------------------------------------

plt.figure(figsize=(9, 6))

for name, (recall_values, precision_values, auc_value) in pr_data.items():
    plt.plot(
        recall_values,
        precision_values,
        label=f"{name} (Average Precision = {auc_value:.3f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    VIS_DIR / "precision_recall_comparison.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 7. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

rf_model = joblib.load(MODEL_DIR / "random_forest.pkl")
feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)

top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.ylabel("Network Traffic Feature")
plt.title("Top 15 Random Forest Features")
plt.tight_layout()

plt.savefig(
    VIS_DIR / "random_forest_feature_importance.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 5 COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nGenerated reports:")
for file in REPORT_DIR.iterdir():
    print("-", file.name)

print("\nGenerated visualizations:")
for file in VIS_DIR.iterdir():
    print("-", file.name)