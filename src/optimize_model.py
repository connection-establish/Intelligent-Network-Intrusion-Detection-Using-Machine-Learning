
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# --------------------------------------------------
# 1. DIRECTORIES
# --------------------------------------------------

DATA_DIR = Path("dataset/processed")
MODEL_DIR = Path("models")
REPORT_DIR = Path("report")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("=" * 65)
print("STAGE 6 - RANDOM FOREST OPTIMIZATION")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD TRAINING DATA ONLY
# --------------------------------------------------

print("\nLoading training data...")

X_train = np.load(DATA_DIR / "X_train.npy")
y_train = np.load(DATA_DIR / "y_train.npy")

print("Training records:", X_train.shape[0])
print("Features:", X_train.shape[1])

print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts().rename(
    index={0: "BENIGN", 1: "Bot"}
))

# --------------------------------------------------
# 3. DEFINE RANDOM FOREST
# --------------------------------------------------

random_forest = RandomForestClassifier(
    random_state=42,
    n_jobs=1
)

# --------------------------------------------------
# 4. DEFINE SEARCH SPACE
# --------------------------------------------------

parameter_grid = {
    "n_estimators": [100, 150, 200, 250],
    "max_depth": [None, 15, 20, 25, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
    "class_weight": ["balanced", "balanced_subsample"]
}

# --------------------------------------------------
# 5. CROSS-VALIDATION
# --------------------------------------------------

cross_validation = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# --------------------------------------------------
# 6. RANDOMIZED SEARCH
# --------------------------------------------------

search = RandomizedSearchCV(
    estimator=random_forest,
    param_distributions=parameter_grid,
    n_iter=10,
    scoring="average_precision",
    cv=cross_validation,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    refit=True,
    return_train_score=True
)

print("\nStarting hyperparameter optimization...")
print("This may take several minutes or longer.")

start_time = time.time()

search.fit(X_train, y_train)

elapsed_time = time.time() - start_time

# --------------------------------------------------
# 7. DISPLAY BEST RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("OPTIMIZATION COMPLETED")
print("=" * 65)

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation Average Precision:")
print(round(search.best_score_, 4))

print("\nOptimization time:")
print(round(elapsed_time, 2), "seconds")

# --------------------------------------------------
# 8. SAVE OPTIMIZED MODEL
# --------------------------------------------------

best_model = search.best_estimator_

joblib.dump(
    best_model,
    MODEL_DIR / "optimized_random_forest.pkl"
)

# --------------------------------------------------
# 9. SAVE SEARCH RESULTS
# --------------------------------------------------

search_results = pd.DataFrame(search.cv_results_)

search_results = search_results.sort_values(
    by="rank_test_score"
)

search_results.to_csv(
    REPORT_DIR / "hyperparameter_search_results.csv",
    index=False
)

# Save best parameter configuration
best_parameters = pd.DataFrame([
    {
        "Best_CV_Average_Precision": search.best_score_,
        "Optimization_Time_Seconds": elapsed_time,
        **search.best_params_
    }
])

best_parameters.to_csv(
    REPORT_DIR / "best_random_forest_parameters.csv",
    index=False
)

print("\nSaved optimized model:")
print(MODEL_DIR / "optimized_random_forest.pkl")

print("\nSaved optimization reports:")
print(REPORT_DIR / "hyperparameter_search_results.csv")
print(REPORT_DIR / "best_random_forest_parameters.csv")

print("\nSTAGE 6 COMPLETED SUCCESSFULLY!")
