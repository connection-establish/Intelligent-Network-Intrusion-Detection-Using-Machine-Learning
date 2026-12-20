
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "final_intrusion_detection_model.pkl"
IMPUTER_PATH = MODEL_DIR / "imputer.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
FEATURE_PATH = MODEL_DIR / "feature_names.pkl"
THRESHOLD_PATH = MODEL_DIR / "threshold_config.json"

INPUT_FILE = RAW_DIR / "Friday-WorkingHours-Morning.pcap_ISCX.csv"

RESULT_FILE = OUTPUT_DIR / "detection_results.csv"
ALERT_FILE = OUTPUT_DIR / "intrusion_alerts.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD MODEL AND PREPROCESSING TOOLS
# --------------------------------------------------

def load_detection_system():

    required_files = [
        MODEL_PATH,
        IMPUTER_PATH,
        SCALER_PATH,
        FEATURE_PATH,
        THRESHOLD_PATH
    ]

    for file in required_files:
        if not file.exists():
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    model = joblib.load(MODEL_PATH)
    imputer = joblib.load(IMPUTER_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURE_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(
        threshold_config["classification_threshold"]
    )

    if not 0 < threshold < 1:
        raise ValueError("Invalid classification threshold.")

    return model, imputer, scaler, feature_names, threshold


# --------------------------------------------------
# 3. PREPARE NETWORK TRAFFIC DATA
# --------------------------------------------------

def prepare_traffic_data(df, feature_names):

    df.columns = df.columns.astype(str).str.strip()

    # Remove ground-truth label before prediction.
    # It must never be used as an input feature.
    if "Label" in df.columns:
        df = df.drop(columns=["Label"])

    missing_columns = [
        feature for feature in feature_names
        if feature not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Input file is missing required features: "
            + ", ".join(missing_columns)
        )

    # Select and reorder features exactly as during training
    X = df[feature_names].copy()

    # Convert values to numeric
    X = X.apply(pd.to_numeric, errors="coerce")

    # Handle infinite values
    X = X.replace([np.inf, -np.inf], np.nan)

    return X


# --------------------------------------------------
# 4. DETECT NETWORK INTRUSIONS
# --------------------------------------------------

def detect_intrusions():

    print("=" * 65)
    print("INTELLIGENT NETWORK INTRUSION DETECTION SYSTEM")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    print("\nLoading detection model...")

    model, imputer, scaler, feature_names, threshold = (
        load_detection_system()
    )

    print("Model loaded successfully.")
    print("Classification threshold:", threshold)

    # Load input CSV
    print("\nLoading network traffic records...")

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    print("Total records:", len(df))

    # Preserve actual labels for optional offline comparison
    actual_labels = None

    if "Label" in df.columns:
        actual_labels = (
            df["Label"].astype(str).str.strip().copy()
        )

    # Prepare features
    X = prepare_traffic_data(df, feature_names)

    print("Preparing features...")

    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)

    # Predict Bot probabilities
    print("\nAnalyzing network traffic...")

    probabilities = model.predict_proba(X_scaled)

    bot_class_index = list(model.classes_).index(1)

    bot_probabilities = probabilities[:, bot_class_index]

    predictions = (
        bot_probabilities >= threshold
    ).astype(int)

    # --------------------------------------------------
    # 5. CREATE DETECTION RESULTS
    # --------------------------------------------------

    results = pd.DataFrame({
        "Record_ID": np.arange(1, len(df) + 1),
        "Bot_Probability": bot_probabilities,
        "Detection_Threshold": threshold,
        "Prediction": predictions,
        "Predicted_Label": np.where(
            predictions == 1,
            "BOT",
            "BENIGN"
        ),
        "Detection_Time": datetime.now().isoformat(
            timespec="seconds"
        )
    })

    results["Alert_Status"] = np.where(
        predictions == 1,
        "POTENTIAL BOT INTRUSION",
        "NORMAL"
    )

    # Ground-truth labels are for offline evaluation only.
    if actual_labels is not None:

        results["Actual_Label"] = actual_labels.values

        results["Prediction_Correct"] = (
            (actual_labels == "Bot").astype(int).values
            == predictions
        )

    # Save all detection results
    results.to_csv(RESULT_FILE, index=False)

    # Save only potential Bot alerts
    alerts = results[results["Prediction"] == 1].copy()

    alerts.to_csv(ALERT_FILE, index=False)

    # --------------------------------------------------
    # 6. DISPLAY SUMMARY
    # --------------------------------------------------

    total_records = len(results)
    bot_records = int((predictions == 1).sum())
    benign_records = int((predictions == 0).sum())

    print("\n" + "=" * 65)
    print("INTRUSION DETECTION SUMMARY")
    print("=" * 65)

    print("Total records analysed:", total_records)
    print("BENIGN predictions:", benign_records)
    print("Potential BOT detections:", bot_records)

    if total_records > 0:
        print(
            "Potential BOT percentage:",
            round(bot_records / total_records * 100, 2),
            "%"
        )

    if actual_labels is not None:

        actual_bot_count = int(
            (actual_labels == "Bot").sum()
        )

        print("\nOffline dataset comparison:")
        print("Actual Bot records:", actual_bot_count)

        print(
            "Predictions correct:",
            int(results["Prediction_Correct"].sum())
        )

    print("\nDetection results saved:")
    print(RESULT_FILE)

    print("\nPotential intrusion alerts saved:")
    print(ALERT_FILE)

    print("\nSTAGE 9 DETECTION COMPLETED!")


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

if __name__ == "__main__":

    try:
        detect_intrusions()

    except Exception as error:
        print("\nDETECTION ERROR:")
        print(error)
