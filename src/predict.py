import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

model = joblib.load(MODEL_PATH)

def predict(data: dict):

    df = pd.DataFrame([data])

    # feature engineering
    df["avg_monthly_value"] = df["TotalCharges"] / (df["tenure"] + 1)

    services = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport"
    ]

    df["service_score"] = (df[services] == "Yes").sum(axis=1)

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "churn_prediction": int(prediction),
        "churn_probability": float(probability)
    }