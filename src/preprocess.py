import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def load_data(path):

    df = pd.read_csv(path)

    # convert TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # drop ID column
    df = df.drop("customerID", axis=1)

    # ---------- Feature Engineering ----------

    df["avg_monthly_value"] = df["TotalCharges"] / (df["tenure"] + 1)

    services = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["service_score"] = (df[services] == "Yes").sum(axis=1)

    return df


def preprocess_data(df):

    X = df.drop("Churn", axis=1)
    y = df["Churn"].map({"Yes":1, "No":0})

    numeric_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        "avg_monthly_value",
        "service_score"
    ]

    categorical_features = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "Dependents",
        "InternetService",
        "TechSupport",
        "Contract",
        "PaperlessBilling"
    ]

    # numeric pipeline
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # categorical pipeline
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # combine pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    # split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )


    return X_train, X_test, y_train, y_test, preprocessor
#%%
