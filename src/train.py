from pathlib import Path
from sklearn.metrics import roc_auc_score

# project root
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "churn_data.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.preprocess import load_data, preprocess_data


# load dataset
df = load_data(DATA_PATH)

# preprocessing
X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)



# ---------- Model 1 ----------
log_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        solver="liblinear",
        penalty="l2",
        C=0.5,
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# ---------- Model 2 ----------
rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42
    ))
])


print("Training Logistic Regression...")
log_model.fit(X_train, y_train)

print("Training Random Forest...")
rf_model.fit(X_train, y_train)


# predictions
pred1 = log_model.predict(X_test)
pred2 = rf_model.predict(X_test)

# probabilities for ROC-AUC
probs1 = log_model.predict_proba(X_test)[:,1]
probs2 = rf_model.predict_proba(X_test)[:,1]

print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, pred1))
print("ROC-AUC:", roc_auc_score(y_test, probs1))
print(classification_report(y_test, pred1))
print(confusion_matrix(y_test, pred1))

print("\n--- Random Forest ---")
print("Accuracy:", accuracy_score(y_test, pred2))
print("ROC-AUC:", roc_auc_score(y_test, probs2))
print(classification_report(y_test, pred2))
print(confusion_matrix(y_test, pred2))

# save model
log_auc = roc_auc_score(y_test, probs1)
rf_auc = roc_auc_score(y_test, probs2)

best_model = log_model if log_auc > rf_auc else rf_model

joblib.dump(best_model, MODEL_PATH)

print("Best model saved based on ROC-AUC.")
print(f"\nModel saved to {MODEL_PATH}")

from sklearn.metrics import RocCurveDisplay
import matplotlib.pyplot as plt

RocCurveDisplay.from_predictions(y_test, probs1, name="Logistic")
RocCurveDisplay.from_predictions(y_test, probs2, name="Random Forest")

plt.show()
#%%
