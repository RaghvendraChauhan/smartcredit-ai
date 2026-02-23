# ======================================================
# SMART CREDIT AI - ADVANCED TRAINING SCRIPT
# ======================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ================= LOAD DATA ==========================

data = pd.read_csv("data/credit_data.csv")

X = data.drop("default", axis=1)
y = data["default"]

# ================= SPLIT DATA =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================= SCALING ============================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ================= MODELS =============================

log_model = LogisticRegression()
rf_model = RandomForestClassifier()

log_model.fit(X_train_scaled, y_train)
rf_model.fit(X_train_scaled, y_train)

# ================= ACCURACY ===========================

log_acc = accuracy_score(y_test, log_model.predict(X_test_scaled))
rf_acc = accuracy_score(y_test, rf_model.predict(X_test_scaled))

print("Logistic Accuracy:", log_acc)
print("Random Forest Accuracy:", rf_acc)

# ================= CROSS VALIDATION ===================

cv_log = cross_val_score(log_model, X_train_scaled, y_train, cv=5).mean()
cv_rf = cross_val_score(rf_model, X_train_scaled, y_train, cv=5).mean()

print("Logistic CV:", cv_log)
print("Random Forest CV:", cv_rf)

# ================= CHOOSE BEST ========================

if rf_acc > log_acc:
    best_model = rf_model
    best_name = "Random Forest"
else:
    best_model = log_model
    best_name = "Logistic Regression"

print("Best Model:", best_name)

# ================= SAVE EVERYTHING ====================

os.makedirs("model", exist_ok=True)

joblib.dump(log_model, "model/logistic_model.pkl")
joblib.dump(rf_model, "model/rf_model.pkl")
joblib.dump(best_model, "model/credit_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(X_test_scaled, "model/X_test.pkl")
joblib.dump(y_test, "model/y_test.pkl")

# Save metrics
metrics = {
    "log_acc": log_acc,
    "rf_acc": rf_acc,
    "cv_log": cv_log,
    "cv_rf": cv_rf,
    "best_model": best_name
}

joblib.dump(metrics, "model/model_metrics.pkl")

print("All models and metrics saved successfully.")