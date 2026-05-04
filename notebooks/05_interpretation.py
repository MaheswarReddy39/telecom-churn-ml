# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

import shap
import matplotlib.pyplot as plt

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/raw/raw.csv")

# =========================
# DATA CLEANING
# =========================
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

df = df.drop("customerID", axis=1)

# =========================
# ENCODING
# =========================
df["Churn"] = df["Churn"].map({"Yes":1, "No":0})

le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    if df[col].nunique() == 2:
        df[col] = le.fit_transform(df[col])

df = pd.get_dummies(df, drop_first=True)

# =========================
# FEATURES & TARGET
# =========================
X = df.drop("Churn", axis=1)
y = df["Churn"]

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# SCALING
# =========================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# TRAIN MODEL (BEST MODEL)
# =========================
model = RandomForestClassifier()
model.fit(X_train, y_train)

# =========================
# SHAP ANALYSIS
# =========================
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

# =========================
# SHAP SUMMARY PLOT
# =========================
shap.summary_plot(shap_values, X_test)

# =========================
# FEATURE IMPORTANCE
# =========================
importances = model.feature_importances_

feature_names = df.drop("Churn", axis=1).columns

feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(feat_imp.head(10))