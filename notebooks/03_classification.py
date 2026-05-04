# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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
# MODELS
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

# =========================
# TRAIN & EVALUATE
# =========================
results = {}

for name, model in models.items():
    print("\n=========================")
    print("Model:", name)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    # =========================
    # MODEL COMPARISON GRAPH
    # =========================

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8,5))
    plt.bar(results.keys(), results.values())
    plt.xticks(rotation=45)
    plt.title("Classification Model Comparison")

    plt.savefig("reports/figures/model_comparison.png")
    plt.show()

    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))

# =========================
# FINAL COMPARISON
# =========================
print("\n===== FINAL RESULTS =====")
for model, acc in results.items():
    print(f"{model}: {acc}")

import pickle
best_model = RandomForestClassifier()
best_model.fit(X_train, y_train)

# save
pickle.dump(best_model, open("models/best_classifier.pkl", "wb"))

print("Classifier model saved")

with open("reports/classification_results.txt", "w") as f:
    for model, acc in results.items():
        f.write(f"{model}: {acc}\n")

print("Classification results saved")