# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    if df[col].nunique() == 2:
        df[col] = le.fit_transform(df[col])

df = pd.get_dummies(df, drop_first=True)

# =========================
# TARGET & FEATURES
# =========================
y = df["MonthlyCharges"]
X = df.drop("MonthlyCharges", axis=1)

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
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
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "ElasticNet": ElasticNet(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(),
    "SVR": SVR()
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

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results[name] = r2

    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)
# =========================
# FINAL COMPARISON
# =========================
print("\n===== FINAL RESULTS =====")
for model, score in results.items():
    print(f"{model}: {score}")

import pickle

# example best model
best_model = RandomForestRegressor()
best_model.fit(X_train, y_train)

pickle.dump(best_model, open("models/best_regressor.pkl", "wb"))

print("Regressor model saved")  

with open("reports/regression_results.txt", "w") as f:
    for model, score in results.items():
        f.write(f"{model}: {score}\n")

print("Regression results saved")

import matplotlib.pyplot as plt

plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred)

plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")

plt.savefig("reports/figures/actual_vs_predicted.png")
plt.show()