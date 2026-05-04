# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/raw/raw.csv")

# =========================
# DATA CLEANING
# =========================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')

# Fill missing values (FIXED ERROR)
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Drop unnecessary column
df = df.drop("customerID", axis=1)

# =========================
# ENCODING
# =========================

# Convert target column
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Label encoding for binary columns
le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    if df[col].nunique() == 2:
        df[col] = le.fit_transform(df[col])

# One-hot encoding for remaining columns
df = pd.get_dummies(df, drop_first=True)

# =========================
# FEATURE ENGINEERING
# =========================

df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)
df["ServiceCount"] = df.iloc[:, 5:15].sum(axis=1)
df["ContractValue"] = df["MonthlyCharges"] * df["tenure"]

# =========================
# SPLIT FEATURES & TARGET
# =========================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# =========================
# TRAIN / TEST SPLIT
# =========================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# =========================
# SCALING
# =========================

# Standard Scaling
scaler_std = StandardScaler()
X_train_std = scaler_std.fit_transform(X_train)
X_val_std = scaler_std.transform(X_val)
X_test_std = scaler_std.transform(X_test)

# MinMax Scaling
scaler_mm = MinMaxScaler()
X_train_mm = scaler_mm.fit_transform(X_train)
X_val_mm = scaler_mm.transform(X_val)
X_test_mm = scaler_mm.transform(X_test)

# =========================
# OUTPUT CHECK
# =========================

print("Preprocessing Completed Successfully")
print("Train Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Test Shape:", X_test.shape)
df.to_csv("data/processed/processed_data.csv", index=False)