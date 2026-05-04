# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")


# =========================
# LOAD DATASET (CORRECT PATH)
# =========================
df = pd.read_csv("data/raw/raw.csv")

print("First 5 rows:")
print(df.head())


# =========================
# BASIC INFO
# =========================
print("\nShape:", df.shape)

print("\nInfo:")
df.info()

print("\nDescription:")
print(df.describe())


# =========================
# HANDLE MISSING VALUES
# =========================
print("\nMissing Values:")
print(df.isnull().sum())

# Fix TotalCharges column (IMPORTANT)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')

df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)


# =========================
# TARGET VARIABLE ANALYSIS
# =========================
plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.savefig("reports/figures/churn_distribution.png")
plt.show()


# =========================
# CORRELATION HEATMAP
# =========================
numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(10,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("reports/figures/heatmap.png")
plt.show()


# =========================
# DISTRIBUTION PLOTS
# =========================
plt.figure(figsize=(6,4))
df["tenure"].hist(bins=30)
plt.title("Tenure Distribution")
plt.savefig("reports/figures/tenure_distribution.png")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x=df["MonthlyCharges"])
plt.title("Monthly Charges Boxplot")
plt.savefig("reports/figures/monthly_charges_boxplot.png")
plt.show()


# =========================
# BIVARIATE ANALYSIS
# =========================

sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Tenure vs Churn")
plt.show()

sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.show()

sns.countplot(x="Contract", hue="Churn", data=df)
plt.title("Contract vs Churn")
plt.show()

sns.countplot(x="InternetService", hue="Churn", data=df)
plt.title("Internet Service vs Churn")
plt.show()

sns.countplot(x="PaymentMethod", hue="Churn", data=df)
plt.xticks(rotation=45)
plt.title("Payment Method vs Churn")
plt.show()


# =========================
# BUSINESS INSIGHTS
# =========================
print("\nBusiness Insights:")
print("1. Customers with month-to-month contracts have higher churn rates.")
print("2. Customers with higher monthly charges are more likely to churn.")
print("3. Customers with longer tenure are less likely to churn.")