# Telecom Customer Churn Prediction & Revenue Forecasting

## Introduction

In today’s competitive telecom industry, retaining customers is more important than acquiring new ones. Companies lose a significant amount of revenue when customers leave their services. This project focuses on analyzing customer data and building machine learning models to predict customer churn and estimate revenue.

The goal of this project is to identify patterns in customer behavior and use those patterns to predict whether a customer is likely to leave the service. Along with churn prediction, this project also includes a regression task to estimate customer revenue, which helps in understanding business performance.

---

## Problem Statement

There are two main objectives in this project:

1. Predict whether a customer will churn or not (Classification Problem)
2. Predict the monthly revenue generated from a customer (Regression Problem)

By solving these two problems, businesses can take better decisions such as offering discounts, improving services, or targeting high-risk customers.

---

## Dataset Description

The dataset used in this project is the Telco Customer Churn dataset. It contains detailed information about customers including:

- Customer demographics (gender, senior citizen, partner, dependents)
- Services used (phone service, internet service, streaming services, etc.)
- Contract details (monthly, yearly, etc.)
- Billing information (monthly charges, total charges)
- Tenure (how long the customer stayed)

This dataset includes both categorical and numerical features, which makes it suitable for applying different preprocessing techniques.

---

## Step 1: Exploratory Data Analysis (EDA)

Before building models, I performed exploratory data analysis to understand the dataset.

### Key steps performed:

- Loaded the dataset and checked its structure
- Identified the number of rows and columns
- Checked data types of each column
- Handled incorrect data types (e.g., TotalCharges converted to numeric)
- Checked for missing values and handled them

### Visualizations created:

- Churn distribution plot to understand how many customers are leaving
- Correlation heatmap to find relationships between numerical features
- Histogram for tenure to understand customer retention
- Boxplot for monthly charges to detect outliers
- Multiple bivariate plots to analyze relationships between features and churn

### Observations:

- Customers with shorter tenure are more likely to churn
- Higher monthly charges are associated with higher churn
- Contract type has a strong impact on churn behavior

---

## Step 2: Data Preprocessing

After understanding the data, the next step was to prepare it for machine learning models.

### Data Cleaning:

- Converted TotalCharges column into numeric format
- Filled missing values using median
- Removed unnecessary columns like customerID

### Encoding:

Machine learning models cannot work with text data, so I converted categorical variables into numerical form:

- Label Encoding was applied to binary columns
- One-Hot Encoding was applied to columns with multiple categories

### Feature Engineering:

To improve model performance, I created new features:

- AvgMonthlySpend → TotalCharges divided by tenure
- ServiceCount → Total number of services used by a customer
- ContractValue → MonthlyCharges multiplied by tenure

These features help the model better understand customer behavior.

### Feature Scaling:

To ensure better model performance, I applied scaling techniques:

- StandardScaler (for normalization)
- MinMaxScaler (for value range scaling)

### Data Splitting:

The dataset was split into training, validation, and test sets to properly evaluate the model.

---

## Step 3: Classification (Churn Prediction)

The classification task is used to predict whether a customer will churn or not.

### Models used:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

### Evaluation Metrics:

Each model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### Results:

After comparing all models, Random Forest performed the best in terms of accuracy and overall performance.

---

## Step 4: Regression (Revenue Prediction)

The regression task is used to predict the monthly charges of a customer.

### Target variable:

- MonthlyCharges

### Models used:

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)

### Evaluation Metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Results:

Random Forest and Linear Regression gave better results compared to other models.

---

## Step 5: Model Interpretation

Understanding how a model makes decisions is very important.

- Feature importance was analyzed to see which features affect churn the most
- SHAP values were used to explain individual predictions

This step helps in making the model more transparent and understandable.

---

## Key Insights

From this project, the following insights were identified:

- Customers with high monthly charges are more likely to churn
- Month-to-month contract customers have a higher churn rate
- Customers with longer tenure are less likely to leave
- Customers using fewer services tend to churn more

These insights can help businesses design better retention strategies.

---

## Project Structure

telecom-churn-ml/
│
├── data/
│   ├── raw/
│   ├── processed/
│
├── notebooks/
│   ├── 01_eda.py
│   ├── 02_preprocessing.py
│   ├── 03_classification.py
│   ├── 04_regression.py
│   ├── 05_interpretation.py
│
├── models/
│   ├── best_classifier.pkl
│   ├── best_regressor.pkl

│
├── reports/
│   ├── figures/
│   ├── classification_results.txt
│   ├── regression_results.txt
│
├── README.md

---

## Tools and Technologies Used

- Python
- Pandas and NumPy for data manipulation
- Matplotlib and Seaborn for visualization
- Scikit-learn for machine learning models
- SHAP for model interpretation

---

## Conclusion

This project demonstrates a complete machine learning workflow, starting from data exploration to model building and evaluation. It provides a practical understanding of how machine learning can be applied to solve real-world business problems.

By predicting customer churn and revenue, this system can help companies make better decisions and improve customer retention strategies.

---

## Future Improvements

- Add a web application for user interaction
- Deploy the model using Flask or Streamlit
- Improve accuracy using advanced models
- Perform hyperparameter tuning for better performance

---