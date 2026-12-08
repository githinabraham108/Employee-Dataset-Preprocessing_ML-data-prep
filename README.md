# Employee-Dataset-Preprocessing_ML-data-prep

A complete data preprocessing pipeline built in Python to clean, explore, analyze, encode, and scale an employee dataset for machine learning readiness.

## Overview

Raw datasets often contain missing entries, duplicate records, outliers, inconsistent labels, and mixed data types that can degrade machine learning model performance. This project walks through a preprocessing workflow—transforming raw employee data (`Employee.csv`) into a clean, numeric, and properly scaled feature set

## Dataset

The dataset (`Employee.csv`) contains employee records with the following core attributes:
- **Firm / Company:** Employer name
- **Age:** Employee age
- **Salary:** Employee compensation
- **Location / Place:** Work city
- **Country:** Country of employment
- **Gender:** Binary gender indicator

## Workflow & Key Steps

1. **Data Importing & Inspection**
   - Loaded the raw dataset using Pandas and inspected initial records, column data types, and summary structure.

2. **Data Cleaning**
   - **Missing Values:** Imputed missing numeric values using median (`Age`) and mean (`Salary`), and filled missing categorical values (`Firm`, `Location`) using the most frequent category.
   - **Duplicates:** Identified and removed duplicate rows.
   - **Outliers & Invalid Entries:** Detected outliers using IQR and boxplots, replaced invalid `0` entries in `Age` with `NaN`, and cleaned affected rows.

3. **Data Exploration **
   - Examined unique value counts across all features and standardized inconsistent company names (`Tata Consultancy Services` → `TCS`, `Infosys Pvt Lmt` → `Infosys`, `Congnizant` → `CTS`).
   - Computed descriptive statistics (mean, mode, standard deviation, skewness, and kurtosis) and visualized feature correlations via a heatmap.
   - Standardized column naming (`Company` → `Firm`, `Place` → `Location`).

4. **Exploratory Data Analysis (EDA)**
   - Filtered and visualized age-to-salary trends for targeted employee segments (`Age > 40` and `Salary < 5000`).
   - Aggregated and plotted employee distribution across locations.

5. **Categorical Encoding & Feature Selection**
   - Applied One-Hot Encoding (`pd.get_dummies`) to nominal categorical features (`Firm` and `Location`).
   - Removed zero-variance columns (`Country`) that carry no predictive signal.

6. **Train-Test Split & Feature Scaling**
   - Split the dataset into training and testing sets (`70/30` split) prior to scaling to prevent data leakage.
   - Applied both **Standardization** (`StandardScaler`) and **Normalization** (`MinMaxScaler`) to prepare features for machine learning algorithms.

## Technologies Used

- **Python 3**
- **Pandas & NumPy** – Data manipulation, imputation, and encoding
- **Matplotlib & Seaborn** – Outlier detection, correlation heatmaps, and exploratory charts
- **Scikit-learn** – `SimpleImputer`, `train_test_split`, `StandardScaler`, and `MinMaxScaler`
