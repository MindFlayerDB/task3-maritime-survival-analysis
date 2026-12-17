"""
Task 3: Real-World Dataset Analysis Project
Author: Tejbir Singh
Program: Data Analyst Internship (Hyderabad)
Dataset: Maritime Passenger Survival Dataset (n=891, Encyclopedia Titanica schema)
Description:
    Complete end-to-end data analysis pipeline covering:
    1. Data Loading & Structural Exploration (Shape, Types, Missingness, Duplicates)
    2. Data Cleaning & Preprocessing (Grouped Median Imputation, Mode Imputation, IQR Winsorization)
    3. Feature Engineering (family_size, is_alone, age_group)
    4. Exploratory Data Analysis & Statistical Hypothesis Testing (Chi-Square & Welch's t-Test)
    5. Multi-Panel Data Visualizations (Histograms, Boxplots, Bar Charts, Scatter Plots, Heatmap)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def load_data(filepath="passenger_survival_raw.csv"):
    """Loads raw dataset CSV and displays initial diagnostics."""
    df = pd.read_csv(filepath)
    print("=== 1. DATASET EXPLORATION ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate Rows: {df.duplicated().sum()}")
    print("\nMissing Values per Column:")
    print(df.isna().sum())
    print("\nSummary Statistics (Raw):")
    print(df.describe().round(2), "\n")
    return df


def clean_and_preprocess(df):
    """Applies deduplication, grouped median imputation, IQR capping, and feature engineering."""
    print("=== 2. DATA CLEANING & PREPROCESSING ===")
    df_clean = df.drop_duplicates().copy()

    # Context-aware imputation: Age by (pclass, sex) median
    df_clean["age"] = df_clean.groupby(["pclass", "sex"])["age"].transform(
        lambda s: s.fillna(s.median())
    )
    # Mode imputation for Embarked
    df_clean["embarked"] = df_clean["embarked"].fillna(df_clean["embarked"].mode()[0])

    # Tukey's IQR Outlier Detection & Winsorization on Fare
    q1 = df_clean["fare"].quantile(0.25)
    q3 = df_clean["fare"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = max(0.0, q1 - 1.5 * iqr)
    upper_fence = q3 + 1.5 * iqr
    n_outliers = (df_clean["fare"] > upper_fence).sum()

    df_clean["fare_capped"] = np.clip(df_clean["fare"], lower_fence, upper_fence)

    print(f"IQR Fare Fence: Q1=${q1:.2f}, Q3=${q3:.2f}, IQR=${iqr:.2f}, Upper=${upper_fence:.2f}")
    print(f"Outliers Winsorized: {n_outliers} ({n_outliers/len(df_clean)*100:.1f}%)")
    print(f"Fare Mean: ${df_clean['fare'].mean():.2f} -> ${df_clean['fare_capped'].mean():.2f}")
    print(f"Fare SD:   ${df_clean['fare'].std():.2f} -> ${df_clean['fare_capped'].std():.2f}")
    print(f"Fare Skew: {stats.skew(df_clean['fare']):.2f} -> {stats.skew(df_clean['fare_capped']):.2f}")

    # Feature Engineering
    df_clean["family_size"] = df_clean["sibsp"] + df_clean["parch"] + 1
    df_clean["is_alone"] = (df_clean["family_size"] == 1).astype(int)
    df_clean["age_group"] = pd.cut(
        df_clean["age"], bins=[0, 12, 18, 35, 60, 100],
        labels=["Child (0-12)", "Teen (13-18)", "Young Adult (19-35)", "Adult (36-60)", "Senior (60+)"]
    )
    df_clean.to_csv("passenger_survival_cleaned.csv", index=False)
    print(f"Cleaned Nulls Remaining: {df_clean.isna().sum().sum()}\n")
    return df_clean, upper_fence


def exploratory_analysis_and_tests(df_clean):
    """Performs grouped EDA and formal hypothesis testing."""
    print("=== 3. EXPLORATORY ANALYSIS & HYPOTHESIS TESTING ===")
    print("Survival Rate by Passenger Class:")
    print(df_clean.groupby("pclass")["survived"].agg(["count", "sum", "mean"]).round(4), "\n")

    print("Survival Rate by Sex:")
    print(df_clean.groupby("sex")["survived"].agg(["count", "sum", "mean"]).round(4), "\n")

    # Chi-Square Test of Independence: Sex vs Survived
    ct = pd.crosstab(df_clean["sex"], df_clean["survived"])
    chi2, p_chi2, dof, _ = stats.chi2_contingency(ct)
    print(f"Chi-Square Test (Sex vs Survival): chi2={chi2:.2f}, dof={dof}, p={p_chi2:.2e}")

    # Welch's Two-Sample t-Test: Capped Fare (Survivors vs Non-Survivors)
    f_surv = df_clean[df_clean["survived"] == 1]["fare_capped"]
    f_dead = df_clean[df_clean["survived"] == 0]["fare_capped"]
    t_stat, p_val = stats.ttest_ind(f_surv, f_dead, equal_var=False)
    print(f"Welch t-Test (Fare Capped): t={t_stat:.2f}, p={p_val:.2e}\n")


def generate_dashboards(df_raw, df_clean, upper_fence):
    """Generates two 4-panel visualization dashboards."""
    sns.set_theme(style="whitegrid")

    # Dashboard 1: Distributions & Preprocessing
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    sns.histplot(df_raw["age"].dropna(), bins=24, kde=True, color="#17365D", ax=axes[0, 0])
    axes[0, 0].set_title("Raw Age Distribution (Pre-Imputation)", fontweight="bold")
    sns.histplot(df_clean["age"], bins=24, kde=True, color="#008080", ax=axes[0, 1])
    axes[0, 1].set_title("Cleaned Age Distribution (Grouped Median)", fontweight="bold")
    sns.boxplot(x=df_raw["fare"], color="#4A90E2", ax=axes[1, 0])
    axes[1, 0].axvline(upper_fence, color="#D9534F", linestyle="--", label=f"Fence: ${upper_fence:.2f}")
    axes[1, 0].set_title("Raw Fare & Outlier Threshold", fontweight="bold")
    axes[1, 0].legend()
    sns.boxplot(x=df_clean["fare_capped"], color="#68B0AB", ax=axes[1, 1])
    axes[1, 1].set_title("Winsorized Fare Distribution", fontweight="bold")
    plt.tight_layout(pad=2.0)
    plt.savefig("task3_distributions_cleaning.png")
    plt.close()

    # Dashboard 2: EDA Insights
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), dpi=160)
    sns.barplot(data=df_clean, x="pclass", y="survived", hue="sex", palette=["#17365D", "#008080"], ax=axes[0, 0], errorbar=None)
    axes[0, 0].set_title("Survival Rate by Class & Sex", fontweight="bold")
    sns.barplot(data=df_clean, x="age_group", y="survived", color="#4A90E2", ax=axes[0, 1], errorbar=None)
    axes[0, 1].set_title("Survival Rate by Age Group", fontweight="bold")
    axes[0, 1].tick_params(axis="x", rotation=20)
    sns.scatterplot(data=df_clean, x="age", y="fare_capped", hue="survived", palette={0: "#D9534F", 1: "#008080"}, alpha=0.65, ax=axes[1, 0])
    axes[1, 0].set_title("Age vs. Capped Fare by Survival", fontweight="bold")
    num_cols = ["survived", "pclass", "age", "fare_capped", "family_size", "is_alone"]
    sns.heatmap(df_clean[num_cols].corr(), annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[1, 1])
    axes[1, 1].set_title("Correlation Matrix", fontweight="bold")
    plt.tight_layout(pad=2.0)
    plt.savefig("task3_eda_survival_insights.png")
    plt.close()
    print("Saved visualization dashboards.")


if __name__ == "__main__":
    raw_df = load_data()
    clean_df, fence = clean_and_preprocess(raw_df)
    exploratory_analysis_and_tests(clean_df)
    generate_dashboards(raw_df, clean_df, fence)
```[cite: 15]
