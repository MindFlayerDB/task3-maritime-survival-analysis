# Real-World Dataset Analysis Project (Task 3)

**Author:** Tejbir Singh  
**Program:** Data Analyst Internship (Hyderabad) — Task 3  
**Dataset:** Maritime Passenger Survival Dataset (`n = 891`, Encyclopedia Titanica schema)

## Overview
This repository delivers an end-to-end exploratory and statistical analysis examining how passenger class, ticket fare, sex, age, and family structure impacted survival outcomes. The pipeline covers structural exploration, context-aware data cleaning, feature engineering, formal hypothesis testing, and multi-panel visualization.

## Key Quantitative Highlights
* **Missing Data Handling:** Imputed 177 missing `age` values (`19.9%`) via `(pclass, sex)` cohort medians and 2 missing `embarked` entries via mode.
* **Outlier Winsorization (Tukey IQR):** Upper fence calculated at `$77.57` (`Q1 = $12.17`, `Q3 = $38.33`, `IQR = $26.16`). Capped 117 extreme fares, reducing Fare SD by `45.2%` (`$42.93` → `$23.54`) and skewness by `57.8%` (`+2.56` → `+1.08`).
* **Hypothesis Testing:**
  * **Chi-Square Test (Sex vs. Survival):** `χ² = 192.95`, `dof = 1`, `p = 7.21e-44` (`78.2%` female vs. `29.7%` male survival).
  * **Welch's t-Test (Capped Fare):** `t = 5.57`, `p = 3.53e-08`.

## Visual Dashboards

### 1. Distributions & Data Cleaning Diagnostics
![Distributions and Data Cleaning Diagnostics](task3_distributions_cleaning.png)

### 2. Exploratory Data Analysis & Survival Insights
![EDA and Survival Insights](task3_eda_survival_insights.png)

## Repository Structure

```text
├── task3_real_world_analysis.py     # Modular Python script executing the full pipeline
├── task3_real_world_analysis.ipynb  # Interactive Jupyter Notebook
├── passenger_survival_raw.csv       # Raw input dataset (n = 891)
├── passenger_survival_cleaned.csv   # Preprocessed dataset with engineered features
├── task3_distributions_cleaning.png # 4-panel cleaning & distribution dashboard
├── task3_eda_survival_insights.png  # 4-panel EDA & correlation dashboard
└── README.md                        # Project documentation
