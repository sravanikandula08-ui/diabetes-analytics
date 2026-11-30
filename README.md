# 🩺 Diabetes Health Indicators Analytics & Risk Modeling (BRFSS 2015)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sravanikandula08-ui/diabetes-analytics/blob/main/Diabities.ipynb)

**End-to-End Exploratory Data Analysis, Classification Modeling, and SHAP Explainability on CDC BRFSS 2015 Healthcare Data**

---

## Executive Summary

This project analyzes **253,680** survey responses from the **CDC Behavioral Risk Factor Surveillance System (BRFSS 2015)** to predict diabetes status and uncover the primary clinical, behavioral, and demographic risk drivers. Four supervised machine learning models are benchmarked, tuned, and interpreted using **SHAP (SHapley Additive exPlanations)**—including a **gender-stratified analysis** comparing diabetes risk factors between men and women.

---

## Key Research Findings

- **Gradient Boosting Outperformed All Models:** `GradientBoostingClassifier` achieved the highest test accuracy at **86.69%** (86.65% train), demonstrating strong generalization without overfitting.
- **Logistic Regression as a Strong Baseline:** `LogisticRegression` closely trailed Gradient Boosting with **86.63%** test accuracy (86.45% train), indicating that much of the predictive signal across the 21 health indicators is linearly separable.
- **Overfitting in Random Forest:** `RandomForestClassifier` memorized the training set (**99.48%** train accuracy) but dropped to **85.94%** on the test set—a 13.5-percentage-point generalization gap.
- **BMI Outlier Treatment:** Exploratory analysis revealed a heavy right-skewed tail in `BMI`. Clipping extreme values at an upper bound of **45** stabilized feature distributions prior to standardization and modeling.
- **Severe Class Imbalance Across Health Indicators:** Univariate EDA identified pronounced class imbalances in clinical and access features (`CholCheck`, `Stroke`, `HeartDiseaseorAttack`, `HvyAlcoholConsump`, `AnyHealthcare`, and `NoDocbcCost`), alongside bimodal clustering in `MentHlth` (0, 1, and 30 days) and left-skewed `Age` distributions.
- **Gender-Stratified Explainability (SHAP):** Separate `GradientBoostingClassifier(n_estimators=50)` models trained on male (`Sex == 1`) and female (`Sex == 0`) cohorts, paired with `shap.TreeExplainer`, enable direct comparison of how clinical and lifestyle predictors drive diabetes risk differently across sexes.

---

## Model Performance Comparison

All models were trained on `diabetes_binary_health_indicators_BRFSS2015.csv` (253,680 rows, 21 predictors) using a **70/30 train-test split** (`random_state=42`) and `StandardScaler` normalization:

| Model | Training Accuracy | Testing Accuracy | Generalization Assessment |
| :--- | :---: | :---: | :--- |
| **Gradient Boosting** | 86.65% | **86.69%** | Best overall performance; no overfitting |
| **Logistic Regression** | 86.45% | **86.63%** | Strong, interpretable linear baseline |
| **Random Forest** | 99.48% | **85.94%** | High variance; significant overfitting |
| **K-Nearest Neighbors** | 88.63% | **84.67%** | Lowest test accuracy; moderate overfitting |

---

## Dataset Overview

The notebook inspects three CSV files from the **CDC BRFSS 2015 Diabetes Health Indicators** collection:

| File | Rows | Columns | Target Variable |
| :--- | :---: | :---: | :--- |
| `diabetes_012_health_indicators_BRFSS2015.csv` | 253,680 | 22 | `Diabetes_012` (0 = No, 1 = Prediabetes, 2 = Diabetes) |
| `diabetes_binary_health_indicators_BRFSS2015.csv` | 253,680 | 22 | `Diabetes_binary` (0 = No, 1 = Prediabetes/Diabetes) — *Primary modeling dataset* |
| `diabetes_binary_5050split_health_indicators_BRFSS2015.csv` | 70,692 | 22 | `Diabetes_binary` (50/50 balanced split) |

### Feature Categories (21 Predictors)
- **Clinical & Biometric:** `HighBP`, `HighChol`, `CholCheck`, `BMI`, `Stroke`, `HeartDiseaseorAttack`
- **Lifestyle & Behavioral:** `Smoker`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`
- **Healthcare Access & Health Status:** `AnyHealthcare`, `NoDocbcCost`, `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk`
- **Demographics & Socioeconomics:** `Sex`, `Age`, `Education`, `Income`

---

## Methodology & Workflow

1. **Data Ingestion & Quality Audit:** Loaded BRFSS 2015 datasets in Google Colab, verified shapes and schemas, and audited duplicate records across combined datasets (25,534 duplicates identified).
2. **Exploratory Data Analysis (EDA):** Plotted feature distributions across all 22 columns using `matplotlib` and `seaborn` to inspect skewness, discrete class balance, and outliers.
3. **Preprocessing:**
   - Capped `BMI` outliers at `45` (`clip(upper=45)`).
   - Split data into 70% training and 30% testing sets.
   - Standardized features using `StandardScaler` fit exclusively on the training set to prevent data leakage.
4. **Modeling & Hyperparameter Tuning:** Benchmarked four classifiers (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`, `KNeighborsClassifier`) and evaluated `n_estimators` across `[25, 50, 75, 100, 125, 150, 175, 200]` using heatmap visualizations.
5. **Model Explainability & Subgroup Analysis:** Applied `shap.TreeExplainer` to `GradientBoostingClassifier(n_estimators=50)` for global feature importance and replicated the pipeline independently for men (`Sex == 1`) and women (`Sex == 0`).

---

## Tech Stack

- **Environment:** Google Colab / Jupyter Notebook
- **Language:** Python 3
- **Data Processing:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn`
- **Explainability:** `shap`
- **Visualization:** `matplotlib`, `seaborn`

---

## Getting Started

### Run in Google Colab (Recommended)
Click the **Open In Colab** badge at the top of this README to launch `Diabities.ipynb` directly in your browser.

### Run Locally
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/sravanikandula08-ui/diabetes-analytics.git](https://github.com/sravanikandula08-ui/diabetes-analytics.git)
   cd diabetes-analytics
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn shap jupyter
   ```
3. **Update the CSV file paths** in `Diabities.ipynb` to match your local BRFSS 2015 directory, then launch Jupyter:
   ```bash
   jupyter notebook Diabities.ipynb
   ```
