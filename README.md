# 🫀 Heart Disease Prediction using Machine Learning

This repository contains an end-to-end Machine Learning project designed to predict the presence of heart disease based on patients' clinical parameter profiles. Built with Python, Scikit-Learn, and Google Colab, the project covers Exploratory Data Analysis (EDA), feature scaling, model selection, and performance evaluation.

---

## 📌 Project Overview

Heart disease remains one of the leading causes of death worldwide. Early detection can lead to early intervention and save lives. The goal of this project is to build a classification pipeline that analyzes clinical measurements—such as blood pressure, cholesterol, resting electrocardiographic results, and chest pain type—to predict whether a patient has heart disease (`target = 1`) or not (`target = 0`).

---

## 📊 Dataset Profile

* **Total Samples:** 1,025 entries
* **Features:** 13 clinical attributes + 1 binary target
* **Missing Values:** 0 null values across all columns
* **Target Distribution:**
  * `1` (Heart Disease): 526 cases (~51.3%)
  * `0` (No Heart Disease): 499 cases (~48.7%)

### Feature Description
| Feature | Description |
| :--- | :--- |
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg on admission) |
| `chol` | Serum cholesterol in mg/dl |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true, 0 = false) |
| `restecg` | Resting electrocardiographic results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes, 0 = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Peak exercise ST segment slope (0–2) |
| `ca` | Number of major vessels (0–4) colored by flourosopy |
| `thal` | Thalassemia type (0–3) |
| `target` | Diagnosis of heart disease (1 = disease present, 0 = no disease) |

---

## 🛠️ Project Architecture & Workflow

1. **Data Ingestion & Exploration:** Load and verify dataset integrity, check class balances, and compute summary statistics.
2. **Exploratory Data Analysis (EDA):** Generate feature correlation heatmaps and distribution visualizers.
3. **Data Preprocessing & Scaling:** Split dataset into train (80%) and test (20%) stratified splits, followed by `StandardScaler` normalization.
4. **Model Training:** Train ensemble decision-tree classifiers (Random Forest).
5. **Model Evaluation:** Measure performance using Accuracy Score, Confusion Matrix, Precision, Recall, and F1-score.
6. **Feature Importance:** Extract and visualize the top clinical indicators contributing to model decisions.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed along with the following packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
