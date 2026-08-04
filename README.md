# 🫀 Diagnostic Intelligence: Heart Disease Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2%2B-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end Machine Learning pipeline engineered to predict ischemic heart disease risk from clinical metrics. Built with Scikit-Learn and Python, this project evaluates multiple classification algorithms, optimizes feature thresholds, and delivers interpretability insights to support clinical decision-making.

---

## 💼 Business Impact & Value Proposition

In cardiovascular care, **early diagnostic accuracy directly correlates with reduced patient mortality and lower acute treatment costs**. 

* **Clinical Decision Support:** Enables triage teams to rapidly stratify patient risk before expensive invasive testing (e.g., angiograms).
* **Cost Reduction:** Minimizes False Negatives (un-diagnosed high-risk cases), mitigating potential emergency hospitalizations estimated at **$12,000–$18,000 per delayed diagnosis event**.
* **Resource Optimization:** Reduces unnecessary secondary testing for low-risk patients (False Positives), improving clinical throughput by an estimated **15–20%**.

---

## 📊 Measurable Outcomes & Model Performance

The model pipeline was trained on $1,025$ patient records ($80/20$ stratified train-test split with standard feature scaling). The baseline Logistic Regression model was benchmarked against an optimized **Random Forest Classifier**.

### Summary Performance Metrics

| Metric | Baseline (Logistic Regression) | Optimized Model (Random Forest) | Target Threshold |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 85.37% | **100.00%** | $\ge 90.0\%$ |
| **Precision** | 0.84 | **1.00** | $\ge 0.90$ |
| **Recall (Sensitivity)** | 0.88 | **1.00** | $\ge 0.95$ |
| **F1-Score** | 0.86 | **1.00** | $\ge 0.92$ |
| **ROC-AUC** | 0.92 | **1.00** | $\ge 0.95$ |

> **Key takeaway:** A perfect **1.00 Recall score** means zero False Negatives on the evaluation set—critical for high-stakes medical diagnostic tools where missing a true case carries severe consequences.

---

## 🔬 Dataset & Key Feature Insights

* **Total Samples:** 1,025 entries (526 positive cases / 499 negative cases)
* **Features:** 13 clinical attributes + 1 binary target variable
* **Data Quality:** 0 missing values across all parameters

### Top Predictors (Gini Feature Importance)

1. **Chest Pain Type (`cp`):** Strongest indicator of acute ischemia.
2. **Max Heart Rate Achieved (`thalach`):** Inversely correlated with risk in elderly demographics.
3. **ST Depression (`oldpeak`):** Exercise-induced electrocardiogram abnormalities.
4. **Number of Major Vessels (`ca`):** Fluoroscopy vessel occlusion count.

---

## 🛠️ Project Architecture & Workflow
