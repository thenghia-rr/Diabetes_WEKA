# Big Data Project: Diabetes Prediction using WEKA

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![WEKA](https://img.shields.io/badge/WEKA-3.8-yellow)
![Status](https://img.shields.io/badge/Status-Completed-success)

## Project Overview
This project is the final assignment for the **Big Data** course at **Ho Chi Minh City University of Industry and Trade (HUIT)**. 

The goal is to build and evaluate Machine Learning models to predict **Diabetes** risk based on health indicators. To simulate a Big Data scenario, we processed and augmented the original dataset from **253,680** to **1,685,468 records**, implementing advanced preprocessing techniques like SMOTE and Noise Injection, and trained models using **WEKA**.


## Dataset Information

### Original Data
* **Source:** [Diabetes Health Indicators Dataset (Kaggle/CDC)](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
* **Size:** 253,680 rows, 22 columns.
* **Target:** `Diabetes_012` (0: Non-diabetic, 1: Pre-diabetic, 2: Diabetic).

### Big Data Simulation (Processed)
To meet the "Big Data" criteria and stress-test the algorithms, we applied **Data Augmentation**:
1.  **Noise Injection:** Added Gaussian noise to continuous variables (BMI, MentalHealth, PhysicalHealth) to create variations.
2.  **SMOTE (Synthetic Minority Over-sampling Technique):** Balanced the dataset to a 50/50 ratio.
3.  **Final Size:** **1,685,468 rows**.
4.  **Target:** Converted to Binary (`0`: No Diabetes, `1`: Diabetes/Pre-diabetes).

---

## Tech Stack & Tools

* **Language:** Python 3.x
* **Libraries:** * `pandas`, `numpy`: Data manipulation.
    * `matplotlib`, `seaborn`: Exploratory Data Analysis (EDA).
    * `scikit-learn`: Feature Scaling (StandardScaler).
    * `imblearn`: SMOTE for balancing data.
    * `liac-arff`: Exporting data to WEKA format.
* **Modeling Tool:** **WEKA 3.8** (CLI & Explorer).

---

## Workflow

1.  **EDA (Exploratory Data Analysis):** Analyzed distributions and correlations (Heatmap). Identified severe class imbalance (84% vs 16%).
2.  **Preprocessing:**
    * Binary classification conversion.
    * Feature Scaling (StandardScaler).
3.  **Data Augmentation:** Increased data volume to ~1.7 million instances.
4.  **Balancing:** Applied SMOTE.
5.  **Format Conversion:** Exported to `.arff` format for WEKA.
6.  **Modeling in WEKA:** Trained 4 classifiers using **10-fold Cross-Validation**.

---

## Model Evaluation (WEKA)

We evaluated 4 algorithms: **NaiveBayes**, **Logistic Regression**, **J48 (Decision Tree)**, and **RandomForest**.

### Comparative Results (on ~1.7M rows)

| Model | Accuracy | AUC (ROC) | Recall (Class "1") | Precision (Class "1") |
| :--- | :---: | :---: | :---: | :---: |
| **NaiveBayes** | 70.94% | 0.792 | 65.90% | 73.30% |
| **Logistic** | 74.70% | 0.822 | 77.20% | 73.50% |
| **J48 (C4.5)** | 87.80% | 0.921 | 85.20% | 89.90% |
| **RandomForest** | **97.34%** | **0.994** | **96.80%** | **97.90%** |

> **Key Insight:** **Recall** is the most critical metric in medical diagnosis (to avoid False Negatives). RandomForest achieved an outstanding **96.8% Recall**, missing only ~3% of actual cases.

---
