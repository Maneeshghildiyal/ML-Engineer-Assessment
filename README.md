# ML Engineer Assessment – Customer Churn Prediction

This repository contains an end-to-end Machine Learning pipeline built as part of an ML Engineer practical assessment. The objective is to predict customer churn using structured tabular data, following standard ML engineering practices.

---

## 📌 Project Overview

The project implements a complete ML workflow including:
- Data validation
- Data preprocessing
- Feature engineering
- Model training and selection
- Model evaluation

The pipeline is modular, reproducible, and designed to reflect real-world ML engineering standards.

---

## 📂 Project Structure

```text
ml-engineer-assessment/
│
├── data/
│   ├── raw/
│   │   └── data.csv
│   └── processed/
│       ├── train.csv
│       ├── test.csv
│       ├── train_fe.csv
│       └── test_fe.csv
│
├── models/
│   └── best_model.pkl
│
├── src/
│   ├── data_validation.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
│
├── requirements.txt
├── README.md
└── .gitignore

---

## ✅ Task-wise Implementation

### **Task 1: Data Validation**
- Implemented in `src/data_validation.py`
- Checks dataset shape, missing values, duplicate rows, and target column presence.

### **Task 2: Data Preprocessing**
- Implemented in `src/preprocessing.py`
- Handles encoding, scaling, train-test split, and saves processed datasets.

### **Task 3: Feature Engineering & Model Training**
- Feature engineering implemented in `src/feature_engineering.py`
- Models trained in `src/train.py`
- Logistic Regression and Random Forest are trained using Stratified Cross-Validation.
- Class imbalance is handled using `class_weight='balanced'`.
- Best model is selected based on F1-score and saved to `models/best_model.pkl`.

### **Task 4: Model Evaluation**
- Implemented in `src/evaluate.py`
- Evaluates the trained model on test data using:
  - F1-score
  - Precision & Recall
  - Classification Report
  - Confusion Matrix

---

## 📊 Model Performance (Summary)

- Evaluation metric: **F1-score** (chosen due to class imbalance)
- Confusion matrix and classification report highlight trade-offs between precision and recall.
- The model prioritizes churn detection while acknowledging dataset imbalance.

---

## 🚀 How to Run the Project

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt

2️⃣ Run the pipeline
python src/data_validation.py
python src/preprocessing.py
python src/feature_engineering.py
python src/train.py
python src/evaluate.py

