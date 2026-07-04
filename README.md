# 🔍 Credit Card Fraud Detection


An end-to-end machine learning project that detects fraudulent credit card transactions using Random Forest, XGBoost, and Logistic Regression models, deployed as an interactive web application.

---

## 📋 Project Overview

| Aspect | Details |
|--------|---------|
| **Dataset** | 284,807 European credit card transactions (Sept 2013) |
| **Fraud Rate** | Only 0.17% (492 out of 284,807) — extreme class imbalance |
| **Features** | 28 PCA-transformed features (V1–V28) + Amount + Time |
| **Models** | Random Forest, XGBoost, Logistic Regression |
| **Deployment** | Static website with in-browser ML inference (GitHub Pages) |

## 🎯 Key Requirements Addressed

- ✅ **EDA** — Explored imbalanced dataset with detailed visualizations
- ✅ **Class Imbalance** — Applied SMOTE oversampling + Random Undersampling comparison
- ✅ **Model Training** — Random Forest & XGBoost with hyperparameter tuning
- ✅ **Evaluation** — Precision, Recall, F1, ROC-AUC, PR-AUC curves
- ✅ **Business Thresholds** — Precision vs Recall tradeoff analysis with recommendations
- ✅ **Deployment** — Interactive web prediction interface

## 📁 Project Structure

```
CreditCardFraudDetection/
├── notebooks/
│   └── fraud_detection.ipynb    # Complete ML pipeline notebook
├── models/
│   ├── fraud_model.joblib       # Best model (Python)
│   ├── web_model.json           # Lightweight model (browser)
│   ├── model_metadata.json      # Training metadata
│   ├── example_transactions.json # Demo data
│   ├── scaler_amount.joblib     # Amount scaler
│   ├── scaler_time.joblib       # Time scaler
│   └── *.png                    # Visualization plots
├── website/
│   ├── index.html               # Prediction web interface
│   ├── style.css                # Premium dark UI styles
│   ├── app.js                   # Client-side ML inference
│   ├── web_model.json           # Model weights (copied)
│   └── example_transactions.json # Examples (copied)
└── README.md
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install jupyter pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn joblib
```

### Run the Notebook
```bash
cd notebooks
jupyter notebook fraud_detection.ipynb
```

### Run the Website Locally
Simply open `website/index.html` in any browser — no server needed!

## 📊 Results

| Metric | Random Forest | XGBoost |
|--------|:------------:|:-------:|
| ROC-AUC | ~0.97+ | ~0.98+ |
| Precision (Fraud) | High | High |
| Recall (Fraud) | High | High |

## 🌐 Live Demo

Visit the [GitHub Pages deployment](https://priyanshuu001.github.io/credit-card-fraud-detection-using-XGBoost/) to try the model in your browser!

## 🏦 Business Decision Thresholds

| Scenario | Threshold | Use Case |
|----------|:---------:|----------|
| **High Recall** | 0.1 | Banks — catch maximum fraud |
| **Balanced (F1)** | Optimal | Payment apps — best balance |
| **High Precision** | 0.8+ | E-commerce — minimize false alarms |
