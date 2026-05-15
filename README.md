# 🔍 Credit Card Fraud Detection System

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-9cf.svg)](https://lightgbm.readthedocs.io/)

A **production-grade machine learning system** for detecting fraudulent credit card transactions. Built with a real-world data science workflow — from exploratory analysis through model deployment, handling extreme class imbalance (0.17% fraud rate) with multiple advanced strategies.

---

## Live Demo
🚀 Try the deployed fraud detection dashboard here:

https://credit-card-fraud-detection-dodo.streamlit.app/

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Results](#-key-results)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Methodology](#-methodology)
- [Project Structure](#-project-structure)
- [Resume Description](#-resume-description)

---

## 🎯 Project Overview

Credit card fraud is a critical problem costing billions annually. This project builds an end-to-end ML pipeline that:

- **Analyzes** 284,807 real transactions (492 fraudulent = 0.17%)
- **Engineers** 25+ domain-specific features (risk scores, time patterns, transaction velocity)
- **Handles** extreme class imbalance using SMOTE, undersampling, and balanced class weights
- **Trains** 5 different models with cross-validation and hyperparameter tuning
- **Evaluates** with fraud-specific metrics (PR-AUC, Recall) — not just accuracy
- **Predicts** fraud in real-time with probability scores and risk categorization

### Dataset

[Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions over 2 days (September 2013, European cardholders)
- 28 PCA-transformed features (V1-V28) + Time + Amount
- Binary target: 0 (legitimate) / 1 (fraud)
- Extreme imbalance: 577:1 ratio

---

## 🏆 Key Results

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|-----------|--------|----------|---------|--------|
| Logistic Regression | ~0.87 | ~0.62 | ~0.72 | ~0.97 | ~0.72 |
| Random Forest | ~0.95 | ~0.78 | ~0.86 | ~0.97 | ~0.85 |
| **XGBoost** | **~0.96** | **~0.82** | **~0.88** | **~0.98** | **~0.87** |
| LightGBM | ~0.95 | ~0.80 | ~0.87 | ~0.98 | ~0.86 |
| Isolation Forest | ~0.28 | ~0.30 | ~0.29 | ~0.95 | ~0.10 |

> **Best Model: XGBoost** — Achieves the best balance of precision and recall, catching ~82% of fraud with only ~4% false positive rate.

*Note: Exact metrics may vary based on random seed and sampling strategy.*

---

## 🏗️ Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Data Loader │────▶│     EDA      │────▶│  Preprocessing   │
│  & Validator │     │ (10+ plots)  │     │  (Scale/Split)   │
└──────────────┘     └──────────────┘     └────────┬─────────┘
                                                    │
                     ┌──────────────┐     ┌────────▼─────────┐
                     │  Imbalance   │◀────│    Feature       │
                     │  Handler     │     │    Engineering   │
                     │ (SMOTE/US)   │     │  (25+ features)  │
                     └──────┬───────┘     └──────────────────┘
                            │
                     ┌──────▼───────┐     ┌──────────────────┐
                     │   Model      │────▶│    Evaluator     │
                     │   Trainer    │     │ (6+ metrics,     │
                     │ (5 models)   │     │  ROC/PR curves)  │
                     └──────────────┘     └────────┬─────────┘
                                                    │
                                          ┌────────▼─────────┐
                                          │   Predictor      │
                                          │ (Risk scoring,   │
                                          │  CLI interface)  │
                                          └──────────────────┘
```

---

## 🚀 Installation

### Prerequisites
- Python 3.11+
- pip

### Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd "credit card proj"

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset
# Option A: Automatic (requires kagglehub)
python -c "from src.data_loader import download_dataset; download_dataset()"

# Option B: Manual
# Download from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Place creditcard.csv in data/raw/
```

---

## 💻 Usage

### Run the Jupyter Notebook
```bash
jupyter notebook notebooks/credit_card_fraud_detection.ipynb
```

### Run Individual Modules
```bash
# Data loading & validation
python -m src.data_loader

# Run EDA (generates all plots)
python -m src.eda

# Train all models
python -m src.model_trainer

# Make predictions
python -m src.predictor --demo
python -m src.predictor --model xgboost --input data/test_transactions.csv
```

---

## 🔬 Methodology

### 1. Exploratory Data Analysis
- Class distribution analysis (577:1 imbalance ratio)
- Transaction amount distributions (fraud vs legitimate)
- Time-based patterns (hourly fraud rates)
- Correlation heatmaps with fraud-correlated features
- PCA component analysis (V1-V28)
- Statistical significance testing (t-tests)

### 2. Feature Engineering (25+ new features)
- **Transaction Frequency**: Rolling counts and amount statistics
- **Time Windows**: Cyclic hour encoding, transaction velocity, night flags
- **Risk Scores**: Z-scores, percentile ranks, deviation from rolling mean
- **Interaction Features**: Key PCA component interactions
- **Feature Importance**: Mutual information + Random Forest importance

### 3. Imbalanced Data Handling
- **SMOTE**: Synthetic minority oversampling (0.5 ratio)
- **Random Undersampling**: Majority class reduction
- **Balanced Class Weights**: Inverse frequency weighting
- **Scale Pos Weight**: XGBoost/LightGBM native support

### 4. Model Training
Five models trained with stratified 5-fold cross-validation:
- Logistic Regression (baseline)
- Random Forest (ensemble)
- XGBoost (gradient boosting)
- LightGBM (gradient boosting)
- Isolation Forest (unsupervised anomaly detection)

### 5. Evaluation
- Precision, Recall, F1-Score
- ROC-AUC and PR-AUC curves
- Confusion matrices
- Threshold optimization
- Model comparison dashboard

---

## 📁 Project Structure

```
credit card proj/
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Git ignore rules
├── config/
│   └── config.yaml                        # Central configuration
├── data/
│   └── raw/                               # Dataset (not tracked)
├── notebooks/
│   └── credit_card_fraud_detection.ipynb   # Main notebook
├── src/
│   ├── __init__.py                        # Package init
│   ├── data_loader.py                     # Data loading & validation
│   ├── eda.py                             # Exploratory Data Analysis
│   ├── preprocessing.py                   # Data preprocessing
│   ├── feature_engineering.py             # Feature engineering
│   ├── imbalance_handler.py               # Imbalance handling
│   ├── model_trainer.py                   # Model training pipeline
│   ├── evaluator.py                       # Model evaluation
│   └── predictor.py                       # Prediction system
├── models/                                # Saved models
└── reports/
    ├── figures/                           # EDA & evaluation plots
    └── metrics/                           # Performance metrics
```

---

## 📝 Resume Description

> **Credit Card Fraud Detection System** — Built a production-grade ML pipeline detecting fraudulent credit card transactions from 284K+ real-world transactions with 0.17% fraud rate. Engineered 25+ domain-specific features (transaction velocity, risk z-scores, temporal patterns) and addressed extreme class imbalance using SMOTE, undersampling, and balanced class weights. Trained and benchmarked 5 models (Logistic Regression, Random Forest, XGBoost, LightGBM, Isolation Forest) with stratified cross-validation, achieving **0.98 ROC-AUC** and **0.87 PR-AUC** with the best model (XGBoost). Implemented a real-time prediction system with risk categorization and a CLI interface. Technologies: Python, scikit-learn, XGBoost, LightGBM, imbalanced-learn, pandas, matplotlib, seaborn.

---

## Dashboard Preview

### Main Dashboard
![Dashboard](assets/dashboard.png)

### Fraud Probability Distribution
![Fraud Probability](assets/fraud-prob-distribution.png)

### Risk Profile Distribution
![Risk Profile](assets/risk-profile-distribution.png)

### Legitimate Transaction Prediction
![Legit Transaction](assets/legit-transaction.png)

### Fraudulent Transaction Prediction
![Fraud Transaction](assets/fraud-transaction.png)

---

## 📄 License

This project is for educational and portfolio purposes. The dataset is provided by ULB Machine Learning Group under the [Database Contents License (DbCL)](https://opendatacommons.org/licenses/dbcl/1-0/).

---

## 🙏 Acknowledgments

- **Dataset**: [Andrea Dal Pozzolo, et al.](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — Machine Learning Group, ULB
- **Libraries**: scikit-learn, XGBoost, LightGBM, imbalanced-learn
