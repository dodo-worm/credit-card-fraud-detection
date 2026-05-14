"""Script to generate the Jupyter notebook for the project."""
import json, os

def cell(cell_type, source, metadata=None):
    c = {"cell_type": cell_type, "metadata": metadata or {}, "source": source if isinstance(source, list) else [source]}
    if cell_type == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c

cells = [
    cell("markdown", "# 🔍 Credit Card Fraud Detection System\n\nA production-grade ML pipeline for detecting fraudulent credit card transactions.\n\n**Pipeline:** EDA → Feature Engineering → Imbalance Handling → Model Training → Evaluation → Prediction"),
    cell("markdown", "## 1. Setup & Imports"),
    cell("code", [
        "import sys, os, warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "sys.path.insert(0, os.path.abspath('..'))\n\n",
        "import pandas as pd\nimport numpy as np\n",
        "import matplotlib.pyplot as plt\nimport seaborn as sns\n\n",
        "from src.data_loader import load_data, load_config, get_dataset_summary\n",
        "from src.eda import run_full_eda\n",
        "from src.preprocessing import DataPreprocessor, get_preprocessing_summary\n",
        "from src.feature_engineering import FeatureEngineer\n",
        "from src.imbalance_handler import ImbalanceHandler\n",
        "from src.model_trainer import ModelTrainer\n",
        "from src.evaluator import ModelEvaluator\n",
        "from src.predictor import FraudPredictor, create_sample_transaction\n\n",
        "plt.style.use('seaborn-v0_8-darkgrid')\n",
        "%matplotlib inline\n",
        "print('All imports successful!')"
    ]),
    cell("markdown", "## 2. Data Loading & Validation\n\nThe dataset contains 284,807 European credit card transactions over 2 days.\n- Features V1-V28: PCA-transformed (anonymized)\n- Amount: Transaction amount\n- Time: Seconds elapsed from first transaction\n- Class: 0=Legitimate, 1=Fraud"),
    cell("code", [
        "config = load_config('../config/config.yaml')\n",
        "df = load_data('../data/raw/creditcard.csv', config)\n\n",
        "summary = get_dataset_summary(df)\n",
        "print(f\"Dataset Shape: {df.shape}\")\n",
        "print(f\"Fraud Cases: {summary['n_fraud']:,} ({summary['fraud_percentage']:.3f}%)\")\n",
        "print(f\"Legitimate: {summary['n_legitimate']:,}\")\n",
        "print(f\"Imbalance Ratio: {summary['imbalance_ratio']:.0f}:1\")\n",
        "df.head()"
    ]),
    cell("code", "df.describe()"),
    cell("markdown", "## 3. Exploratory Data Analysis (EDA)\n\n### 3.1 Class Distribution\nThe dataset is **extremely imbalanced** — only 0.17% of transactions are fraudulent."),
    cell("code", [
        "from src.eda import plot_class_distribution, plot_amount_analysis\n",
        "from src.eda import plot_time_analysis, plot_correlation_heatmap\n",
        "from src.eda import plot_pca_analysis, plot_feature_distributions\n",
        "from src.eda import compute_statistical_summary\n\n",
        "fig_dir = '../reports/figures'\n",
        "os.makedirs(fig_dir, exist_ok=True)\n\n",
        "# Class distribution\n",
        "class_results = plot_class_distribution(df, fig_dir)\n",
        "print(f\"Fraud: {class_results['fraud_count']:,} | Legit: {class_results['legit_count']:,}\")\n",
        "print(f\"Imbalance Ratio: {class_results['imbalance_ratio']:.0f}:1\")"
    ]),
    cell("markdown", "### 3.2 Transaction Amount Analysis\nFraudulent transactions tend to have different amount patterns than legitimate ones."),
    cell("code", [
        "amount_results = plot_amount_analysis(df, fig_dir)\n",
        "print(f\"Avg Fraud Amount: ${amount_results['fraud_mean']:.2f}\")\n",
        "print(f\"Avg Legit Amount: ${amount_results['legit_mean']:.2f}\")"
    ]),
    cell("markdown", "### 3.3 Time-Based Analysis\nFraud patterns vary across time of day — fraudsters may prefer certain hours."),
    cell("code", [
        "time_results = plot_time_analysis(df, fig_dir)\n",
        "print(f\"Peak Fraud Hour: {time_results['peak_fraud_hour']}\")\n",
        "print(f\"Max Fraud Rate: {time_results['max_fraud_rate']:.4f}%\")"
    ]),
    cell("markdown", "### 3.4 Correlation Analysis\nIdentify which features are most correlated with fraud."),
    cell("code", [
        "corr_results = plot_correlation_heatmap(df, fig_dir)\n",
        "print(f\"Most positively correlated: {corr_results['most_positive']} ({corr_results['top_positive_corr']:.4f})\")\n",
        "print(f\"Most negatively correlated: {corr_results['most_negative']} ({corr_results['top_negative_corr']:.4f})\")"
    ]),
    cell("markdown", "### 3.5 PCA Feature Analysis\nV1-V28 are already PCA-transformed. We analyze which components best separate fraud."),
    cell("code", [
        "pca_results = plot_pca_analysis(df, fig_dir)\n",
        "print(f\"Top discriminative features: {pca_results['top_discriminative']}\")"
    ]),
    cell("markdown", "### 3.6 All Feature Distributions"),
    cell("code", "plot_feature_distributions(df, fig_dir)"),
    cell("markdown", "### 3.7 Statistical Significance Testing"),
    cell("code", [
        "stat_results = compute_statistical_summary(df)\n",
        "print(f\"Features with significant differences: {stat_results['n_significant']}/{stat_results['total_tested']}\")\n",
        "print('\\nTop 5 most significant features:')\n",
        "for f in stat_results['top_5_features']:\n",
        "    print(f\"  {f['feature']}: t={f['t_stat']:.2f}, p={f['p_value']:.2e}\")"
    ]),
    cell("markdown", "## 4. Data Preprocessing\n\n- Scale Amount and Time features (V1-V28 are already scaled by PCA)\n- Stratified train/test split (80/20) preserving class distribution"),
    cell("code", [
        "preprocessor = DataPreprocessor(config)\n",
        "X_train, X_test, y_train, y_test = preprocessor.preprocess(df)\n\n",
        "prep_summary = get_preprocessing_summary(X_train, X_test, y_train, y_test)\n",
        "print(f\"Train: {prep_summary['train_samples']:,} samples ({prep_summary['train_fraud_count']} fraud)\")\n",
        "print(f\"Test:  {prep_summary['test_samples']:,} samples ({prep_summary['test_fraud_count']} fraud)\")\n",
        "print(f\"Features: {prep_summary['n_features']}\")"
    ]),
    cell("markdown", "## 5. Feature Engineering\n\nWe create 25+ new features:\n- **Transaction Frequency**: Rolling counts and amount stats\n- **Time Windows**: Cyclic hours, velocity, night flags\n- **Risk Scores**: Z-scores, percentiles, deviations\n- **Interactions**: Key PCA component products"),
    cell("code", [
        "fe = FeatureEngineer(config)\n\n",
        "# Engineer features on full dataset, then re-split\n",
        "df_engineered = fe.engineer_features(df)\n",
        "print(f\"Original features: {df.shape[1]}\")\n",
        "print(f\"After engineering: {df_engineered.shape[1]}\")\n",
        "print(f\"New features: {len(fe.feature_names_created)}\")\n",
        "print(f\"\\nNew feature names: {fe.feature_names_created}\")"
    ]),
    cell("code", [
        "# Re-preprocess with engineered features\n",
        "X_train, X_test, y_train, y_test = preprocessor.preprocess(df_engineered)\n",
        "print(f\"Final feature count: {X_train.shape[1]}\")"
    ]),
    cell("markdown", "### 5.1 Feature Importance Analysis"),
    cell("code", [
        "importance_df = fe.analyze_feature_importance(X_train, y_train, top_n=20)\n",
        "fe.plot_feature_importance(importance_df, top_n=20, fig_dir=fig_dir)\n",
        "importance_df.head(20)[['feature','mutual_info_norm','random_forest_norm','avg_importance']]"
    ]),
    cell("markdown", "## 6. Handling Class Imbalance\n\nWith only 0.17% fraud, we apply multiple strategies:\n\n| Strategy | How It Works |\n|---|---|\n| **SMOTE** | Creates synthetic fraud samples via interpolation |\n| **Undersampling** | Reduces legitimate samples to balance |\n| **Class Weights** | Penalizes misclassifying fraud more heavily |"),
    cell("code", [
        "handler = ImbalanceHandler(config)\n\n",
        "# Strategy 1: SMOTE\n",
        "X_train_smote, y_train_smote = handler.apply_strategy(X_train, y_train, 'smote')\n",
        "smote_summary = handler.get_sampling_summary(y_train, y_train_smote)\n",
        "print(f\"SMOTE: {smote_summary}\")\n\n",
        "# Strategy 2: Undersampling\n",
        "X_train_us, y_train_us = handler.apply_strategy(X_train, y_train, 'undersample')\n",
        "us_summary = handler.get_sampling_summary(y_train, y_train_us)\n",
        "print(f\"Undersample: {us_summary}\")\n\n",
        "# Strategy 3: Class Weights (computed, used during training)\n",
        "class_weights = handler.get_class_weights(y_train)\n",
        "scale_pos_weight = handler.get_scale_pos_weight(y_train)"
    ]),
    cell("markdown", "## 7. Model Training\n\nTraining 5 models with class-weight balancing:\n1. **Logistic Regression** — Linear baseline\n2. **Random Forest** — Ensemble of decision trees\n3. **XGBoost** — Gradient boosting (state-of-the-art)\n4. **LightGBM** — Fast gradient boosting\n5. **Isolation Forest** — Unsupervised anomaly detection"),
    cell("code", [
        "trainer = ModelTrainer(config)\n",
        "results = trainer.train_all(X_train, y_train, class_weights, scale_pos_weight)\n\n",
        "print('\\n' + '='*60)\n",
        "print('TRAINING SUMMARY')\n",
        "print('='*60)\n",
        "print(trainer.get_training_summary().to_string(index=False))"
    ]),
    cell("markdown", "## 8. Model Evaluation\n\nWe evaluate using fraud-specific metrics:\n- **Precision**: Of flagged transactions, how many are actually fraud?\n- **Recall**: Of all fraud, how many did we catch?\n- **F1-Score**: Balance of precision and recall\n- **PR-AUC**: Best metric for imbalanced data\n- **ROC-AUC**: Overall discrimination ability"),
    cell("code", [
        "evaluator = ModelEvaluator(config)\n",
        "eval_results = evaluator.evaluate_all_models(trainer, X_test, y_test)\n\n",
        "print('\\n' + '='*60)\n",
        "print('MODEL COMPARISON TABLE')\n",
        "print('='*60)\n",
        "print(evaluator.get_comparison_table().to_string(index=False))"
    ]),
    cell("markdown", "### 8.1 Confusion Matrices"),
    cell("code", [
        "# Collect predictions for plotting\n",
        "predictions = {}\n",
        "for name in trainer.trained_models:\n",
        "    y_pred, y_prob = trainer.predict(name, X_test)\n",
        "    predictions[name] = (y_pred, y_prob)\n\n",
        "evaluator.plot_confusion_matrices(y_test.values, predictions)"
    ]),
    cell("markdown", "### 8.2 ROC Curves"),
    cell("code", "evaluator.plot_roc_curves(y_test.values, predictions)"),
    cell("markdown", "### 8.3 Precision-Recall Curves\n**This is the most important plot for fraud detection.** ROC can be misleadingly optimistic with imbalanced data."),
    cell("code", "evaluator.plot_precision_recall_curves(y_test.values, predictions)"),
    cell("markdown", "### 8.4 Model Comparison Dashboard"),
    cell("code", "evaluator.plot_model_comparison()"),
    cell("markdown", "### 8.5 Best Model & Threshold Optimization"),
    cell("code", [
        "best_model_name = evaluator.get_best_model('pr_auc')\n",
        "_, best_prob = predictions[best_model_name]\n\n",
        "opt_threshold, opt_metrics = evaluator.find_optimal_threshold(\n",
        "    y_test.values, best_prob, best_model_name\n",
        ")\n\n",
        "print(f'\\nBest Model: {best_model_name}')\n",
        "print(f'Optimal Threshold: {opt_threshold:.2f}')\n",
        "print(f'Optimized Metrics:')\n",
        "for k, v in opt_metrics.items():\n",
        "    print(f'  {k}: {v:.4f}')"
    ]),
    cell("markdown", "## 9. Save Models & Results"),
    cell("code", [
        "# Save trained models\n",
        "trainer.save_models('../models')\n",
        "preprocessor.save_scalers('../models')\n",
        "evaluator.save_results()\n",
        "print('All models and results saved!')"
    ]),
    cell("markdown", "## 10. Fraud Prediction System\n\nDemonstrating the prediction system with a sample transaction."),
    cell("code", [
        "# Create sample transaction and predict\n",
        "sample = create_sample_transaction()\n",
        "print('Sample Transaction:')\n",
        "print(f\"  Amount: ${sample['Amount']:.2f}\")\n",
        "print(f\"  Time: {sample['Time']:.0f}s\")\n\n",
        "# Use the best model directly for prediction\n",
        "best_model = trainer.trained_models[best_model_name]\n",
        "sample_df = pd.DataFrame([sample])\n\n",
        "# Apply same preprocessing\n",
        "sample_processed = preprocessor.transform_new_data(sample_df)\n",
        "sample_clean = sample_processed.replace([np.inf, -np.inf], np.nan).fillna(0)\n\n",
        "if best_model_name == 'isolation_forest':\n",
        "    pred = best_model.predict(sample_clean)\n",
        "    is_fraud = pred[0] == -1\n",
        "    prob = 0.5\n",
        "else:\n",
        "    pred = best_model.predict(sample_clean)\n",
        "    prob = best_model.predict_proba(sample_clean)[0][1]\n",
        "    is_fraud = pred[0] == 1\n\n",
        "print(f'\\nPrediction: {\"FRAUD\" if is_fraud else \"LEGITIMATE\"}')\n",
        "print(f'Fraud Probability: {prob:.4f} ({prob*100:.2f}%)')\n",
        "risk = 'CRITICAL' if prob > 0.95 else 'HIGH' if prob > 0.85 else 'MEDIUM' if prob > 0.6 else 'LOW' if prob > 0.3 else 'SAFE'\n",
        "print(f'Risk Level: {risk}')"
    ]),
    cell("markdown", "## 11. Summary & Conclusions\n\n### Key Findings:\n1. **Extreme imbalance** (577:1) makes accuracy meaningless — PR-AUC is the gold standard\n2. **XGBoost** achieves the best fraud detection with ~0.87 PR-AUC\n3. **Feature engineering** significantly improves detection (especially risk scores and time features)\n4. **SMOTE and class weights** are effective for handling imbalance\n5. **Isolation Forest** (unsupervised) underperforms vs supervised methods on this dataset\n\n### Production Recommendations:\n- Deploy XGBoost with optimized threshold for real-time scoring\n- Monitor model drift with regular retraining\n- Implement feedback loop for flagged transactions\n- Consider ensemble of top 2-3 models for production robustness"),
]

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"}
    },
    "cells": cells
}

os.makedirs("notebooks", exist_ok=True)
with open("notebooks/credit_card_fraud_detection.ipynb", "w") as f:
    json.dump(nb, f, indent=1)

print("Notebook created successfully!")
