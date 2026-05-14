"""
Fraud Prediction System
========================
Production-ready prediction interface for detecting fraudulent transactions.

Features:
- Single transaction and batch prediction
- Fraud probability scoring
- Risk level categorization (Low/Medium/High/Critical)
- CLI interface for quick predictions
"""

import os
import logging
import numpy as np
import pandas as pd
import joblib
import yaml
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class FraudPredictor:
    """
    Production fraud prediction system.
    
    Loads a trained model and preprocessor to make real-time
    fraud predictions on new transactions.
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.pred_config = self.config.get('prediction', {})
        self.model_dir = self.pred_config.get('model_dir', 'models')
        self.risk_thresholds = self.pred_config.get('risk_thresholds', {
            'low': 0.3, 'medium': 0.6, 'high': 0.85, 'critical': 0.95
        })
        
        self.model = None
        self.model_name = None
        self.scalers = {}
    
    def load_model(self, model_name: Optional[str] = None) -> None:
        """Load a trained model from disk."""
        if model_name is None:
            model_name = self.pred_config.get('default_model', 'xgboost')
        
        filepath = os.path.join(self.model_dir, f'{model_name}.joblib')
        if not os.path.exists(filepath):
            available = [f.replace('.joblib', '') for f in os.listdir(self.model_dir) 
                        if f.endswith('.joblib') and not f.startswith('scaler_')]
            raise FileNotFoundError(
                f"Model '{model_name}' not found at {filepath}. "
                f"Available models: {available}"
            )
        
        self.model = joblib.load(filepath)
        self.model_name = model_name
        
        # Load scalers
        for feature in ['Amount', 'Time']:
            scaler_path = os.path.join(self.model_dir, f'scaler_{feature}.joblib')
            if os.path.exists(scaler_path):
                self.scalers[feature] = joblib.load(scaler_path)
        
        logger.info(f"Loaded model: {model_name}")
    
    def predict_single(self, transaction: Dict) -> Dict:
        """
        Predict fraud probability for a single transaction.
        
        Args:
            transaction: Dictionary with transaction features
                         (V1-V28, Amount, Time)
        
        Returns:
            Dictionary with prediction, probability, and risk level
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        df = pd.DataFrame([transaction])
        return self.predict_batch(df).iloc[0].to_dict()
    
    def predict_batch(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """
        Predict fraud probability for a batch of transactions.
        
        Args:
            transactions: DataFrame with transaction features
        
        Returns:
            DataFrame with original data plus predictions
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Call load_model() first.")
        
        df = transactions.copy()
        
        # Apply scaling if scalers are loaded
        for feature, scaler in self.scalers.items():
            if feature in df.columns:
                df[f'scaled_{feature}'] = scaler.transform(df[[feature]])
                df = df.drop(columns=[feature])
        
        # Handle missing/inf values
        X = df.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Remove target column if present
        if 'Class' in X.columns:
            X = X.drop(columns=['Class'])
        
        # Generate predictions
        if self.model_name == 'isolation_forest':
            raw_preds = self.model.predict(X)
            predictions = np.where(raw_preds == -1, 1, 0)
            scores = self.model.decision_function(X)
            probabilities = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        else:
            predictions = self.model.predict(X)
            probabilities = self.model.predict_proba(X)[:, 1]
        
        # Build results
        results = transactions.copy()
        results['prediction'] = predictions
        results['fraud_probability'] = probabilities
        results['risk_level'] = [self._get_risk_level(p) for p in probabilities]
        results['is_fraud'] = predictions.astype(bool)
        
        return results
    
    def _get_risk_level(self, probability: float) -> str:
        """Categorize fraud probability into risk levels."""
        if probability >= self.risk_thresholds.get('critical', 0.95):
            return 'CRITICAL'
        elif probability >= self.risk_thresholds.get('high', 0.85):
            return 'HIGH'
        elif probability >= self.risk_thresholds.get('medium', 0.6):
            return 'MEDIUM'
        elif probability >= self.risk_thresholds.get('low', 0.3):
            return 'LOW'
        else:
            return 'SAFE'
    
    def format_prediction_report(self, result: Dict) -> str:
        """Format a single prediction as a readable report."""
        risk = result.get('risk_level', 'UNKNOWN')
        prob = result.get('fraud_probability', 0)
        is_fraud = result.get('is_fraud', False)
        
        risk_emoji = {
            'SAFE': '✅', 'LOW': '🟡', 'MEDIUM': '🟠',
            'HIGH': '🔴', 'CRITICAL': '🚨'
        }
        
        report = [
            "=" * 50,
            "  FRAUD DETECTION REPORT",
            "=" * 50,
            f"  Model Used:        {self.model_name}",
            f"  Prediction:        {'🚨 FRAUD' if is_fraud else '✅ LEGITIMATE'}",
            f"  Fraud Probability: {prob:.4f} ({prob*100:.2f}%)",
            f"  Risk Level:        {risk_emoji.get(risk, '❓')} {risk}",
            "",
            f"  Amount:            ${result.get('Amount', 'N/A')}",
            "=" * 50,
        ]
        
        return "\n".join(report)


def create_sample_transaction() -> Dict:
    """Create a sample transaction for testing."""
    np.random.seed(42)
    transaction = {'Time': 80000.0, 'Amount': 149.62}
    for i in range(1, 29):
        transaction[f'V{i}'] = np.random.randn()
    return transaction


# ============================================================
# CLI Interface
# ============================================================
def main():
    """Command-line interface for fraud prediction."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Credit Card Fraud Prediction System')
    parser.add_argument('--model', type=str, default=None,
                       help='Model to use for prediction')
    parser.add_argument('--input', type=str, default=None,
                       help='Path to CSV file with transactions')
    parser.add_argument('--demo', action='store_true',
                       help='Run demo with sample transaction')
    args = parser.parse_args()
    
    predictor = FraudPredictor()
    
    model_name = args.model
    predictor.load_model(model_name)
    
    if args.demo:
        print("\nRunning demo prediction with sample transaction...\n")
        sample = create_sample_transaction()
        result = predictor.predict_single(sample)
        print(predictor.format_prediction_report(result))
    
    elif args.input:
        print(f"\nProcessing transactions from: {args.input}\n")
        df = pd.read_csv(args.input)
        results = predictor.predict_batch(df)
        
        fraud_count = results['is_fraud'].sum()
        print(f"Total transactions: {len(results)}")
        print(f"Flagged as fraud:   {fraud_count}")
        print(f"Fraud rate:         {fraud_count/len(results)*100:.2f}%")
        print(f"\nRisk Distribution:")
        print(results['risk_level'].value_counts().to_string())
        
        output_path = args.input.replace('.csv', '_predictions.csv')
        results.to_csv(output_path, index=False)
        print(f"\nResults saved to: {output_path}")
    
    else:
        print("Use --demo for a sample prediction or --input <file.csv> for batch prediction.")


if __name__ == "__main__":
    main()
