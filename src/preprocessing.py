"""
Data Preprocessing Module
==========================
Handles scaling, splitting, and transforming data for model training.

Real-World Context:
    Preprocessing is critical in fraud detection. The Amount and Time features
    are on vastly different scales than the PCA components (V1-V28).
    Proper scaling ensures models can learn effectively.
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import os

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Production-grade data preprocessor for credit card fraud detection.
    
    Handles:
    - Feature scaling (Standard, Robust, MinMax)
    - Stratified train/test splitting
    - Scaler persistence for inference
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.scalers = {}
        self.is_fitted = False
        
        scaler_type = config.get('preprocessing', {}).get('scaler_type', 'standard')
        self.scaler_class = {
            'standard': StandardScaler,
            'robust': RobustScaler,
            'minmax': MinMaxScaler
        }.get(scaler_type, StandardScaler)
        
        logger.info(f"Preprocessor initialized with {scaler_type} scaler")
    
    def preprocess(
        self,
        df: pd.DataFrame,
        target_col: str = "Class"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Full preprocessing pipeline:
        1. Scale Amount and Time features
        2. Stratified train/test split
        
        Returns:
            (X_train, X_test, y_train, y_test)
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Step 1: Scale features
        df_scaled = self._scale_features(df)
        
        # Step 2: Split features and target
        X = df_scaled.drop(columns=[target_col])
        y = df_scaled[target_col]
        
        # Step 3: Stratified train/test split
        test_size = self.config['data'].get('test_size', 0.2)
        random_state = self.config['data'].get('random_state', 42)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        self.is_fitted = True
        
        # Log split info
        logger.info(f"Train set: {X_train.shape[0]:,} samples "
                    f"(Fraud: {y_train.sum():,} = {y_train.mean()*100:.3f}%)")
        logger.info(f"Test set:  {X_test.shape[0]:,} samples "
                    f"(Fraud: {y_test.sum():,} = {y_test.mean()*100:.3f}%)")
        logger.info("Preprocessing complete")
        
        return X_train, X_test, y_train, y_test
    
    def _scale_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale Amount and Time features using configured scaler."""
        df_scaled = df.copy()
        scale_features = self.config.get('preprocessing', {}).get('scale_features', ['Amount', 'Time'])
        
        for feature in scale_features:
            if feature in df_scaled.columns:
                scaler = self.scaler_class()
                df_scaled[f'scaled_{feature}'] = scaler.fit_transform(
                    df_scaled[[feature]]
                )
                self.scalers[feature] = scaler
                logger.info(f"Scaled '{feature}' -> 'scaled_{feature}'")
        
        # Drop original unscaled features
        df_scaled = df_scaled.drop(columns=[f for f in scale_features if f in df_scaled.columns])
        
        return df_scaled
    
    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted scalers (for inference)."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted first. Call preprocess().")
        
        df_transformed = df.copy()
        for feature, scaler in self.scalers.items():
            if feature in df_transformed.columns:
                df_transformed[f'scaled_{feature}'] = scaler.transform(
                    df_transformed[[feature]]
                )
                df_transformed = df_transformed.drop(columns=[feature])
        
        return df_transformed
    
    def save_scalers(self, path: str = "models"):
        """Save fitted scalers to disk."""
        os.makedirs(path, exist_ok=True)
        for name, scaler in self.scalers.items():
            filepath = os.path.join(path, f'scaler_{name}.joblib')
            joblib.dump(scaler, filepath)
            logger.info(f"Saved scaler for '{name}' to {filepath}")
    
    def load_scalers(self, path: str = "models"):
        """Load fitted scalers from disk."""
        for name in self.config.get('preprocessing', {}).get('scale_features', ['Amount', 'Time']):
            filepath = os.path.join(path, f'scaler_{name}.joblib')
            if os.path.exists(filepath):
                self.scalers[name] = joblib.load(filepath)
                logger.info(f"Loaded scaler for '{name}' from {filepath}")
        self.is_fitted = True


def get_preprocessing_summary(
    X_train: pd.DataFrame, X_test: pd.DataFrame,
    y_train: pd.Series, y_test: pd.Series
) -> Dict:
    """Generate a summary of the preprocessed data."""
    return {
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'n_features': X_train.shape[1],
        'train_fraud_pct': float(y_train.mean() * 100),
        'test_fraud_pct': float(y_test.mean() * 100),
        'train_fraud_count': int(y_train.sum()),
        'test_fraud_count': int(y_test.sum()),
        'feature_names': list(X_train.columns),
    }


if __name__ == "__main__":
    from data_loader import load_data, load_config
    config = load_config()
    df = load_data(config=config)
    
    preprocessor = DataPreprocessor(config)
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    summary = get_preprocessing_summary(X_train, X_test, y_train, y_test)
    
    print("\nPreprocessing Summary:")
    for k, v in summary.items():
        if k != 'feature_names':
            print(f"  {k}: {v}")
