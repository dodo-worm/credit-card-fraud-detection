"""
Imbalanced Data Handler Module
================================
Implements multiple strategies to handle the extreme class imbalance
(99.83% legitimate vs 0.17% fraud) in the credit card dataset.

Strategies:
1. SMOTE (Synthetic Minority Oversampling Technique)
2. Random Undersampling
3. Balanced Class Weights
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
from collections import Counter

logger = logging.getLogger(__name__)


class ImbalanceHandler:
    """
    Production-grade handler for class imbalance in fraud detection.
    
    Why this matters:
        With only 0.17% fraud cases, a model that always predicts "legitimate"
        achieves 99.83% accuracy but catches ZERO fraud. We need strategies
        that force the model to learn from the minority class.
    """
    
    def __init__(self, config: Dict):
        self.config = config.get('imbalance', {})
        self.random_state = config.get('data', {}).get('random_state', 42)
    
    def apply_strategy(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        strategy: str = "smote"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply a resampling strategy to handle class imbalance.
        
        Args:
            X: Feature matrix
            y: Target labels
            strategy: One of 'smote', 'undersample', 'smote_tomek', 'adasyn'
            
        Returns:
            Resampled (X, y) tuple
        """
        logger.info(f"Applying '{strategy}' strategy...")
        logger.info(f"  Before: {dict(Counter(y))}")
        
        # Clean data for resampling
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        if strategy == "smote":
            X_res, y_res = self._apply_smote(X_clean, y)
        elif strategy == "undersample":
            X_res, y_res = self._apply_undersample(X_clean, y)
        elif strategy == "smote_tomek":
            X_res, y_res = self._apply_smote_tomek(X_clean, y)
        elif strategy == "adasyn":
            X_res, y_res = self._apply_adasyn(X_clean, y)
        else:
            raise ValueError(f"Unknown strategy: {strategy}. "
                           f"Choose from: smote, undersample, smote_tomek, adasyn")
        
        logger.info(f"  After:  {dict(Counter(y_res))}")
        logger.info(f"  Samples changed: {len(X)} -> {len(X_res)}")
        
        return X_res, y_res
    
    def _apply_smote(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        SMOTE: Creates synthetic fraud samples by interpolating between
        existing fraud cases and their nearest neighbors.
        
        Pros: Doesn't lose information from majority class
        Cons: Can create noisy samples in overlapping regions
        """
        smote_config = self.config.get('smote', {})
        smote = SMOTE(
            sampling_strategy=smote_config.get('sampling_strategy', 0.5),
            k_neighbors=smote_config.get('k_neighbors', 5),
            random_state=self.random_state
        )
        X_res, y_res = smote.fit_resample(X, y)
        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)
    
    def _apply_undersample(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Random Undersampling: Reduces majority class by random removal.
        
        Pros: Fast, reduces training time
        Cons: Loses potentially valuable legitimate transaction data
        """
        us_config = self.config.get('undersample', {})
        undersampler = RandomUnderSampler(
            sampling_strategy=us_config.get('sampling_strategy', 0.5),
            random_state=self.random_state
        )
        X_res, y_res = undersampler.fit_resample(X, y)
        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)
    
    def _apply_smote_tomek(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        SMOTE + Tomek Links: SMOTE oversampling followed by Tomek link
        removal to clean decision boundaries.
        """
        st = SMOTETomek(random_state=self.random_state)
        X_res, y_res = st.fit_resample(X, y)
        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)
    
    def _apply_adasyn(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        ADASYN: Adaptive Synthetic Sampling - generates more synthetic
        samples for harder-to-learn fraud cases.
        """
        adasyn = ADASYN(random_state=self.random_state)
        X_res, y_res = adasyn.fit_resample(X, y)
        return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)
    
    @staticmethod
    def get_class_weights(y: pd.Series) -> Dict[int, float]:
        """
        Compute balanced class weights inversely proportional to class frequency.
        
        These weights are passed directly to model class_weight parameters,
        making the model penalize misclassifying fraud more heavily.
        
        Formula: weight_i = n_samples / (n_classes * n_samples_i)
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.array([0, 1])
        weights = compute_class_weight('balanced', classes=classes, y=y)
        weight_dict = {cls: float(w) for cls, w in zip(classes, weights)}
        
        logger.info(f"Class weights: {weight_dict}")
        logger.info(f"  Fraud weight is {weight_dict[1]/weight_dict[0]:.0f}x "
                    f"higher than legitimate")
        
        return weight_dict
    
    @staticmethod
    def get_scale_pos_weight(y: pd.Series) -> float:
        """
        Compute scale_pos_weight for XGBoost/LightGBM.
        This is the ratio of negative to positive samples.
        """
        neg = (y == 0).sum()
        pos = (y == 1).sum()
        ratio = neg / max(pos, 1)
        logger.info(f"scale_pos_weight: {ratio:.2f}")
        return float(ratio)
    
    def get_sampling_summary(
        self, y_original: pd.Series, y_resampled: pd.Series
    ) -> Dict:
        """Generate summary of resampling results."""
        orig_counts = Counter(y_original)
        new_counts = Counter(y_resampled)
        return {
            'original_total': len(y_original),
            'resampled_total': len(y_resampled),
            'original_fraud': orig_counts[1],
            'resampled_fraud': new_counts[1],
            'original_ratio': f"{orig_counts[0]/max(orig_counts[1],1):.0f}:1",
            'resampled_ratio': f"{new_counts[0]/max(new_counts[1],1):.1f}:1",
        }


if __name__ == "__main__":
    from data_loader import load_data, load_config
    from preprocessing import DataPreprocessor
    
    config = load_config()
    df = load_data(config=config)
    
    preprocessor = DataPreprocessor(config)
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    
    handler = ImbalanceHandler(config)
    
    for strategy in ['smote', 'undersample']:
        X_res, y_res = handler.apply_strategy(X_train, y_train, strategy)
        summary = handler.get_sampling_summary(y_train, y_res)
        print(f"\n{strategy.upper()} Summary: {summary}")
