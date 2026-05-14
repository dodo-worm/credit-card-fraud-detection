"""
Model Trainer Module
=====================
Multi-model training pipeline for credit card fraud detection.

Models: Logistic Regression, Random Forest, XGBoost, LightGBM, Isolation Forest
Supports cross-validation, hyperparameter tuning, and model persistence.
"""

import os
import logging
import time
import numpy as np
import pandas as pd
import joblib
from typing import Dict, List, Tuple, Optional, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import StratifiedKFold, cross_val_score
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Production model training pipeline supporting 5 algorithms
    with imbalance-aware configurations.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.training_config = config.get('training', {})
        self.random_state = config.get('data', {}).get('random_state', 42)
        self.trained_models = {}
        self.training_times = {}
        self.cv_scores = {}
    
    def _build_models(self, class_weights: Optional[Dict] = None,
                      scale_pos_weight: Optional[float] = None) -> Dict:
        """Build all model instances with configured hyperparameters."""
        models = {}
        model_configs = self.training_config.get('models', {})
        
        # 1. Logistic Regression
        if model_configs.get('logistic_regression', {}).get('enabled', True):
            lr_params = model_configs.get('logistic_regression', {}).get('params', {})
            models['logistic_regression'] = LogisticRegression(
                C=lr_params.get('C', [1])[0] if isinstance(lr_params.get('C', 1), list) else lr_params.get('C', 1),
                penalty=lr_params.get('penalty', ['l2'])[0] if isinstance(lr_params.get('penalty', 'l2'), list) else lr_params.get('penalty', 'l2'),
                max_iter=lr_params.get('max_iter', 1000),
                solver=lr_params.get('solver', 'lbfgs'),
                class_weight=class_weights if class_weights else 'balanced',
                random_state=self.random_state,
                n_jobs=-1
            )
        
        # 2. Random Forest
        if model_configs.get('random_forest', {}).get('enabled', True):
            rf_params = model_configs.get('random_forest', {}).get('params', {})
            models['random_forest'] = RandomForestClassifier(
                n_estimators=rf_params.get('n_estimators', 200),
                max_depth=rf_params.get('max_depth', 15),
                min_samples_split=rf_params.get('min_samples_split', 5),
                min_samples_leaf=rf_params.get('min_samples_leaf', 2),
                class_weight=class_weights if class_weights else 'balanced',
                random_state=self.random_state,
                n_jobs=-1
            )
        
        # 3. XGBoost
        if model_configs.get('xgboost', {}).get('enabled', True):
            try:
                from xgboost import XGBClassifier
                xgb_params = model_configs.get('xgboost', {}).get('params', {})
                spw = scale_pos_weight if scale_pos_weight else 100
                models['xgboost'] = XGBClassifier(
                    n_estimators=xgb_params.get('n_estimators', 200),
                    max_depth=xgb_params.get('max_depth', 6),
                    learning_rate=xgb_params.get('learning_rate', 0.1),
                    subsample=xgb_params.get('subsample', 0.8),
                    colsample_bytree=xgb_params.get('colsample_bytree', 0.8),
                    scale_pos_weight=spw,
                    eval_metric='aucpr',
                    use_label_encoder=False,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbosity=0
                )
            except ImportError:
                logger.warning("XGBoost not installed. Skipping.")
        
        # 4. LightGBM
        if model_configs.get('lightgbm', {}).get('enabled', True):
            try:
                from lightgbm import LGBMClassifier
                lgb_params = model_configs.get('lightgbm', {}).get('params', {})
                models['lightgbm'] = LGBMClassifier(
                    n_estimators=lgb_params.get('n_estimators', 200),
                    num_leaves=lgb_params.get('num_leaves', 31),
                    learning_rate=lgb_params.get('learning_rate', 0.1),
                    feature_fraction=lgb_params.get('feature_fraction', 0.8),
                    bagging_fraction=lgb_params.get('bagging_fraction', 0.8),
                    bagging_freq=lgb_params.get('bagging_freq', 5),
                    is_unbalance=True,
                    random_state=self.random_state,
                    n_jobs=-1,
                    verbose=-1
                )
            except ImportError:
                logger.warning("LightGBM not installed. Skipping.")
        
        # 5. Isolation Forest (unsupervised)
        if model_configs.get('isolation_forest', {}).get('enabled', True):
            iso_params = model_configs.get('isolation_forest', {}).get('params', {})
            models['isolation_forest'] = IsolationForest(
                n_estimators=iso_params.get('n_estimators', 200),
                contamination=iso_params.get('contamination', 0.00173),
                random_state=self.random_state,
                n_jobs=-1
            )
        
        logger.info(f"Built {len(models)} models: {list(models.keys())}")
        return models
    
    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        class_weights: Optional[Dict] = None,
        scale_pos_weight: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Train all configured models and return training results.
        """
        logger.info("="*60)
        logger.info("STARTING MODEL TRAINING PIPELINE")
        logger.info("="*60)
        
        # Clean data
        X_clean = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        models = self._build_models(class_weights, scale_pos_weight)
        results = {}
        
        for name, model in models.items():
            logger.info(f"\n--- Training: {name} ---")
            start_time = time.time()
            
            try:
                if name == 'isolation_forest':
                    # Isolation Forest is unsupervised
                    model.fit(X_clean)
                else:
                    model.fit(X_clean, y_train)
                
                elapsed = time.time() - start_time
                self.trained_models[name] = model
                self.training_times[name] = elapsed
                
                logger.info(f"  Training time: {elapsed:.2f}s")
                
                # Cross-validation (skip for Isolation Forest)
                if name != 'isolation_forest':
                    cv_score = self._cross_validate(model, X_clean, y_train, name)
                    results[name] = {
                        'model': model,
                        'training_time': elapsed,
                        'cv_scores': cv_score
                    }
                else:
                    results[name] = {
                        'model': model,
                        'training_time': elapsed,
                        'cv_scores': None
                    }
                    
            except Exception as e:
                logger.error(f"  Failed to train {name}: {e}")
                results[name] = {'error': str(e)}
        
        logger.info(f"\nTraining complete. {len(self.trained_models)} models trained.")
        return results
    
    def _cross_validate(
        self, model, X: pd.DataFrame, y: pd.Series, name: str
    ) -> Dict:
        """Run stratified k-fold cross-validation."""
        cv_config = self.training_config.get('cross_validation', {})
        n_splits = cv_config.get('n_splits', 5)
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        
        # Use multiple scoring metrics
        scores = {}
        for metric in ['f1', 'roc_auc', 'precision', 'recall']:
            try:
                cv_scores = cross_val_score(model, X, y, cv=skf, scoring=metric, n_jobs=-1)
                scores[metric] = {
                    'mean': float(cv_scores.mean()),
                    'std': float(cv_scores.std()),
                    'scores': cv_scores.tolist()
                }
                logger.info(f"  CV {metric}: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            except Exception as e:
                logger.warning(f"  CV {metric} failed: {e}")
        
        self.cv_scores[name] = scores
        return scores
    
    def predict(self, model_name: str, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions and probabilities from a trained model.
        
        Returns:
            (predictions, probabilities) tuple
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not found. Trained: {list(self.trained_models.keys())}")
        
        model = self.trained_models[model_name]
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        if model_name == 'isolation_forest':
            # Isolation Forest: -1 = anomaly, 1 = normal
            raw_preds = model.predict(X_clean)
            predictions = np.where(raw_preds == -1, 1, 0)
            scores = model.decision_function(X_clean)
            probabilities = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        else:
            predictions = model.predict(X_clean)
            probabilities = model.predict_proba(X_clean)[:, 1]
        
        return predictions, probabilities
    
    def save_models(self, path: str = "models"):
        """Save all trained models to disk."""
        os.makedirs(path, exist_ok=True)
        for name, model in self.trained_models.items():
            filepath = os.path.join(path, f'{name}.joblib')
            joblib.dump(model, filepath)
            logger.info(f"Saved {name} to {filepath}")
    
    def load_model(self, model_name: str, path: str = "models"):
        """Load a trained model from disk."""
        filepath = os.path.join(path, f'{model_name}.joblib')
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model not found: {filepath}")
        model = joblib.load(filepath)
        self.trained_models[model_name] = model
        logger.info(f"Loaded {model_name} from {filepath}")
        return model
    
    def get_training_summary(self) -> pd.DataFrame:
        """Generate a summary table of all training results."""
        rows = []
        for name in self.trained_models:
            row = {
                'Model': name,
                'Training Time (s)': f"{self.training_times.get(name, 0):.2f}",
            }
            if name in self.cv_scores:
                for metric, vals in self.cv_scores[name].items():
                    row[f'CV {metric}'] = f"{vals['mean']:.4f} ± {vals['std']:.4f}"
            rows.append(row)
        
        return pd.DataFrame(rows)


if __name__ == "__main__":
    from data_loader import load_data, load_config
    from preprocessing import DataPreprocessor
    from imbalance_handler import ImbalanceHandler
    
    config = load_config()
    df = load_data(config=config)
    
    preprocessor = DataPreprocessor(config)
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)
    
    handler = ImbalanceHandler(config)
    class_weights = handler.get_class_weights(y_train)
    spw = handler.get_scale_pos_weight(y_train)
    
    trainer = ModelTrainer(config)
    results = trainer.train_all(X_train, y_train, class_weights, spw)
    
    print("\nTraining Summary:")
    print(trainer.get_training_summary().to_string(index=False))
