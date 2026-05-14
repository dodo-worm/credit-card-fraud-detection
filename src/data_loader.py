"""
Data Loader Module
==================
Handles loading, validation, and initial inspection of the credit card
fraud detection dataset.
"""

import os
import logging
import pandas as pd
import numpy as np
import yaml
from typing import Tuple, Optional, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load project configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    logger.info(f"Configuration loaded from {config_path}")
    return config


def download_dataset(save_dir: str = "data/raw") -> str:
    """Download the Credit Card Fraud Detection dataset from Kaggle."""
    os.makedirs(save_dir, exist_ok=True)
    target_path = os.path.join(save_dir, "creditcard.csv")
    
    if os.path.exists(target_path):
        logger.info(f"Dataset already exists at {target_path}")
        return target_path
    
    try:
        import kagglehub
        logger.info("Downloading dataset from Kaggle...")
        path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        import shutil
        for root, dirs, files in os.walk(path):
            for file in files:
                if file.endswith('.csv'):
                    shutil.copy2(os.path.join(root, file), target_path)
                    logger.info(f"Dataset saved to {target_path}")
                    return target_path
    except Exception as e:
        logger.warning(f"Download failed: {e}")
    
    logger.info(
        "\nPlease download manually from: "
        "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
        f"Place creditcard.csv in: {os.path.abspath(save_dir)}/"
    )
    return target_path


def load_data(filepath: Optional[str] = None, config: Optional[Dict] = None) -> pd.DataFrame:
    """
    Load and validate the credit card fraud dataset.
    Performs schema validation, missing value checks, duplicate detection,
    and logs data quality metrics.
    """
    if config is None:
        config = load_config()
    if filepath is None:
        filepath = config['data']['raw_path']
    
    if not os.path.exists(filepath):
        logger.warning(f"Dataset not found at {filepath}. Attempting download...")
        filepath = download_dataset(os.path.dirname(filepath))
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Dataset not found at {filepath}. "
                "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
            )
    
    logger.info(f"Loading dataset from {filepath}...")
    df = pd.read_csv(filepath)
    logger.info(f"Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
    
    # Schema validation
    expected_cols = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    missing = set(expected_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    logger.info("Schema validation passed")
    
    # Missing values
    total_nulls = df.isnull().sum().sum()
    if total_nulls > 0:
        logger.warning(f"Found {total_nulls} missing values!")
    else:
        logger.info("No missing values detected")
    
    # Duplicates
    n_dups = df.duplicated().sum()
    if n_dups > 0:
        logger.warning(f"Found {n_dups:,} duplicate rows")
    
    # Class distribution
    target_col = config['data']['target_column']
    class_counts = df[target_col].value_counts()
    fraud = class_counts.get(1, 0)
    legit = class_counts.get(0, 0)
    logger.info(f"Class Distribution - Legit: {legit:,} | Fraud: {fraud:,} | Ratio: {legit//max(fraud,1)}:1")
    
    return df


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a comprehensive dataset summary dictionary."""
    cc = df['Class'].value_counts()
    return {
        'n_samples': len(df),
        'n_features': df.shape[1] - 1,
        'n_fraud': int(cc.get(1, 0)),
        'n_legitimate': int(cc.get(0, 0)),
        'fraud_percentage': float(cc.get(1, 0) / len(df) * 100),
        'imbalance_ratio': float(cc.get(0, 0) / max(cc.get(1, 1), 1)),
        'amount_mean': float(df['Amount'].mean()),
        'amount_median': float(df['Amount'].median()),
        'amount_max': float(df['Amount'].max()),
        'time_range_hours': float(df['Time'].max() / 3600),
        'missing_values': int(df.isnull().sum().sum()),
        'memory_mb': float(df.memory_usage(deep=True).sum() / 1e6),
    }


def split_features_target(df: pd.DataFrame, target_col: str = "Class") -> Tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into features (X) and target (y)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
    return X, y


if __name__ == "__main__":
    config = load_config()
    df = load_data(config=config)
    summary = get_dataset_summary(df)
    for k, v in summary.items():
        print(f"  {k}: {v}")
