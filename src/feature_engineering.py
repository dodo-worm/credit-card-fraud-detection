"""
Feature Engineering Module
===========================
Creates advanced features to improve fraud detection model performance.

Features created:
- Transaction frequency features (rolling windows)
- Time-window based features (hourly patterns)
- Risk scoring features (statistical anomaly scores)
- Feature importance analysis
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Production feature engineering pipeline for fraud detection.
    
    Creates domain-specific features that capture transaction patterns
    commonly associated with fraudulent activity.
    """
    
    def __init__(self, config: Dict):
        self.config = config.get('feature_engineering', {})
        self.feature_names_created = []
        self.importance_scores = {}
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main feature engineering pipeline.
        Applies all feature transformations sequentially.
        """
        logger.info("Starting feature engineering pipeline...")
        df_eng = df.copy()
        
        # 1. Transaction frequency features
        df_eng = self._add_transaction_frequency_features(df_eng)
        
        # 2. Time-window features
        df_eng = self._add_time_window_features(df_eng)
        
        # 3. Risk scoring features
        df_eng = self._add_risk_scoring_features(df_eng)
        
        # 4. Interaction features
        if self.config.get('create_interaction_features', True):
            df_eng = self._add_interaction_features(df_eng)
        
        logger.info(f"Feature engineering complete. "
                    f"Created {len(self.feature_names_created)} new features. "
                    f"Total features: {df_eng.shape[1]}")
        
        return df_eng
    
    def _add_transaction_frequency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create transaction frequency features using rolling windows.
        
        In real fraud detection, sudden spikes in transaction frequency
        are strong indicators of card compromise.
        """
        logger.info("Creating transaction frequency features...")
        
        # Sort by time for proper rolling calculations
        df = df.sort_values('Time').reset_index(drop=True)
        
        # Rolling transaction count (using index-based windows since we don't have card IDs)
        windows = self.config.get('rolling_windows', [5, 10, 25])
        for w in windows:
            col_name = f'tx_count_last_{w}'
            df[col_name] = df.index.to_series().apply(
                lambda x: min(x, w)
            )
            self.feature_names_created.append(col_name)
        
        # Rolling amount statistics
        for w in windows:
            df[f'amount_mean_last_{w}'] = df['Amount'].rolling(
                window=w, min_periods=1
            ).mean()
            df[f'amount_std_last_{w}'] = df['Amount'].rolling(
                window=w, min_periods=1
            ).std().fillna(0)
            df[f'amount_max_last_{w}'] = df['Amount'].rolling(
                window=w, min_periods=1
            ).max()
            
            self.feature_names_created.extend([
                f'amount_mean_last_{w}', f'amount_std_last_{w}', f'amount_max_last_{w}'
            ])
        
        return df
    
    def _add_time_window_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features capturing temporal patterns.
        
        Fraudsters often operate at specific times (late night) or
        make rapid successive transactions.
        """
        logger.info("Creating time-window features...")
        
        # Hour of day (cyclic)
        hours = (df['Time'] / 3600) % 24
        df['hour_sin'] = np.sin(2 * np.pi * hours / 24)
        df['hour_cos'] = np.cos(2 * np.pi * hours / 24)
        
        # Time since start (normalized)
        df['time_normalized'] = df['Time'] / df['Time'].max()
        
        # Time difference between consecutive transactions
        df['time_diff'] = df['Time'].diff().fillna(0)
        df['time_diff_log'] = np.log1p(df['time_diff'])
        
        # Is night transaction (between 11 PM and 6 AM)
        df['is_night'] = ((hours >= 23) | (hours <= 6)).astype(int)
        
        # Transaction velocity (transactions per time unit)
        df['tx_velocity'] = 1.0 / (df['time_diff'] + 1)
        
        self.feature_names_created.extend([
            'hour_sin', 'hour_cos', 'time_normalized',
            'time_diff', 'time_diff_log', 'is_night', 'tx_velocity'
        ])
        
        return df
    
    def _add_risk_scoring_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create risk scoring features based on statistical anomaly detection.
        
        These features capture how "unusual" a transaction is compared
        to the overall distribution.
        """
        logger.info("Creating risk scoring features...")
        
        # Amount z-score (how far from mean)
        amount_mean = df['Amount'].mean()
        amount_std = df['Amount'].std()
        df['amount_zscore'] = (df['Amount'] - amount_mean) / (amount_std + 1e-8)
        
        # Amount percentile rank
        df['amount_percentile'] = df['Amount'].rank(pct=True)
        
        # Log-transformed amount (reduces skewness)
        df['amount_log'] = np.log1p(df['Amount'])
        
        # Amount deviation from rolling mean
        df['amount_deviation'] = df['Amount'] - df['Amount'].rolling(
            window=100, min_periods=1
        ).mean()
        
        # Binary: is high amount (above 95th percentile)
        threshold_95 = df['Amount'].quantile(0.95)
        df['is_high_amount'] = (df['Amount'] > threshold_95).astype(int)
        
        # PCA component magnitude (L2 norm of V features)
        v_cols = [f'V{i}' for i in range(1, 29)]
        df['pca_magnitude'] = np.sqrt((df[v_cols] ** 2).sum(axis=1))
        
        # Top discriminative V features z-scores
        for col in ['V14', 'V17', 'V12', 'V10']:
            if col in df.columns:
                col_mean = df[col].mean()
                col_std = df[col].std()
                df[f'{col}_zscore'] = (df[col] - col_mean) / (col_std + 1e-8)
                self.feature_names_created.append(f'{col}_zscore')
        
        self.feature_names_created.extend([
            'amount_zscore', 'amount_percentile', 'amount_log',
            'amount_deviation', 'is_high_amount', 'pca_magnitude'
        ])
        
        return df
    
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between key variables."""
        logger.info("Creating interaction features...")
        
        # Amount × time interactions
        df['amount_x_velocity'] = df['Amount'] * df.get('tx_velocity', 0)
        
        # V14 and V17 are typically most discriminative
        if 'V14' in df.columns and 'V17' in df.columns:
            df['V14_x_V17'] = df['V14'] * df['V17']
            self.feature_names_created.append('V14_x_V17')
        
        if 'V14' in df.columns and 'V12' in df.columns:
            df['V14_x_V12'] = df['V14'] * df['V12']
            self.feature_names_created.append('V14_x_V12')
        
        # Amount × PCA magnitude
        if 'pca_magnitude' in df.columns:
            df['amount_x_pca_mag'] = df['Amount'] * df['pca_magnitude']
            self.feature_names_created.append('amount_x_pca_mag')
        
        self.feature_names_created.append('amount_x_velocity')
        
        return df
    
    def analyze_feature_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Analyze feature importance using multiple methods:
        1. Mutual Information
        2. Random Forest feature importance
        
        Returns DataFrame with importance scores ranked by average.
        """
        logger.info("Analyzing feature importance...")
        
        # Handle any infinities or NaN
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # 1. Mutual Information
        mi_scores = mutual_info_classif(X_clean, y, random_state=42)
        
        # 2. Random Forest importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10)
        rf.fit(X_clean, y)
        rf_scores = rf.feature_importances_
        
        # Combine scores
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'mutual_info': mi_scores,
            'random_forest': rf_scores,
        })
        
        # Normalize scores to [0, 1]
        for col in ['mutual_info', 'random_forest']:
            max_val = importance_df[col].max()
            if max_val > 0:
                importance_df[f'{col}_norm'] = importance_df[col] / max_val
        
        importance_df['avg_importance'] = importance_df[
            ['mutual_info_norm', 'random_forest_norm']
        ].mean(axis=1)
        
        importance_df = importance_df.sort_values('avg_importance', ascending=False)
        
        self.importance_scores = importance_df.set_index('feature')['avg_importance'].to_dict()
        
        logger.info(f"Top {top_n} features by importance:")
        for _, row in importance_df.head(top_n).iterrows():
            logger.info(f"  {row['feature']:>25s}: {row['avg_importance']:.4f}")
        
        return importance_df
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        fig_dir: str = "reports/figures",
        save: bool = True
    ):
        """Plot feature importance analysis."""
        import matplotlib.pyplot as plt
        
        os.makedirs(fig_dir, exist_ok=True)
        top = importance_df.head(top_n)
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        
        # Mutual Information
        axes[0].barh(range(len(top)), top['mutual_info_norm'].values, color='steelblue')
        axes[0].set_yticks(range(len(top)))
        axes[0].set_yticklabels(top['feature'].values)
        axes[0].set_title('Mutual Information Scores', fontsize=13, fontweight='bold')
        axes[0].invert_yaxis()
        
        # Random Forest
        axes[1].barh(range(len(top)), top['random_forest_norm'].values, color='coral')
        axes[1].set_yticks(range(len(top)))
        axes[1].set_yticklabels(top['feature'].values)
        axes[1].set_title('Random Forest Importance', fontsize=13, fontweight='bold')
        axes[1].invert_yaxis()
        
        plt.suptitle(f'Top {top_n} Feature Importance Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save:
            plt.savefig(os.path.join(fig_dir, '07_feature_importance.png'), dpi=150, bbox_inches='tight')
        plt.close()


import os  # needed for plot_feature_importance


if __name__ == "__main__":
    from data_loader import load_data, load_config
    config = load_config()
    df = load_data(config=config)
    
    fe = FeatureEngineer(config)
    df_eng = fe.engineer_features(df)
    print(f"\nOriginal features: {df.shape[1]}")
    print(f"After engineering: {df_eng.shape[1]}")
    print(f"New features created: {len(fe.feature_names_created)}")
