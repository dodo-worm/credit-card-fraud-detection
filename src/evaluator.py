"""
Model Evaluator Module
=======================
Comprehensive evaluation suite for fraud detection models.

Metrics: Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix
Includes visualization, model comparison, and threshold optimization.
"""

import os
import logging
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Production evaluation suite for fraud detection models.
    
    Why standard accuracy fails for fraud detection:
        A model predicting ALL transactions as legitimate achieves 99.83% accuracy.
        We need metrics that specifically measure fraud detection capability.
        PR-AUC is the gold standard for imbalanced classification.
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.eval_config = config.get('evaluation', {})
        self.fig_dir = self.eval_config.get('figures_dir', 'reports/figures')
        self.metrics_dir = self.eval_config.get('metrics_dir', 'reports/metrics')
        self.results = {}
        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.metrics_dir, exist_ok=True)
    
    def evaluate_model(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray
    ) -> Dict:
        """
        Compute all evaluation metrics for a single model.
        
        Args:
            model_name: Name of the model
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities for the positive class
        """
        logger.info(f"\nEvaluating: {model_name}")
        
        metrics = {
            'precision': float(precision_score(y_true, y_pred, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, zero_division=0)),
            'f1_score': float(f1_score(y_true, y_pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_true, y_prob)),
            'pr_auc': float(average_precision_score(y_true, y_prob)),
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Derived metrics
        metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0
        metrics['fpr'] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0
        
        self.results[model_name] = metrics
        
        # Log results
        logger.info(f"  Precision:  {metrics['precision']:.4f}")
        logger.info(f"  Recall:     {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:   {metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC:    {metrics['roc_auc']:.4f}")
        logger.info(f"  PR-AUC:     {metrics['pr_auc']:.4f}")
        logger.info(f"  TP: {tp} | FP: {fp} | FN: {fn} | TN: {tn}")
        
        return metrics
    
    def evaluate_all_models(
        self,
        trainer,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict:
        """Evaluate all trained models and generate comparison."""
        logger.info("="*60)
        logger.info("MODEL EVALUATION PIPELINE")
        logger.info("="*60)
        
        all_results = {}
        for name in trainer.trained_models:
            try:
                y_pred, y_prob = trainer.predict(name, X_test)
                metrics = self.evaluate_model(name, y_test.values, y_pred, y_prob)
                all_results[name] = metrics
            except Exception as e:
                logger.error(f"Failed to evaluate {name}: {e}")
                all_results[name] = {'error': str(e)}
        
        return all_results
    
    def plot_confusion_matrices(self, y_true: np.ndarray, predictions: Dict, save: bool = True):
        """Plot confusion matrices for all models side by side."""
        n_models = len(predictions)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
        if n_models == 1:
            axes = [axes]
        
        for idx, (name, (y_pred, _)) in enumerate(predictions.items()):
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                       xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
            axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
            axes[idx].set_ylabel('Actual')
            axes[idx].set_xlabel('Predicted')
        
        plt.suptitle('Confusion Matrices - All Models', fontsize=14, fontweight='bold')
        plt.tight_layout()
        if save:
            plt.savefig(os.path.join(self.fig_dir, '08_confusion_matrices.png'),
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_roc_curves(self, y_true: np.ndarray, predictions: Dict, save: bool = True):
        """Plot ROC curves for all models on the same axes."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(predictions)))
        
        for (name, (_, y_prob)), color in zip(predictions.items(), colors):
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = roc_auc_score(y_true, y_prob)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                   label=f'{name} (AUC = {auc:.4f})')
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save:
            plt.savefig(os.path.join(self.fig_dir, '09_roc_curves.png'),
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_precision_recall_curves(self, y_true: np.ndarray, predictions: Dict, save: bool = True):
        """
        Plot Precision-Recall curves - the MOST IMPORTANT plot for fraud detection.
        PR-AUC is more informative than ROC-AUC for imbalanced datasets.
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(predictions)))
        
        for (name, (_, y_prob)), color in zip(predictions.items(), colors):
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = average_precision_score(y_true, y_prob)
            ax.plot(recall, precision, color=color, linewidth=2,
                   label=f'{name} (PR-AUC = {pr_auc:.4f})')
        
        # Baseline: fraction of positive class
        baseline = y_true.mean()
        ax.axhline(y=baseline, color='gray', linestyle='--', linewidth=1,
                   label=f'Baseline ({baseline:.4f})')
        
        ax.set_xlabel('Recall (Sensitivity)', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curves - Model Comparison\n'
                     '(Most important metric for imbalanced fraud detection)',
                     fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save:
            plt.savefig(os.path.join(self.fig_dir, '10_pr_curves.png'),
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_model_comparison(self, save: bool = True):
        """Create a comprehensive model comparison bar chart."""
        if not self.results:
            logger.warning("No results to plot.")
            return
        
        metrics_to_plot = ['precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']
        model_names = [n for n in self.results if 'error' not in self.results[n]]
        
        fig, ax = plt.subplots(figsize=(14, 7))
        x = np.arange(len(metrics_to_plot))
        width = 0.8 / len(model_names)
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
        
        for idx, (name, color) in enumerate(zip(model_names, colors)):
            values = [self.results[name].get(m, 0) for m in metrics_to_plot]
            offset = (idx - len(model_names)/2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=name, color=color, edgecolor='white')
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=7, rotation=45)
        
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics_to_plot], fontsize=11)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        if save:
            plt.savefig(os.path.join(self.fig_dir, '11_model_comparison.png'),
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def find_optimal_threshold(
        self, y_true: np.ndarray, y_prob: np.ndarray, model_name: str = ""
    ) -> Tuple[float, Dict]:
        """
        Find the optimal classification threshold that maximizes F1-score.
        Default 0.5 threshold is rarely optimal for fraud detection.
        """
        thresholds = np.arange(0.1, 0.9, 0.01)
        best_f1 = 0
        best_threshold = 0.5
        
        for t in thresholds:
            y_pred_t = (y_prob >= t).astype(int)
            f1 = f1_score(y_true, y_pred_t, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = t
        
        logger.info(f"Optimal threshold for {model_name}: {best_threshold:.2f} (F1: {best_f1:.4f})")
        
        y_pred_opt = (y_prob >= best_threshold).astype(int)
        opt_metrics = {
            'threshold': float(best_threshold),
            'f1_score': float(best_f1),
            'precision': float(precision_score(y_true, y_pred_opt, zero_division=0)),
            'recall': float(recall_score(y_true, y_pred_opt, zero_division=0)),
        }
        
        return best_threshold, opt_metrics
    
    def get_comparison_table(self) -> pd.DataFrame:
        """Generate a formatted comparison table of all models."""
        rows = []
        for name, metrics in self.results.items():
            if 'error' in metrics:
                continue
            rows.append({
                'Model': name,
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1_score']:.4f}",
                'ROC-AUC': f"{metrics['roc_auc']:.4f}",
                'PR-AUC': f"{metrics['pr_auc']:.4f}",
                'TP': metrics['true_positives'],
                'FP': metrics['false_positives'],
                'FN': metrics['false_negatives'],
            })
        return pd.DataFrame(rows)
    
    def get_best_model(self, metric: str = 'pr_auc') -> str:
        """Return the name of the best performing model by given metric."""
        best_name = max(
            [n for n in self.results if 'error' not in self.results[n]],
            key=lambda n: self.results[n].get(metric, 0)
        )
        logger.info(f"Best model by {metric}: {best_name} "
                    f"({self.results[best_name][metric]:.4f})")
        return best_name
    
    def save_results(self):
        """Save evaluation results to JSON."""
        filepath = os.path.join(self.metrics_dir, 'evaluation_results.json')
        # Convert numpy types for JSON serialization
        serializable = {}
        for name, metrics in self.results.items():
            serializable[name] = {
                k: v for k, v in metrics.items()
                if k != 'confusion_matrix'
            }
        with open(filepath, 'w') as f:
            json.dump(serializable, f, indent=2, default=str)
        logger.info(f"Results saved to {filepath}")


if __name__ == "__main__":
    print("Evaluator module loaded successfully.")
    print("Use ModelEvaluator class to evaluate trained models.")
