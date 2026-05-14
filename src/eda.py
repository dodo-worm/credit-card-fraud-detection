"""
Exploratory Data Analysis (EDA) Module
=======================================
Comprehensive visual and statistical analysis of the credit card fraud dataset.

Generates 10+ publication-quality visualizations covering:
- Class distribution, amount analysis, time patterns
- Correlation heatmaps, PCA analysis, statistical tests
"""

import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Dict

logger = logging.getLogger(__name__)

# Set publication-quality plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
COLORS = {'legitimate': '#2ecc71', 'fraud': '#e74c3c'}
FIG_DIR = "reports/figures"


def ensure_fig_dir(fig_dir: str = FIG_DIR):
    os.makedirs(fig_dir, exist_ok=True)


def run_full_eda(df: pd.DataFrame, fig_dir: str = FIG_DIR, save: bool = True) -> Dict:
    """
    Run the complete EDA pipeline and return summary statistics.
    
    This is the main entry point — call this to generate all analyses.
    """
    ensure_fig_dir(fig_dir)
    logger.info("Starting comprehensive EDA...")
    
    results = {}
    results['class_distribution'] = plot_class_distribution(df, fig_dir, save)
    results['amount_analysis'] = plot_amount_analysis(df, fig_dir, save)
    results['time_analysis'] = plot_time_analysis(df, fig_dir, save)
    results['correlation'] = plot_correlation_heatmap(df, fig_dir, save)
    results['pca_analysis'] = plot_pca_analysis(df, fig_dir, save)
    results['feature_distributions'] = plot_feature_distributions(df, fig_dir, save)
    results['statistical_summary'] = compute_statistical_summary(df)
    
    logger.info(f"EDA complete. {len(results)} analyses generated.")
    return results


def plot_class_distribution(df: pd.DataFrame, fig_dir: str = FIG_DIR, save: bool = True) -> Dict:
    """
    Visualize fraud vs non-fraud class distribution.
    Shows both counts and percentages with an extreme imbalance callout.
    """
    class_counts = df['Class'].value_counts()
    fraud_pct = class_counts[1] / len(df) * 100
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    bars = axes[0].bar(['Legitimate\n(Class 0)', 'Fraudulent\n(Class 1)'],
                       [class_counts[0], class_counts[1]],
                       color=[COLORS['legitimate'], COLORS['fraud']],
                       edgecolor='white', linewidth=2)
    axes[0].set_title('Transaction Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Number of Transactions', fontsize=12)
    for bar, count in zip(bars, [class_counts[0], class_counts[1]]):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1000,
                     f'{count:,}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Pie chart
    axes[1].pie([class_counts[0], class_counts[1]],
                labels=['Legitimate', 'Fraudulent'],
                colors=[COLORS['legitimate'], COLORS['fraud']],
                autopct='%1.3f%%', startangle=90, explode=(0, 0.1),
                textprops={'fontsize': 11})
    axes[1].set_title('Class Proportion', fontsize=14, fontweight='bold')
    
    plt.suptitle(f'Extreme Class Imbalance: Only {fraud_pct:.3f}% are Fraud',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(fig_dir, '01_class_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return {'fraud_count': int(class_counts[1]), 'legit_count': int(class_counts[0]),
            'fraud_pct': fraud_pct, 'imbalance_ratio': class_counts[0] / class_counts[1]}


def plot_amount_analysis(df: pd.DataFrame, fig_dir: str = FIG_DIR, save: bool = True) -> Dict:
    """
    Analyze transaction amount distributions for fraud vs legitimate.
    """
    fraud = df[df['Class'] == 1]['Amount']
    legit = df[df['Class'] == 0]['Amount']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Histogram - All transactions
    axes[0, 0].hist(df['Amount'], bins=100, color='steelblue', edgecolor='white', alpha=0.7)
    axes[0, 0].set_title('Overall Amount Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Amount ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_yscale('log')
    
    # Histogram - Fraud vs Legit (overlaid)
    axes[0, 1].hist(legit, bins=80, alpha=0.6, label='Legitimate', color=COLORS['legitimate'], density=True)
    axes[0, 1].hist(fraud, bins=80, alpha=0.7, label='Fraud', color=COLORS['fraud'], density=True)
    axes[0, 1].set_title('Amount Distribution by Class', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Amount ($)')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].legend(fontsize=11)
    
    # Box plot comparison
    df_plot = pd.DataFrame({
        'Amount': pd.concat([legit.sample(min(1000, len(legit))), fraud]),
        'Class': ['Legitimate'] * min(1000, len(legit)) + ['Fraud'] * len(fraud)
    })
    sns.boxplot(data=df_plot, x='Class', y='Amount', ax=axes[1, 0],
                palette=[COLORS['legitimate'], COLORS['fraud']])
    axes[1, 0].set_title('Amount Box Plot by Class', fontsize=13, fontweight='bold')
    
    # Summary stats table
    stats_data = {
        'Metric': ['Mean', 'Median', 'Std', 'Min', 'Max', 'Q25', 'Q75'],
        'Legitimate': [f'${legit.mean():.2f}', f'${legit.median():.2f}', f'${legit.std():.2f}',
                       f'${legit.min():.2f}', f'${legit.max():.2f}',
                       f'${legit.quantile(0.25):.2f}', f'${legit.quantile(0.75):.2f}'],
        'Fraud': [f'${fraud.mean():.2f}', f'${fraud.median():.2f}', f'${fraud.std():.2f}',
                  f'${fraud.min():.2f}', f'${fraud.max():.2f}',
                  f'${fraud.quantile(0.25):.2f}', f'${fraud.quantile(0.75):.2f}']
    }
    axes[1, 1].axis('off')
    table = axes[1, 1].table(cellText=list(zip(stats_data['Metric'], stats_data['Legitimate'], stats_data['Fraud'])),
                              colLabels=['Metric', 'Legitimate', 'Fraud'],
                              cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    axes[1, 1].set_title('Amount Statistics Summary', fontsize=13, fontweight='bold')
    
    plt.suptitle('Transaction Amount Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(fig_dir, '02_amount_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return {'fraud_mean': float(fraud.mean()), 'legit_mean': float(legit.mean()),
            'fraud_median': float(fraud.median()), 'legit_median': float(legit.median())}


def plot_time_analysis(df: pd.DataFrame, fig_dir: str = FIG_DIR, save: bool = True) -> Dict:
    """Analyze transaction patterns over time."""
    df_temp = df.copy()
    df_temp['Hour'] = (df_temp['Time'] / 3600) % 24
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Transactions over time
    axes[0, 0].scatter(df_temp[df_temp['Class'] == 0]['Time'] / 3600,
                       df_temp[df_temp['Class'] == 0]['Amount'],
                       alpha=0.1, s=1, c=COLORS['legitimate'], label='Legitimate')
    axes[0, 0].scatter(df_temp[df_temp['Class'] == 1]['Time'] / 3600,
                       df_temp[df_temp['Class'] == 1]['Amount'],
                       alpha=0.8, s=10, c=COLORS['fraud'], label='Fraud')
    axes[0, 0].set_title('Transactions Over Time', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Time (hours)')
    axes[0, 0].set_ylabel('Amount ($)')
    axes[0, 0].legend()
    
    # Hourly transaction volume
    hourly = df_temp.groupby(['Hour', 'Class']).size().unstack(fill_value=0)
    hourly[0].plot(ax=axes[0, 1], color=COLORS['legitimate'], label='Legitimate', linewidth=2)
    ax2 = axes[0, 1].twinx()
    hourly[1].plot(ax=ax2, color=COLORS['fraud'], label='Fraud', linewidth=2)
    axes[0, 1].set_title('Hourly Transaction Volume', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Hour of Day')
    axes[0, 1].set_ylabel('Legitimate Count', color=COLORS['legitimate'])
    ax2.set_ylabel('Fraud Count', color=COLORS['fraud'])
    
    # Fraud rate by hour
    hourly_fraud_rate = df_temp.groupby('Hour')['Class'].mean() * 100
    axes[1, 0].bar(hourly_fraud_rate.index, hourly_fraud_rate.values, color='coral', edgecolor='white')
    axes[1, 0].set_title('Fraud Rate by Hour', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Hour of Day')
    axes[1, 0].set_ylabel('Fraud Rate (%)')
    
    # Time distribution by class
    axes[1, 1].hist(df_temp[df_temp['Class'] == 0]['Hour'], bins=24, alpha=0.6,
                    color=COLORS['legitimate'], label='Legitimate', density=True)
    axes[1, 1].hist(df_temp[df_temp['Class'] == 1]['Hour'], bins=24, alpha=0.7,
                    color=COLORS['fraud'], label='Fraud', density=True)
    axes[1, 1].set_title('Time Distribution by Class', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Hour of Day')
    axes[1, 1].legend()
    
    plt.suptitle('Time-Based Transaction Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(fig_dir, '03_time_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return {'peak_fraud_hour': int(hourly_fraud_rate.idxmax()),
            'max_fraud_rate': float(hourly_fraud_rate.max())}


def plot_correlation_heatmap(df: pd.DataFrame, fig_dir: str = FIG_DIR, save: bool = True) -> Dict:
    """Generate correlation heatmap highlighting fraud-correlated features."""
    # Correlation with target
    corr_with_target = df.corr()['Class'].drop('Class').sort_values()
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Top correlated features bar chart
    top_pos = corr_with_target.nlargest(10)
    top_neg = corr_with_target.nsmallest(10)
    top_features = pd.concat([top_neg, top_pos])
    
    colors = ['#e74c3c' if v < 0 else '#2ecc71' for v in top_features.values]
    axes[0].barh(top_features.index, top_features.values, color=colors, edgecolor='white')
    axes[0].set_title('Features Most Correlated with Fraud', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Correlation Coefficient')
    axes[0].axvline(x=0, color='black', linewidth=0.5)
    
    # Heatmap of top features
    top_feat_names = list(top_features.index) + ['Class']
    corr_matrix = df[top_feat_names].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                ax=axes[1], square=True, linewidths=0.5,
                cbar_kws={'shrink': 0.8})
    axes[1].set_title('Correlation Heatmap (Top Features)', fontsize=13, fontweight='bold')
    
    plt.suptitle('Feature Correlation Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(fig_dir, '04_correlation_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return {'most_positive': corr_with_target.idxmax(),
            'most_negative': corr_with_target.idxmin(),
            'top_positive_corr': float(corr_with_target.max()),
            'top_negative_corr': float(corr_with_target.min())}


def plot_pca_analysis(df: pd.DataFrame, fig_dir: str = FIG_DIR, save: bool = True) -> Dict:
    """
    Analyze PCA components (V1-V28) and their relationship to fraud.
    The dataset features V1-V28 are already PCA-transformed.
    """
    pca_cols = [f'V{i}' for i in range(1, 29)]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Variance of each PCA component
    variances = df[pca_cols].var().sort_values(ascending=False)
    axes[0, 0].bar(range(len(variances)), variances.values, color='steelblue', edgecolor='white')
    axes[0, 0].set_title('Variance by PCA Component', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('PCA Component')
    axes[0, 0].set_ylabel('Variance')
    axes[0, 0].set_xticks(range(len(variances)))
    axes[0, 0].set_xticklabels(variances.index, rotation=45, fontsize=8)
    
    # Top 4 PCA components distribution by class
    # Find most discriminative PCA features
    corr_abs = df[pca_cols + ['Class']].corr()['Class'].drop('Class').abs().sort_values(ascending=False)
    top4 = corr_abs.head(4).index.tolist()
    
    for idx, feat in enumerate(top4):
        row, col = divmod(idx, 2)
        if idx == 0:
            ax = axes[0, 1]
        elif idx == 1:
            ax = axes[1, 0]
        else:
            ax = axes[1, 1]
        
        ax.hist(df[df['Class'] == 0][feat], bins=50, alpha=0.6, density=True,
                color=COLORS['legitimate'], label='Legitimate')
        ax.hist(df[df['Class'] == 1][feat], bins=50, alpha=0.7, density=True,
                color=COLORS['fraud'], label='Fraud')
        ax.set_title(f'{feat} Distribution (corr={corr_abs[feat]:.3f})', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
    
    plt.suptitle('PCA Feature Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(fig_dir, '05_pca_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    return {'top_discriminative': top4, 'highest_variance': variances.index[0]}


def plot_feature_distributions(df: pd.DataFrame, fig_dir: str = FIG_DIR, save: bool = True) -> None:
    """Plot distributions of all V features split by class."""
    pca_cols = [f'V{i}' for i in range(1, 29)]
    
    fig, axes = plt.subplots(7, 4, figsize=(20, 28))
    axes = axes.flatten()
    
    for idx, col in enumerate(pca_cols):
        axes[idx].hist(df[df['Class'] == 0][col], bins=50, alpha=0.5, density=True,
                       color=COLORS['legitimate'], label='Legit')
        axes[idx].hist(df[df['Class'] == 1][col], bins=50, alpha=0.6, density=True,
                       color=COLORS['fraud'], label='Fraud')
        axes[idx].set_title(col, fontsize=10, fontweight='bold')
        axes[idx].legend(fontsize=7)
        axes[idx].tick_params(labelsize=7)
    
    plt.suptitle('All PCA Feature Distributions by Class', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(fig_dir, '06_all_features.png'), dpi=150, bbox_inches='tight')
    plt.close()


def compute_statistical_summary(df: pd.DataFrame) -> Dict:
    """Compute statistical tests between fraud and non-fraud groups."""
    from scipy import stats
    
    pca_cols = [f'V{i}' for i in range(1, 29)] + ['Amount']
    fraud = df[df['Class'] == 1]
    legit = df[df['Class'] == 0]
    
    significant_features = []
    for col in pca_cols:
        t_stat, p_val = stats.ttest_ind(fraud[col], legit[col], equal_var=False)
        if p_val < 0.05:
            significant_features.append({'feature': col, 't_stat': float(t_stat), 'p_value': float(p_val)})
    
    significant_features.sort(key=lambda x: abs(x['t_stat']), reverse=True)
    
    logger.info(f"Found {len(significant_features)}/{len(pca_cols)} features with "
                f"statistically significant differences (p < 0.05)")
    
    return {
        'n_significant': len(significant_features),
        'top_5_features': significant_features[:5],
        'total_tested': len(pca_cols)
    }


if __name__ == "__main__":
    from data_loader import load_data, load_config
    config = load_config()
    df = load_data(config=config)
    results = run_full_eda(df)
    print("\nEDA Results Summary:")
    for key, value in results.items():
        print(f"  {key}: {value}")
