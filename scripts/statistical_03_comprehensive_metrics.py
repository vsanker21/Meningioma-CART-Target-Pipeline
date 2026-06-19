"""
Comprehensive Performance Metrics
Calculates all standard ML metrics for publication
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    explained_variance_score, max_error, median_absolute_error
)
from scipy.stats import spearmanr, pearsonr
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def calculate_comprehensive_metrics(y_true, y_pred):
    """
    Calculate comprehensive performance metrics
    """
    metrics = {
        'r2': r2_score(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mae': mean_absolute_error(y_true, y_pred),
        'explained_variance': explained_variance_score(y_true, y_pred),
        'max_error': max_error(y_true, y_pred),
        'median_ae': median_absolute_error(y_true, y_pred),
        'pearson_r': pearsonr(y_true, y_pred)[0],
        'pearson_p': pearsonr(y_true, y_pred)[1],
        'spearman_r': spearmanr(y_true, y_pred)[0],
        'spearman_p': spearmanr(y_true, y_pred)[1],
    }
    
    # Additional metrics
    metrics['mape'] = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100  # Mean absolute percentage error
    metrics['correlation'] = np.corrcoef(y_true, y_pred)[0, 1]
    
    return metrics

def calculate_precision_recall_at_k(ranked_targets, known_targets_set, k_values=[5, 10, 20, 50]):
    """
    Calculate precision and recall at K
    """
    if 'gene_symbol' not in ranked_targets.columns:
        return {}
    
    results = {}
    for k in k_values:
        top_k = ranked_targets.head(k)
        known_in_top_k = top_k['gene_symbol'].isin(known_targets_set).sum()
        
        precision_k = known_in_top_k / k if k > 0 else 0
        recall_k = known_in_top_k / len(known_targets_set) if len(known_targets_set) > 0 else 0
        
        results[f'precision_at_{k}'] = precision_k
        results[f'recall_at_{k}'] = recall_k
        results[f'known_targets_at_{k}'] = known_in_top_k
    
    return results

def perform_comprehensive_metrics_analysis(config_path="config/config.yaml"):
    """
    Calculate comprehensive performance metrics
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("COMPREHENSIVE PERFORMANCE METRICS")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    ml_results = pd.read_csv(tables_dir / 'ml_prioritized_targets.csv')
    
    # Merge ML predictions
    if 'ml_predicted_score' in ml_results.columns:
        ranked_targets = ranked_targets.merge(
            ml_results[['gene_name', 'ml_predicted_score']],
            on='gene_name',
            how='left'
        )
    
    # Calculate metrics for ML predictions
    if 'ml_predicted_score' in ranked_targets.columns and 'combined_car_t_score' in ranked_targets.columns:
        y_true = ranked_targets['combined_car_t_score'].values
        y_pred = ranked_targets['ml_predicted_score'].fillna(0).values
        
        metrics = calculate_comprehensive_metrics(y_true, y_pred)
        
        logger.info("\nML Model Performance Metrics:")
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, float):
                logger.info(f"  {metric_name}: {metric_value:.4f}")
            else:
                logger.info(f"  {metric_name}: {metric_value}")
    
    # Calculate precision/recall at K
    known_targets_set = {
        'CD19', 'BCMA', 'CD22', 'CD20', 'CD33', 'CD123', 'CD70', 
        'HER2', 'GD2', 'EGFRvIII', 'IL13Rα2', 'B7-H3', 'MUC1', 'PSMA', 'Mesothelin'
    }
    
    precision_recall = calculate_precision_recall_at_k(ranked_targets, known_targets_set)
    
    logger.info("\nPrecision/Recall at K:")
    for metric_name, metric_value in precision_recall.items():
        logger.info(f"  {metric_name}: {metric_value:.4f}")
    
    # Save results
    all_metrics = {**metrics, **precision_recall} if 'metrics' in locals() else precision_recall
    
    import json
    metrics_file = tables_dir / 'comprehensive_metrics.json'
    metrics_json = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                   for k, v in all_metrics.items()}
    with open(metrics_file, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    logger.info(f"\nSaved comprehensive metrics to {metrics_file}")
    
    return all_metrics

if __name__ == "__main__":
    perform_comprehensive_metrics_analysis()















