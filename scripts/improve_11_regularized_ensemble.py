"""
Improve Ensemble Methods with Regularization
Prevents single model from dominating, ensures all components contribute
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from scipy.optimize import minimize, LinearConstraint
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def calculate_regularized_ensemble_weights(scores_df, target_col='original_score', 
                                         alpha=1.0, min_weight=0.05):
    """
    Calculate ensemble weights with L2 regularization
    Prevents single model from dominating
    
    Parameters
    ----------
    scores_df : pd.DataFrame
        Combined scores from all methods
    target_col : str
        Target variable
    alpha : float
        Regularization strength (higher = more regularization)
    min_weight : float
        Minimum weight for each method (ensures all contribute)
        
    Returns
    -------
    dict
        Regularized weights
    """
    logger = setup_logger()
    logger.info("Calculating regularized ensemble weights...")
    
    feature_cols = [c for c in scores_df.columns 
                   if c not in ['gene_name', target_col] and 'score' in c.lower()]
    
    if len(feature_cols) == 0:
        return {}
    
    X = scores_df[feature_cols].fillna(0).values
    y = scores_df[target_col].values
    
    # Normalize features
    X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-6)
    
    # Use Ridge regression with regularization
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_norm, y)
    
    # Get weights
    weights = ridge.coef_
    
    # Apply minimum weight constraint
    weights = np.maximum(weights, min_weight)
    
    # Normalize to sum to 1
    weights = weights / weights.sum()
    
    weights_dict = dict(zip(feature_cols, weights))
    
    logger.info("Regularized ensemble weights:")
    for method, weight in weights_dict.items():
        logger.info(f"  {method}: {weight:.4f} ({weight*100:.1f}%)")
    
    return weights_dict

def calculate_dynamic_ensemble_weights(scores_df, target_col='original_score'):
    """
    Calculate dynamic ensemble weights based on prediction confidence
    Different weights for different target types
    """
    logger = setup_logger()
    logger.info("Calculating dynamic ensemble weights...")
    
    feature_cols = [c for c in scores_df.columns 
                   if c not in ['gene_name', target_col] and 'score' in c.lower()]
    
    if len(feature_cols) == 0:
        return {}
    
    X = scores_df[feature_cols].fillna(0).values
    y = scores_df[target_col].values
    
    # Normalize features
    X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-6)
    
    # Calculate weights for different score ranges
    # High scores: favor ML
    # Medium scores: balanced
    # Low scores: favor network/original
    
    high_score_mask = y >= np.percentile(y, 75)
    medium_score_mask = (y >= np.percentile(y, 25)) & (y < np.percentile(y, 75))
    low_score_mask = y < np.percentile(y, 25)
    
    weights_dict = {}
    
    # For high scores
    if high_score_mask.sum() > 0:
        ridge_high = Ridge(alpha=0.5)
        ridge_high.fit(X_norm[high_score_mask], y[high_score_mask])
        weights_high = ridge_high.coef_
        weights_high = np.maximum(weights_high, 0.1)
        weights_high = weights_high / weights_high.sum()
        weights_dict['high_scores'] = dict(zip(feature_cols, weights_high))
    
    # For medium scores
    if medium_score_mask.sum() > 0:
        ridge_med = Ridge(alpha=1.0)
        ridge_med.fit(X_norm[medium_score_mask], y[medium_score_mask])
        weights_med = ridge_med.coef_
        weights_med = np.maximum(weights_med, 0.15)
        weights_med = weights_med / weights_med.sum()
        weights_dict['medium_scores'] = dict(zip(feature_cols, weights_med))
    
    # For low scores
    if low_score_mask.sum() > 0:
        ridge_low = Ridge(alpha=2.0)
        ridge_low.fit(X_norm[low_score_mask], y[low_score_mask])
        weights_low = ridge_low.coef_
        weights_low = np.maximum(weights_low, 0.2)
        weights_low = weights_low / weights_low.sum()
        weights_dict['low_scores'] = dict(zip(feature_cols, weights_low))
    
    logger.info("Dynamic ensemble weights calculated for different score ranges")
    
    return weights_dict

def improve_ensemble_methods(config_path="config/config.yaml"):
    """
    Improve ensemble methods with regularization
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("IMPROVING ENSEMBLE METHODS WITH REGULARIZATION")
    logger.info("="*80)
    
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load scores
    import importlib.util
    ensemble_module_path = project_root_path / 'scripts' / '13_ensemble_meta_learning.py'
    spec = importlib.util.spec_from_file_location("ensemble_meta_learning", ensemble_module_path)
    ensemble_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ensemble_module)
    scores_df = ensemble_module.load_all_scores(config)
    
    if len(scores_df) == 0:
        logger.error("No scores to combine")
        return
    
    # Calculate regularized weights
    regularized_weights = calculate_regularized_ensemble_weights(
        scores_df, 
        alpha=1.0,  # Regularization strength
        min_weight=0.05  # Minimum 5% for each method
    )
    
    # Calculate dynamic weights
    dynamic_weights = calculate_dynamic_ensemble_weights(scores_df)
    
    # Save regularized weights
    if regularized_weights:
        weights_df = pd.DataFrame({
            'method': list(regularized_weights.keys()),
            'weight': list(regularized_weights.values())
        })
        weights_file = tables_dir / 'regularized_ensemble_weights.csv'
        weights_df.to_csv(weights_file, index=False)
        logger.info(f"\nSaved regularized weights: {weights_file}")
    
    # Save dynamic weights
    if dynamic_weights:
        dynamic_df = pd.DataFrame(dynamic_weights)
        dynamic_file = tables_dir / 'dynamic_ensemble_weights.csv'
        dynamic_df.to_csv(dynamic_file, index=False)
        logger.info(f"Saved dynamic weights: {dynamic_file}")
    
    logger.info("\n[OK] Improved ensemble methods implemented")
    logger.info("  - Regularized weights (L2 regularization)")
    logger.info("  - Dynamic weights (different for different score ranges)")
    logger.info("  - Minimum weight constraints (ensures all methods contribute)")

if __name__ == "__main__":
    improve_ensemble_methods()

