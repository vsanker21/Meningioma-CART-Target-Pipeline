"""
Model Stability Analysis
Analyzes model stability across different data splits and conditions
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.model_selection import ShuffleSplit
from scipy.stats import spearmanr
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

try:
    import xgboost as xgb
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

def stability_analysis(X, y, n_splits=20, test_size=0.2, random_states=None):
    """
    Analyze model stability across multiple random splits
    """
    logger = setup_logger()
    logger.info(f"Analyzing model stability with {n_splits} random splits...")
    
    if random_states is None:
        random_states = list(range(42, 42 + n_splits))
    
    all_predictions = []
    all_ranks = []
    
    for i, rs in enumerate(random_states[:n_splits]):
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=rs)
        train_idx, test_idx = next(splitter.split(X, y))
        
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        if ML_AVAILABLE:
            model = xgb.XGBRegressor(n_estimators=100, random_state=rs)
        else:
            from sklearn.ensemble import RandomForestRegressor
            model = RandomForestRegressor(n_estimators=100, random_state=rs)
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Store predictions for test set
        test_predictions = pd.Series(y_pred, index=X_test.index)
        all_predictions.append(test_predictions)
        
        # Calculate ranks
        test_ranks = pd.Series(y_pred).rank(ascending=False)
        all_ranks.append(pd.Series(test_ranks.values, index=X_test.index))
    
    # Calculate stability metrics
    # 1. Rank correlation between splits
    rank_correlations = []
    for i in range(len(all_ranks)):
        for j in range(i+1, len(all_ranks)):
            # Find common indices
            common_idx = all_ranks[i].index.intersection(all_ranks[j].index)
            if len(common_idx) > 1:
                corr, _ = spearmanr(all_ranks[i][common_idx], all_ranks[j][common_idx])
                rank_correlations.append(corr)
    
    stability_metrics = {
        'mean_rank_correlation': np.mean(rank_correlations) if rank_correlations else 0,
        'std_rank_correlation': np.std(rank_correlations) if rank_correlations else 0,
        'min_rank_correlation': np.min(rank_correlations) if rank_correlations else 0,
        'max_rank_correlation': np.max(rank_correlations) if rank_correlations else 0,
    }
    
    logger.info(f"\nStability Metrics:")
    logger.info(f"  Mean rank correlation: {stability_metrics['mean_rank_correlation']:.4f} ± {stability_metrics['std_rank_correlation']:.4f}")
    logger.info(f"  Range: [{stability_metrics['min_rank_correlation']:.4f}, {stability_metrics['max_rank_correlation']:.4f}]")
    
    return stability_metrics

def perform_stability_analysis(config_path="config/config.yaml"):
    """
    Perform model stability analysis
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("MODEL STABILITY ANALYSIS")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    # Prepare features
    exclude_cols = ['combined_car_t_score', 'gene_name', 'gene_symbol', 'rank', 
                   'display_name', 'resolved_var_name']
    feature_cols = [col for col in ranked_targets.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols and not col.startswith('score_')]
    
    X = ranked_targets[feature_cols].fillna(0)
    y = ranked_targets['combined_car_t_score']
    
    logger.info(f"Features: {len(feature_cols)}, Samples: {len(X)}")
    
    # Perform stability analysis
    stability_metrics = stability_analysis(X, y, n_splits=20)
    
    # Save results
    import json
    stability_file = tables_dir / 'model_stability_analysis.json'
    stability_json = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                     for k, v in stability_metrics.items()}
    with open(stability_file, 'w') as f:
        json.dump(stability_json, f, indent=2)
    logger.info(f"\nSaved stability analysis to {stability_file}")
    
    return stability_metrics

if __name__ == "__main__":
    perform_stability_analysis()















