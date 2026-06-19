"""
Bootstrap Analysis with Confidence Intervals
Performs bootstrap resampling for robust statistics
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
from tqdm import tqdm
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

try:
    import xgboost as xgb
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

def bootstrap_analysis(X, y, n_bootstrap=1000, random_state=42):
    """
    Perform bootstrap analysis
    
    Parameters
    ----------
    X : pd.DataFrame
        Features
    y : pd.Series
        Target variable
    n_bootstrap : int
        Number of bootstrap resamples
    random_state : int
        Random seed
        
    Returns
    -------
    dict
        Bootstrap results with confidence intervals
    """
    logger = setup_logger()
    logger.info(f"Performing bootstrap analysis with {n_bootstrap} resamples...")
    
    np.random.seed(random_state)
    
    # Train model on full data
    if ML_AVAILABLE:
        model = xgb.XGBRegressor(n_estimators=100, random_state=random_state)
    else:
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=100, random_state=random_state)
    
    model.fit(X, y)
    y_pred_full = model.predict(X)
    
    # Bootstrap metrics
    bootstrap_r2 = []
    bootstrap_rmse = []
    bootstrap_mae = []
    bootstrap_spearman = []
    bootstrap_top_targets = []
    
    n_samples = len(X)
    
    for i in tqdm(range(n_bootstrap), desc="Bootstrap"):
        # Resample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        X_boot = X.iloc[indices]
        y_boot = y.iloc[indices]
        
        # Train model
        model_boot = type(model)(**model.get_params())
        model_boot.fit(X_boot, y_boot)
        
        # Predict on original data
        y_pred_boot = model_boot.predict(X)
        
        # Calculate metrics
        r2 = r2_score(y, y_pred_boot)
        rmse = np.sqrt(mean_squared_error(y, y_pred_boot))
        mae = mean_absolute_error(y, y_pred_boot)
        spearman, _ = spearmanr(y, y_pred_boot)
        
        bootstrap_r2.append(r2)
        bootstrap_rmse.append(rmse)
        bootstrap_mae.append(mae)
        bootstrap_spearman.append(spearman)
        
        # Get top 5 targets from bootstrap model
        feature_importance = model_boot.feature_importances_ if hasattr(model_boot, 'feature_importances_') else None
        if feature_importance is not None:
            top_features_idx = np.argsort(feature_importance)[-5:][::-1]
            top_targets = [X.columns[idx] for idx in top_features_idx]
            bootstrap_top_targets.append(top_targets)
    
    # Calculate confidence intervals
    results = {
        'r2': {
            'mean': np.mean(bootstrap_r2),
            'std': np.std(bootstrap_r2),
            'ci_95_lower': np.percentile(bootstrap_r2, 2.5),
            'ci_95_upper': np.percentile(bootstrap_r2, 97.5),
            'ci_99_lower': np.percentile(bootstrap_r2, 0.5),
            'ci_99_upper': np.percentile(bootstrap_r2, 99.5),
        },
        'rmse': {
            'mean': np.mean(bootstrap_rmse),
            'std': np.std(bootstrap_rmse),
            'ci_95_lower': np.percentile(bootstrap_rmse, 2.5),
            'ci_95_upper': np.percentile(bootstrap_rmse, 97.5),
        },
        'mae': {
            'mean': np.mean(bootstrap_mae),
            'std': np.std(bootstrap_mae),
            'ci_95_lower': np.percentile(bootstrap_mae, 2.5),
            'ci_95_upper': np.percentile(bootstrap_mae, 97.5),
        },
        'spearman': {
            'mean': np.mean(bootstrap_spearman),
            'std': np.std(bootstrap_spearman),
            'ci_95_lower': np.percentile(bootstrap_spearman, 2.5),
            'ci_95_upper': np.percentile(bootstrap_spearman, 97.5),
        },
    }
    
    # Top targets stability
    if bootstrap_top_targets:
        from collections import Counter
        all_targets = [target for targets in bootstrap_top_targets for target in targets]
        target_counts = Counter(all_targets)
        results['top_targets_stability'] = dict(target_counts.most_common(10))
    
    return results, bootstrap_r2, bootstrap_rmse

def perform_bootstrap_analysis(config_path="config/config.yaml"):
    """
    Perform bootstrap analysis on ranked targets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("BOOTSTRAP ANALYSIS")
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
    
    # Perform bootstrap
    results, bootstrap_r2, bootstrap_rmse = bootstrap_analysis(X, y, n_bootstrap=1000)
    
    # Print results
    logger.info("\n" + "="*80)
    logger.info("BOOTSTRAP RESULTS (1000 resamples)")
    logger.info("="*80)
    
    for metric_name, metric_results in results.items():
        if metric_name == 'top_targets_stability':
            continue
        logger.info(f"\n{metric_name.upper()}:")
        logger.info(f"  Mean: {metric_results['mean']:.4f} ± {metric_results['std']:.4f}")
        logger.info(f"  95% CI: [{metric_results['ci_95_lower']:.4f}, {metric_results['ci_95_upper']:.4f}]")
        if 'ci_99_lower' in metric_results:
            logger.info(f"  99% CI: [{metric_results['ci_99_lower']:.4f}, {metric_results['ci_99_upper']:.4f}]")
    
    if 'top_targets_stability' in results:
        logger.info("\nTop Targets Stability (frequency across bootstrap):")
        for target, count in list(results['top_targets_stability'].items())[:10]:
            logger.info(f"  {target}: {count}/1000 ({count/10:.1f}%)")
    
    # Save results
    import json
    results_file = tables_dir / 'bootstrap_analysis_results.json'
    # Convert numpy types to Python types
    results_json = {}
    for k, v in results.items():
        if isinstance(v, dict):
            results_json[k] = {k2: float(v2) if isinstance(v2, (np.integer, np.floating)) else v2 
                             for k2, v2 in v.items()}
        else:
            results_json[k] = v
    
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    logger.info(f"\nSaved bootstrap results to {results_file}")
    
    return results

if __name__ == "__main__":
    perform_bootstrap_analysis()















