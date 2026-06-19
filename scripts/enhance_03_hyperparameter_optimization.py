"""
Comprehensive Hyperparameter Optimization
Optimizes hyperparameters for all models
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

try:
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge, ElasticNet
    import xgboost as xgb
    import lightgbm as lgb
    OPTIMIZATION_AVAILABLE = True
except ImportError:
    OPTIMIZATION_AVAILABLE = False

def optimize_all_hyperparameters(config_path="config/config.yaml"):
    """
    Optimize hyperparameters for all models
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("COMPREHENSIVE HYPERPARAMETER OPTIMIZATION")
    logger.info("="*80)
    
    if not OPTIMIZATION_AVAILABLE:
        logger.error("Required packages not available")
        return
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    # Prepare features
    exclude_cols = ['combined_car_t_score', 'gene_name', 'gene_symbol', 'rank', 
                   'patient_group', 'display_name', 'resolved_var_name']
    feature_cols = [col for col in ranked_targets.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols and not col.startswith('score_')]
    
    X = ranked_targets[feature_cols].fillna(0)
    y = ranked_targets['combined_car_t_score']
    
    logger.info(f"Optimizing hyperparameters with {len(feature_cols)} features on {len(X)} samples")
    
    results = {}
    
    # 1. Ridge Regression
    logger.info("\n1. Optimizing Ridge Regression...")
    ridge_params = {
        'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]
    }
    ridge_gs = GridSearchCV(Ridge(), ridge_params, cv=5, scoring='r2', n_jobs=-1)
    ridge_gs.fit(X, y)
    results['ridge'] = {
        'best_params': ridge_gs.best_params_,
        'best_score': ridge_gs.best_score_
    }
    logger.info(f"  Best alpha: {ridge_gs.best_params_['alpha']}, R²: {ridge_gs.best_score_:.4f}")
    
    # 2. Elastic Net
    logger.info("\n2. Optimizing Elastic Net...")
    enet_params = {
        'alpha': [0.1, 1.0, 10.0],
        'l1_ratio': [0.1, 0.5, 0.7, 0.9]
    }
    enet_gs = GridSearchCV(ElasticNet(), enet_params, cv=5, scoring='r2', n_jobs=-1)
    enet_gs.fit(X, y)
    results['elastic_net'] = {
        'best_params': enet_gs.best_params_,
        'best_score': enet_gs.best_score_
    }
    logger.info(f"  Best params: {enet_gs.best_params_}, R²: {enet_gs.best_score_:.4f}")
    
    # 3. Random Forest
    logger.info("\n3. Optimizing Random Forest...")
    rf_params = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 20, None],
        'min_samples_split': [2, 5, 10]
    }
    rf_gs = RandomizedSearchCV(RandomForestRegressor(), rf_params, n_iter=20, cv=5, scoring='r2', n_jobs=-1, random_state=42)
    rf_gs.fit(X, y)
    results['random_forest'] = {
        'best_params': rf_gs.best_params_,
        'best_score': rf_gs.best_score_
    }
    logger.info(f"  Best params: {rf_gs.best_params_}, R²: {rf_gs.best_score_:.4f}")
    
    # 4. XGBoost
    logger.info("\n4. Optimizing XGBoost...")
    xgb_params = {
        'n_estimators': [100, 200, 500],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }
    xgb_gs = RandomizedSearchCV(xgb.XGBRegressor(), xgb_params, n_iter=20, cv=5, scoring='r2', n_jobs=-1, random_state=42)
    xgb_gs.fit(X, y)
    results['xgboost'] = {
        'best_params': xgb_gs.best_params_,
        'best_score': xgb_gs.best_score_
    }
    logger.info(f"  Best params: {xgb_gs.best_params_}, R²: {xgb_gs.best_score_:.4f}")
    
    # Save results
    import json
    results_file = tables_dir / 'hyperparameter_optimization_results.json'
    # Convert numpy types to Python types for JSON
    results_json = {}
    for model, data in results.items():
        results_json[model] = {
            'best_params': {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                          for k, v in data['best_params'].items()},
            'best_score': float(data['best_score'])
        }
    
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    logger.info(f"\nSaved optimization results to {results_file}")
    
    logger.info("\n[OK] Hyperparameter optimization complete")
    logger.info("  Best model: " + max(results.items(), key=lambda x: x[1]['best_score'])[0])

if __name__ == "__main__":
    optimize_all_hyperparameters()















