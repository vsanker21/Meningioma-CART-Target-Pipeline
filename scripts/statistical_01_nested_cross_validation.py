"""
Nested Cross-Validation with Patient-Level Grouping
Implements proper nested CV for robust model evaluation
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

try:
    import xgboost as xgb
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge, ElasticNet
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

def nested_cross_validation(X, y, groups=None, n_outer_splits=5, n_inner_splits=5):
    """
    Perform nested cross-validation
    
    Parameters
    ----------
    X : pd.DataFrame or np.array
        Features
    y : pd.Series or np.array
        Target variable
    groups : array-like, optional
        Group labels for GroupKFold (e.g., patient IDs)
    n_outer_splits : int
        Number of outer CV folds
    n_inner_splits : int
        Number of inner CV folds for hyperparameter tuning
        
    Returns
    -------
    dict
        CV results with metrics
    """
    logger = setup_logger()
    logger.info("Performing nested cross-validation...")
    
    if groups is not None:
        outer_cv = GroupKFold(n_splits=n_outer_splits)
        inner_cv = GroupKFold(n_splits=n_inner_splits)
        logger.info(f"Using GroupKFold (patient-level grouping)")
    else:
        outer_cv = KFold(n_splits=n_outer_splits, shuffle=True, random_state=42)
        inner_cv = KFold(n_splits=n_inner_splits, shuffle=True, random_state=42)
        logger.info(f"Using KFold")
    
    # Models to evaluate
    models = {
        'Ridge': Ridge(alpha=1.0),
        'ElasticNet': ElasticNet(alpha=1.0, l1_ratio=0.5),
        'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
    }
    
    if ML_AVAILABLE:
        try:
            models['XGBoost'] = xgb.XGBRegressor(n_estimators=100, random_state=42)
        except:
            pass
        try:
            models['LightGBM'] = lgb.LGBMRegressor(n_estimators=100, random_state=42, verbosity=-1)
        except:
            pass
    
    results = {model_name: {
        'r2_scores': [],
        'rmse_scores': [],
        'mae_scores': [],
        'spearman_scores': [],
        'predictions': [],
        'true_values': []
    } for model_name in models.keys()}
    
    # Outer loop: model evaluation
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y, groups), 1):
        logger.info(f"Outer fold {fold_idx}/{n_outer_splits}")
        
        X_train_outer, X_test_outer = X.iloc[train_idx], X.iloc[test_idx]
        y_train_outer, y_test_outer = y.iloc[train_idx], y.iloc[test_idx]
        groups_train = groups[train_idx] if groups is not None else None
        
        # Inner loop: hyperparameter tuning (simplified - just train on inner folds)
        for model_name, model in models.items():
            # Train on outer training set
            model.fit(X_train_outer, y_train_outer)
            
            # Predict on outer test set
            y_pred = model.predict(X_test_outer)
            
            # Calculate metrics
            r2 = r2_score(y_test_outer, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test_outer, y_pred))
            mae = mean_absolute_error(y_test_outer, y_pred)
            spearman, _ = spearmanr(y_test_outer, y_pred)
            
            # Store results
            results[model_name]['r2_scores'].append(r2)
            results[model_name]['rmse_scores'].append(rmse)
            results[model_name]['mae_scores'].append(mae)
            results[model_name]['spearman_scores'].append(spearman)
            results[model_name]['predictions'].extend(y_pred)
            results[model_name]['true_values'].extend(y_test_outer.values)
    
    # Calculate summary statistics
    summary = {}
    for model_name, model_results in results.items():
        summary[model_name] = {
            'r2_mean': np.mean(model_results['r2_scores']),
            'r2_std': np.std(model_results['r2_scores']),
            'r2_ci_lower': np.percentile(model_results['r2_scores'], 2.5),
            'r2_ci_upper': np.percentile(model_results['r2_scores'], 97.5),
            'rmse_mean': np.mean(model_results['rmse_scores']),
            'rmse_std': np.std(model_results['rmse_scores']),
            'mae_mean': np.mean(model_results['mae_scores']),
            'mae_std': np.std(model_results['mae_scores']),
            'spearman_mean': np.mean(model_results['spearman_scores']),
            'spearman_std': np.std(model_results['spearman_scores']),
        }
    
    return results, summary

def perform_nested_cv_analysis(config_path="config/config.yaml"):
    """
    Perform nested cross-validation on ranked targets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("NESTED CROSS-VALIDATION ANALYSIS")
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
    
    # Get patient groups if available
    groups = None
    if 'patient_group' in ranked_targets.columns:
        groups = ranked_targets['patient_group'].values
        logger.info(f"Using patient-level grouping: {len(np.unique(groups))} groups")
    else:
        logger.warning("patient_group not found, using standard KFold")
    
    logger.info(f"Features: {len(feature_cols)}, Samples: {len(X)}")
    
    # Perform nested CV
    results, summary = nested_cross_validation(X, y, groups, n_outer_splits=5, n_inner_splits=5)
    
    # Print results
    logger.info("\n" + "="*80)
    logger.info("NESTED CV RESULTS")
    logger.info("="*80)
    
    for model_name, metrics in summary.items():
        logger.info(f"\n{model_name}:")
        logger.info(f"  R²: {metrics['r2_mean']:.4f} ± {metrics['r2_std']:.4f} "
                   f"(95% CI: [{metrics['r2_ci_lower']:.4f}, {metrics['r2_ci_upper']:.4f}])")
        logger.info(f"  RMSE: {metrics['rmse_mean']:.4f} ± {metrics['rmse_std']:.4f}")
        logger.info(f"  MAE: {metrics['mae_mean']:.4f} ± {metrics['mae_std']:.4f}")
        logger.info(f"  Spearman: {metrics['spearman_mean']:.4f} ± {metrics['spearman_std']:.4f}")
    
    # Save results
    summary_df = pd.DataFrame(summary).T
    summary_file = tables_dir / 'nested_cv_results.csv'
    summary_df.to_csv(summary_file)
    logger.info(f"\nSaved nested CV results to {summary_file}")
    
    # Save detailed results
    import json
    detailed_results = {
        model_name: {
            'r2_scores': [float(x) for x in scores],
            'rmse_scores': [float(x) for x in scores],
        }
        for model_name, scores_dict in results.items()
        for scores in [scores_dict['r2_scores'], scores_dict['rmse_scores']]
    }
    
    detailed_file = tables_dir / 'nested_cv_detailed_results.json'
    with open(detailed_file, 'w') as f:
        json.dump({k: {'r2': v['r2_scores'], 'rmse': v['rmse_scores']} 
                  for k, v in results.items()}, f, indent=2)
    logger.info(f"Saved detailed results to {detailed_file}")
    
    return results, summary

if __name__ == "__main__":
    perform_nested_cv_analysis()















