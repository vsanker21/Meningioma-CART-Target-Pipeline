"""
Ablation Studies
Tests importance of different feature groups and components
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

try:
    import xgboost as xgb
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

def ablation_study(X, y, feature_groups):
    """
    Perform ablation study by removing feature groups
    
    Parameters
    ----------
    X : pd.DataFrame
        All features
    y : pd.Series
        Target variable
    feature_groups : dict
        Dictionary mapping group names to feature column names
        
    Returns
    -------
    dict
        Ablation results
    """
    logger = setup_logger()
    logger.info("Performing ablation study...")
    
    # Baseline: all features
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    if ML_AVAILABLE:
        baseline_model = xgb.XGBRegressor(n_estimators=100, random_state=42)
    else:
        from sklearn.ensemble import RandomForestRegressor
        baseline_model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    baseline_model.fit(X_train, y_train)
    y_pred_baseline = baseline_model.predict(X_test)
    baseline_r2 = r2_score(y_test, y_pred_baseline)
    baseline_rmse = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
    
    logger.info(f"Baseline (all features): R² = {baseline_r2:.4f}, RMSE = {baseline_rmse:.4f}")
    
    results = {
        'baseline': {
            'r2': baseline_r2,
            'rmse': baseline_rmse,
            'features': len(X.columns)
        }
    }
    
    # Ablation: remove each feature group
    for group_name, group_features in feature_groups.items():
        # Get features to keep
        features_to_remove = [f for f in group_features if f in X.columns]
        if not features_to_remove:
            continue
        
        X_ablated = X.drop(columns=features_to_remove)
        
        if len(X_ablated.columns) == 0:
            logger.warning(f"Skipping {group_name}: would remove all features")
            continue
        
        X_train_abl, X_test_abl, _, _ = train_test_split(X_ablated, y, test_size=0.2, random_state=42)
        
        if ML_AVAILABLE:
            model_abl = xgb.XGBRegressor(n_estimators=100, random_state=42)
        else:
            from sklearn.ensemble import RandomForestRegressor
            model_abl = RandomForestRegressor(n_estimators=100, random_state=42)
        
        model_abl.fit(X_train_abl, y_train)
        y_pred_abl = model_abl.predict(X_test_abl)
        
        r2_abl = r2_score(y_test, y_pred_abl)
        rmse_abl = np.sqrt(mean_squared_error(y_test, y_pred_abl))
        
        r2_drop = baseline_r2 - r2_abl
        rmse_increase = rmse_abl - baseline_rmse
        
        results[group_name] = {
            'r2': r2_abl,
            'rmse': rmse_abl,
            'r2_drop': r2_drop,
            'rmse_increase': rmse_increase,
            'features_removed': len(features_to_remove),
            'features_remaining': len(X_ablated.columns)
        }
        
        logger.info(f"Without {group_name} ({len(features_to_remove)} features): "
                   f"R² = {r2_abl:.4f} (Δ = {r2_drop:.4f}), "
                   f"RMSE = {rmse_abl:.4f} (Δ = {rmse_increase:.4f})")
    
    return results

def perform_ablation_studies(config_path="config/config.yaml"):
    """
    Perform ablation studies on feature groups
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("ABLATION STUDIES")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    # Prepare features
    exclude_cols = ['combined_car_t_score', 'gene_name', 'gene_symbol', 'rank', 
                   'display_name', 'resolved_var_name']
    all_features = [col for col in ranked_targets.select_dtypes(include=[np.number]).columns 
                   if col not in exclude_cols and not col.startswith('score_')]
    
    X = ranked_targets[all_features].fillna(0)
    y = ranked_targets['combined_car_t_score']
    
    # Define feature groups
    feature_groups = {
        'GNN_features': [col for col in all_features if 'gnn' in col.lower()],
        'UniProt_features': [col for col in all_features if any(x in col.lower() for x in ['uniprot', 'signal', 'extracellular', 'glycosylation', 'disulfide'])],
        'STRING_PPI_features': [col for col in all_features if 'ppi' in col.lower()],
        'Pathway_features': [col for col in all_features if 'pathway' in col.lower()],
        'Immunogenicity_features': [col for col in all_features if any(x in col.lower() for x in ['immunogenicity', 'mhc', 'epitope'])],
        'Expression_pattern_features': [col for col in all_features if any(x in col.lower() for x in ['heterogeneity', 'cv'])],
        'HPA_features': [col for col in all_features if 'hpa' in col.lower()],
        'GTEx_features': [col for col in all_features if 'gtex' in col.lower()],
        'Expression_features': [col for col in all_features if any(x in col.lower() for x in ['expr', 'expression', 'mean', 'median', 'pct'])],
    }
    
    # Remove empty groups
    feature_groups = {k: v for k, v in feature_groups.items() if v}
    
    logger.info(f"Feature groups for ablation:")
    for group_name, group_features in feature_groups.items():
        logger.info(f"  {group_name}: {len(group_features)} features")
    
    # Perform ablation
    results = ablation_study(X, y, feature_groups)
    
    # Save results
    import json
    results_file = tables_dir / 'ablation_study_results.json'
    
    # Convert numpy types
    results_json = {}
    for k, v in results.items():
        if isinstance(v, dict):
            results_json[k] = {k2: float(v2) if isinstance(v2, (np.integer, np.floating)) else v2 
                             for k2, v2 in v.items()}
        else:
            results_json[k] = float(v) if isinstance(v, (np.integer, np.floating)) else v
    
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    logger.info(f"\nSaved ablation results to {results_file}")
    
    # Create summary table
    summary_df = pd.DataFrame(results).T
    summary_file = tables_dir / 'ablation_study_summary.csv'
    summary_df.to_csv(summary_file)
    logger.info(f"Saved ablation summary to {summary_file}")
    
    return results

if __name__ == "__main__":
    perform_ablation_studies()















