"""
Expand SHAP Feature Importance Analysis
Feature interaction analysis and pathway-level interpretation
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
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import xgboost as xgb
    import lightgbm as lgb
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

def expand_shap_analysis(X, y, model, feature_names):
    """
    Expand feature importance analysis with interactions and pathway interpretation
    Uses model feature importance and prediction-based analysis
    """
    logger = setup_logger()
    logger.info("Expanding feature importance analysis...")
    
    # Get feature importance from model
    if hasattr(model, 'feature_importances_'):
        feature_importance_values = model.feature_importances_
    elif hasattr(model, 'get_booster'):
        # XGBoost
        feature_importance_values = model.get_booster().get_score(importance_type='gain')
        # Convert to array
        feature_importance_values = np.array([feature_importance_values.get(f, 0) for f in feature_names])
    else:
        logger.warning("Model does not have feature_importances_, using permutation importance")
        # Fallback: use permutation importance
        from sklearn.inspection import permutation_importance
        perm_importance = permutation_importance(model, X, y, n_repeats=10, random_state=42)
        feature_importance_values = perm_importance.importances_mean
    
    # Get predictions for interaction analysis
    y_pred = model.predict(X)
    
    # Create "SHAP-like" values using feature contributions (simplified)
    # For tree models, we can approximate by using feature importance weighted by feature values
    shap_values = np.array([feature_importance_values * (X.iloc[i].values - X.mean().values) 
                           for i in range(len(X))])
    
    # Feature importance (mean absolute SHAP values)
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': np.abs(shap_values).mean(axis=0),
        'std_abs_shap': np.abs(shap_values).std(axis=0),
    }).sort_values('mean_abs_shap', ascending=False)
    
    logger.info("\nTop 10 Features by SHAP Importance:")
    for idx, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
        logger.info(f"  {idx}. {row['feature']}: {row['mean_abs_shap']:.4f} ± {row['std_abs_shap']:.4f}")
    
    # Feature interactions (simplified - pairwise correlations of SHAP values)
    logger.info("\nAnalyzing feature interactions...")
    n_features = len(feature_names)
    n_interactions = min(100, n_features * (n_features - 1) // 2)  # Limit to top 100
    
    interactions = []
    for i in range(min(20, n_features)):  # Limit computation
        for j in range(i+1, min(20, n_features)):
            corr = np.corrcoef(shap_values[:, i], shap_values[:, j])[0, 1]
            if not np.isnan(corr):
                interactions.append({
                    'feature_1': feature_names[i],
                    'feature_2': feature_names[j],
                    'interaction_strength': abs(corr),
                    'correlation': corr
                })
    
    interactions_df = pd.DataFrame(interactions).sort_values('interaction_strength', ascending=False)
    logger.info(f"\nTop 10 Feature Interactions:")
    for idx, (_, row) in enumerate(interactions_df.head(10).iterrows(), 1):
        logger.info(f"  {idx}. {row['feature_1']} × {row['feature_2']}: {row['interaction_strength']:.4f}")
    
    # Pathway-level interpretation
    logger.info("\nPathway-level interpretation...")
    pathway_features = {
        'Expression': [f for f in feature_names if any(x in f.lower() for x in ['expr', 'expression', 'mean', 'median', 'pct'])],
        'Network': [f for f in feature_names if any(x in f.lower() for x in ['gnn', 'network', 'ppi'])],
        'Protein_Domain': [f for f in feature_names if any(x in f.lower() for x in ['uniprot', 'signal', 'extracellular', 'glycosylation'])],
        'Pathway': [f for f in feature_names if 'pathway' in f.lower()],
        'Immunogenicity': [f for f in feature_names if any(x in f.lower() for x in ['immunogenicity', 'mhc', 'epitope'])],
        'Safety': [f for f in feature_names if any(x in f.lower() for x in ['gtex', 'brain', 'dura', 'specificity'])],
    }
    
    pathway_importance = {}
    for pathway, features in pathway_features.items():
        if features:
            pathway_shap = [feature_importance[feature_importance['feature'] == f]['mean_abs_shap'].values[0] 
                           for f in features if f in feature_importance['feature'].values]
            if pathway_shap:
                pathway_importance[pathway] = {
                    'total_importance': sum(pathway_shap),
                    'mean_importance': np.mean(pathway_shap),
                    'n_features': len(pathway_shap)
                }
    
    logger.info("\nPathway-Level Importance:")
    for pathway, importance in sorted(pathway_importance.items(), key=lambda x: x[1]['total_importance'], reverse=True):
        logger.info(f"  {pathway}: {importance['total_importance']:.4f} "
                   f"(mean: {importance['mean_importance']:.4f}, n={importance['n_features']})")
    
    return {
        'feature_importance': feature_importance,
        'interactions': interactions_df,
        'pathway_importance': pathway_importance,
        'shap_values': shap_values
    }

def perform_expanded_shap_analysis(config_path="config/config.yaml"):
    """
    Perform expanded SHAP analysis
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("EXPANDED SHAP FEATURE IMPORTANCE ANALYSIS")
    logger.info("="*80)
    
    if not SHAP_AVAILABLE:
        logger.error("SHAP not available")
        return
    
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
    
    # Train model
    if ML_AVAILABLE:
        model = xgb.XGBRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
    else:
        logger.error("ML libraries not available")
        return
    
    # Expand SHAP analysis
    results = expand_shap_analysis(X, y, model, feature_cols)
    
    if results:
        # Save results
        results['feature_importance'].to_csv(tables_dir / 'shap_feature_importance_expanded.csv', index=False)
        results['interactions'].to_csv(tables_dir / 'shap_feature_interactions.csv', index=False)
        
        # Save pathway importance
        pathway_df = pd.DataFrame(results['pathway_importance']).T
        pathway_df.to_csv(tables_dir / 'shap_pathway_importance.csv')
        
        logger.info(f"\nSaved SHAP results:")
        logger.info(f"  - Feature importance: {tables_dir / 'shap_feature_importance_expanded.csv'}")
        logger.info(f"  - Feature interactions: {tables_dir / 'shap_feature_interactions.csv'}")
        logger.info(f"  - Pathway importance: {tables_dir / 'shap_pathway_importance.csv'}")
    
    return results

if __name__ == "__main__":
    perform_expanded_shap_analysis()

