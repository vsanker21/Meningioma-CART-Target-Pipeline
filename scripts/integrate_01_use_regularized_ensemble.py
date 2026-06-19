"""
Update ensemble meta-learning to use regularized weights instead of optimal weights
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

def update_ensemble_to_use_regularized_weights(config_path="config/config.yaml"):
    """
    Update ensemble meta-learning to use regularized weights
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("UPDATING ENSEMBLE TO USE REGULARIZED WEIGHTS")
    logger.info("="*80)
    
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load regularized weights
    reg_weights_file = tables_dir / 'regularized_ensemble_weights.csv'
    if not reg_weights_file.exists():
        logger.error("Regularized weights file not found. Run improve_11_regularized_ensemble.py first.")
        return
    
    reg_weights_df = pd.read_csv(reg_weights_file)
    reg_weights = dict(zip(reg_weights_df['method'], reg_weights_df['weight']))
    
    logger.info("Using regularized ensemble weights:")
    for method, weight in reg_weights.items():
        logger.info(f"  {method}: {weight:.4f} ({weight*100:.1f}%)")
    
    # Load all scores
    import importlib.util
    ensemble_module_path = project_root_path / 'scripts' / '13_ensemble_meta_learning.py'
    spec = importlib.util.spec_from_file_location("ensemble_meta_learning", ensemble_module_path)
    ensemble_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ensemble_module)
    
    scores_df = ensemble_module.load_all_scores(config)
    
    if len(scores_df) == 0:
        logger.error("No scores to combine")
        return
    
    # Generate ensemble predictions using regularized weights
    feature_cols = [c for c in scores_df.columns 
                   if c not in ['gene_name', 'original_score'] and 'score' in c.lower()]
    
    if len(feature_cols) == 0:
        logger.warning("No features for ensemble")
        return
    
    X = scores_df[feature_cols].fillna(0)
    
    # Normalize features
    X_norm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-6)
    
    # Calculate weighted ensemble using regularized weights
    weighted_sum = np.zeros(len(scores_df))
    for col in feature_cols:
        if col in reg_weights:
            weight = reg_weights[col]
            col_values = X_norm[col].values
            weighted_sum += col_values * weight
    
    scores_df['regularized_ensemble_score'] = weighted_sum * 100  # Scale to 0-100
    
    # Rank by regularized ensemble score
    scores_df['regularized_ensemble_rank'] = scores_df['regularized_ensemble_score'].rank(ascending=False)
    
    # Save results
    output_file = tables_dir / 'final_ensemble_ranked_targets_regularized.csv'
    scores_df.to_csv(output_file, index=False)
    logger.info(f"\nRegularized ensemble rankings saved to {output_file}")
    
    # Display top targets
    top_ensemble = scores_df.nlargest(10, 'regularized_ensemble_score')
    logger.info("\n=== TOP 10 REGULARIZED ENSEMBLE-RANKED TARGETS ===\n")
    for idx, (_, row) in enumerate(top_ensemble.iterrows(), 1):
        logger.info(f"{idx}. {row['gene_name']}")
        logger.info(f"   Regularized Ensemble Score: {row['regularized_ensemble_score']:.2f}")
        logger.info(f"   Original: {row.get('original_score', 0):.2f}, "
                   f"ML: {row.get('ml_predicted_score', 0):.2f}, "
                   f"Network: {row.get('network_score', 0):.2f}")
        logger.info("")
    
    # Update optimal_ensemble_weights.csv to use regularized weights
    weights_file = tables_dir / 'optimal_ensemble_weights.csv'
    reg_weights_df.to_csv(weights_file, index=False)
    logger.info(f"Updated optimal_ensemble_weights.csv with regularized weights")
    
    logger.info("\n[OK] Ensemble now uses regularized weights")

if __name__ == "__main__":
    update_ensemble_to_use_regularized_weights()















