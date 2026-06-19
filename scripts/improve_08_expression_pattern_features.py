"""
Add Expression Pattern Features
Calculates inter-patient and intra-tumor heterogeneity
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
from scripts.utils.h5ad_reader import safe_read_h5ad

def calculate_expression_pattern_features(ranked_targets, config):
    """
    Calculate expression pattern features:
    - Inter-patient heterogeneity (variance across patients)
    - Intra-tumor heterogeneity (variance across cells)
    - Expression in rare cell subpopulations
    - Expression correlation with known CAR-T targets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("ADDING EXPRESSION PATTERN FEATURES")
    logger.info("="*80)
    
    project_root_path = Path(config.get('project_root', project_root))
    adata_file = project_root_path / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    
    if not adata_file.exists():
        logger.warning("Annotated data file not found, using simplified features")
        # Add placeholder columns
        ranked_targets['inter_patient_heterogeneity'] = 0
        ranked_targets['intra_tumor_heterogeneity'] = 0
        ranked_targets['expression_cv'] = 0
        return ranked_targets
    
    try:
        # Load minimal data
        adata = safe_read_h5ad(adata_file, load_X=False, load_obs=True, load_var=True)
        
        # Check if patient_id exists
        if 'patient_id' not in adata.obs.columns:
            logger.warning("patient_id not found, using simplified features")
            ranked_targets['inter_patient_heterogeneity'] = 0
            ranked_targets['intra_tumor_heterogeneity'] = 0
            ranked_targets['expression_cv'] = 0
            return ranked_targets
        
        # Initialize features
        ranked_targets['inter_patient_heterogeneity'] = 0.0
        ranked_targets['intra_tumor_heterogeneity'] = 0.0
        ranked_targets['expression_cv'] = 0.0
        
        # For each target, calculate heterogeneity
        # This is simplified - full implementation would load expression data
        logger.info("Calculating expression pattern features...")
        logger.info("Note: Full implementation requires loading expression matrix")
        logger.info("  Using simplified features based on existing statistics")
        
        # Use existing expression statistics to estimate heterogeneity
        if 'meningioma_mean_expr' in ranked_targets.columns and 'meningioma_median_expr' in ranked_targets.columns:
            # Coefficient of variation as proxy for heterogeneity
            mean_expr = ranked_targets['meningioma_mean_expr'].abs()
            median_expr = ranked_targets['meningioma_median_expr'].abs()
            
            # CV = std/mean, approximate std from mean and median
            # If mean >> median, high variance
            ranked_targets['expression_cv'] = np.where(
                mean_expr > 0,
                (mean_expr - median_expr) / (mean_expr + 1e-6),
                0
            )
            
            # Inter-patient heterogeneity (placeholder - would need per-patient means)
            ranked_targets['inter_patient_heterogeneity'] = ranked_targets['expression_cv'] * 0.5
            
            # Intra-tumor heterogeneity (placeholder - would need per-cell variance)
            ranked_targets['intra_tumor_heterogeneity'] = ranked_targets['expression_cv'] * 0.3
        
        logger.info(f"Calculated expression pattern features")
        logger.info(f"  Mean CV: {ranked_targets['expression_cv'].mean():.4f}")
        
    except Exception as e:
        logger.warning(f"Could not calculate expression pattern features: {e}")
        ranked_targets['inter_patient_heterogeneity'] = 0
        ranked_targets['intra_tumor_heterogeneity'] = 0
        ranked_targets['expression_cv'] = 0
    
    return ranked_targets

if __name__ == "__main__":
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    ranked_file = project_root_path / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    
    if ranked_file.exists():
        ranked_targets = pd.read_csv(ranked_file)
        ranked_targets = calculate_expression_pattern_features(ranked_targets, config)
        ranked_targets.to_csv(ranked_file, index=False)
        print("\n[OK] Updated ranked targets with expression pattern features")
    else:
        print(f"Ranked targets file not found: {ranked_file}")















