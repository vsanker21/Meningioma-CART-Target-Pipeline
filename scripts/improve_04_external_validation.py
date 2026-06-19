"""
External Validation Against Known CAR-T Targets
Compares predictions with known CAR-T targets (CD19, BCMA, etc.)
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

# Known CAR-T targets from literature
KNOWN_CAR_T_TARGETS = {
    'CD19': {'cancer': 'B-cell malignancies', 'status': 'FDA approved'},
    'BCMA': {'cancer': 'Multiple myeloma', 'status': 'FDA approved'},
    'CD22': {'cancer': 'B-cell malignancies', 'status': 'Clinical trials'},
    'CD20': {'cancer': 'B-cell malignancies', 'status': 'Clinical trials'},
    'CD33': {'cancer': 'AML', 'status': 'Clinical trials'},
    'CD123': {'cancer': 'AML', 'status': 'Clinical trials'},
    'CD70': {'cancer': 'Renal cell carcinoma', 'status': 'Clinical trials'},
    'HER2': {'cancer': 'Solid tumors', 'status': 'Clinical trials'},
    'GD2': {'cancer': 'Neuroblastoma', 'status': 'Clinical trials'},
    'EGFRvIII': {'cancer': 'Glioblastoma', 'status': 'Clinical trials'},
    'IL13Rα2': {'cancer': 'Glioblastoma', 'status': 'Clinical trials'},
    'B7-H3': {'cancer': 'Solid tumors', 'status': 'Clinical trials'},
    'MUC1': {'cancer': 'Solid tumors', 'status': 'Clinical trials'},
    'PSMA': {'cancer': 'Prostate cancer', 'status': 'Clinical trials'},
    'Mesothelin': {'cancer': 'Mesothelioma', 'status': 'Clinical trials'},
}

def validate_against_known_targets(ranked_targets, config):
    """
    Validate predictions against known CAR-T targets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("EXTERNAL VALIDATION AGAINST KNOWN CAR-T TARGETS")
    logger.info("="*80)
    
    # Create gene symbol to known target mapping
    known_symbols = set(KNOWN_CAR_T_TARGETS.keys())
    
    # Check if any predicted targets match known targets
    if 'gene_symbol' not in ranked_targets.columns:
        logger.warning("gene_symbol column not found, cannot validate")
        return ranked_targets
    
    # Add validation columns
    ranked_targets['is_known_car_t_target'] = ranked_targets['gene_symbol'].isin(known_symbols)
    ranked_targets['known_target_status'] = ranked_targets['gene_symbol'].map(
        lambda x: KNOWN_CAR_T_TARGETS.get(x, {}).get('status', 'Unknown')
    )
    ranked_targets['known_target_cancer'] = ranked_targets['gene_symbol'].map(
        lambda x: KNOWN_CAR_T_TARGETS.get(x, {}).get('cancer', '')
    )
    
    # Statistics
    n_known = ranked_targets['is_known_car_t_target'].sum()
    logger.info(f"\nFound {n_known} known CAR-T targets in predictions:")
    
    known_targets = ranked_targets[ranked_targets['is_known_car_t_target']]
    if len(known_targets) > 0:
        for _, row in known_targets.iterrows():
            logger.info(f"  {row['gene_symbol']}: Rank {row.get('rank', 'N/A')}, Score {row.get('combined_car_t_score', 0):.2f}, Status: {row['known_target_status']}")
    
    # Calculate validation metrics
    top_10 = ranked_targets.head(10)
    top_10_known = top_10['is_known_car_t_target'].sum()
    
    top_20 = ranked_targets.head(20)
    top_20_known = top_20['is_known_car_t_target'].sum()
    
    logger.info(f"\nValidation Metrics:")
    logger.info(f"  Known targets in top 10: {top_10_known}/10")
    logger.info(f"  Known targets in top 20: {top_20_known}/20")
    logger.info(f"  Total known targets found: {n_known}/{len(KNOWN_CAR_T_TARGETS)}")
    
    # Calculate precision@K
    for k in [10, 20, 50]:
        top_k = ranked_targets.head(k)
        precision_k = top_k['is_known_car_t_target'].sum() / k
        logger.info(f"  Precision@{k}: {precision_k:.2%}")
    
    # Save validation results
    project_root_path = Path(config.get('project_root', Path(__file__).parent.parent.parent))
    tables_dir = project_root_path / config['output']['tables_dir']
    validation_file = tables_dir / 'external_validation_results.csv'
    
    validation_results = {
        'metric': ['known_targets_in_top10', 'known_targets_in_top20', 'total_known_found', 
                   'precision_at_10', 'precision_at_20', 'precision_at_50'],
        'value': [top_10_known, top_20_known, n_known,
                 top_10['is_known_car_t_target'].sum() / 10,
                 top_20['is_known_car_t_target'].sum() / 20,
                 ranked_targets.head(50)['is_known_car_t_target'].sum() / 50]
    }
    
    pd.DataFrame(validation_results).to_csv(validation_file, index=False)
    logger.info(f"\nSaved validation results: {validation_file}")
    
    return ranked_targets

if __name__ == "__main__":
    config = load_config()
    project_root = Path(config.get('project_root', project_root))
    ranked_file = project_root / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    
    if ranked_file.exists():
        ranked_targets = pd.read_csv(ranked_file)
        ranked_targets = validate_against_known_targets(ranked_targets, config)
        ranked_targets.to_csv(ranked_file, index=False)
        print("\n[OK] External validation complete")
    else:
        print(f"Ranked targets file not found: {ranked_file}")

