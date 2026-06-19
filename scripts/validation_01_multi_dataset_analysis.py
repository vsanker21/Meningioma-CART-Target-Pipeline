"""
Multi-Dataset Validation
Find additional meningioma scRNA-seq datasets and perform cross-dataset validation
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

# Known meningioma scRNA-seq datasets (from literature search)
MENINGIOMA_DATASETS = {
    'GSE183655': {
        'accession': 'GSE183655',
        'description': 'Single-cell RNA sequencing of meningiomas',
        'n_patients': 8,
        'n_cells': 57114,
        'status': 'current_dataset'
    },
    # Additional datasets would be added here when found
    # Example:
    # 'GSEXXXXXX': {
    #     'accession': 'GSEXXXXXX',
    #     'description': 'Another meningioma dataset',
    #     'n_patients': 10,
    #     'n_cells': 50000,
    #     'status': 'available'
    # }
}

def search_additional_datasets():
    """
    Search for additional meningioma scRNA-seq datasets
    """
    logger = setup_logger()
    logger.info("Searching for additional meningioma scRNA-seq datasets...")
    
    # In practice, would:
    # 1. Query GEO/ArrayExpress for meningioma scRNA-seq
    # 2. Check published papers for dataset accessions
    # 3. Contact authors for data access
    
    logger.info("Known meningioma scRNA-seq datasets:")
    for dataset_id, info in MENINGIOMA_DATASETS.items():
        logger.info(f"  {dataset_id}: {info['description']} "
                   f"({info['n_patients']} patients, {info['n_cells']} cells)")
    
    logger.info("\nNote: Additional datasets can be added to MENINGIOMA_DATASETS dictionary")
    logger.info("  when found in GEO, ArrayExpress, or published literature")
    
    return MENINGIOMA_DATASETS

def cross_dataset_consistency_analysis(ranked_targets_list, dataset_names):
    """
    Analyze consistency of top targets across datasets
    """
    logger = setup_logger()
    logger.info("Analyzing cross-dataset consistency...")
    
    if len(ranked_targets_list) < 2:
        logger.warning("Need at least 2 datasets for cross-dataset analysis")
        return None
    
    # Get top 10 targets from each dataset
    top_targets_per_dataset = {}
    for i, (targets_df, dataset_name) in enumerate(zip(ranked_targets_list, dataset_names)):
        if 'gene_symbol' in targets_df.columns:
            top_10 = targets_df.nlargest(10, 'combined_car_t_score')['gene_symbol'].tolist()
        else:
            top_10 = targets_df.nlargest(10, 'combined_car_t_score')['gene_name'].tolist()
        top_targets_per_dataset[dataset_name] = set(top_10)
        logger.info(f"{dataset_name}: Top 10 targets identified")
    
    # Calculate overlap
    all_datasets = list(top_targets_per_dataset.keys())
    overlaps = {}
    
    for i, dataset1 in enumerate(all_datasets):
        for dataset2 in all_datasets[i+1:]:
            overlap = top_targets_per_dataset[dataset1] & top_targets_per_dataset[dataset2]
            overlap_pct = len(overlap) / len(top_targets_per_dataset[dataset1]) * 100
            overlaps[f"{dataset1}_vs_{dataset2}"] = {
                'overlap_count': len(overlap),
                'overlap_percentage': overlap_pct,
                'overlapping_targets': list(overlap)
            }
            logger.info(f"\n{dataset1} vs {dataset2}:")
            logger.info(f"  Overlap: {len(overlap)}/10 targets ({overlap_pct:.1f}%)")
            if overlap:
                logger.info(f"  Common targets: {', '.join(list(overlap)[:5])}")
    
    # Overall consistency (targets in top 10 of all datasets)
    if len(all_datasets) > 1:
        common_to_all = set.intersection(*top_targets_per_dataset.values())
        logger.info(f"\nTargets in top 10 of ALL datasets: {len(common_to_all)}")
        if common_to_all:
            logger.info(f"  Common targets: {', '.join(list(common_to_all))}")
    
    return overlaps

def perform_multi_dataset_validation(config_path="config/config.yaml"):
    """
    Perform multi-dataset validation
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("MULTI-DATASET VALIDATION")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # 1. Search for additional datasets
    datasets = search_additional_datasets()
    
    # 2. Load current dataset results
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    logger.info(f"\nCurrent dataset (GSE183655): {len(ranked_targets)} targets")
    
    # 3. Cross-dataset consistency (if multiple datasets available)
    if len(datasets) > 1:
        # In practice, would load and analyze each dataset
        # For now, we'll create a framework
        logger.info("\nCross-dataset consistency analysis framework ready")
        logger.info("  To use: Add additional datasets to MENINGIOMA_DATASETS dictionary")
        logger.info("  and re-run pipeline on each dataset")
    else:
        logger.info("\nOnly one dataset available (GSE183655)")
        logger.info("  To perform multi-dataset validation:")
        logger.info("  1. Identify additional meningioma scRNA-seq datasets")
        logger.info("  2. Add to MENINGIOMA_DATASETS dictionary")
        logger.info("  3. Re-run pipeline on each dataset")
        logger.info("  4. Run cross-dataset consistency analysis")
    
    # Save dataset information
    import json
    datasets_file = tables_dir / 'meningioma_datasets_info.json'
    with open(datasets_file, 'w') as f:
        json.dump(datasets, f, indent=2)
    logger.info(f"\nSaved dataset information to {datasets_file}")
    
    # Create framework for future multi-dataset analysis
    framework_file = tables_dir / 'multi_dataset_validation_framework.md'
    framework_content = """# Multi-Dataset Validation Framework

## Current Status
- **Primary Dataset**: GSE183655 (8 patients, 57,114 cells)
- **Additional Datasets**: To be identified

## Steps for Multi-Dataset Validation

1. **Identify Additional Datasets**
   - Search GEO: "meningioma" AND "single cell"
   - Search ArrayExpress: "meningioma" AND "scRNA-seq"
   - Review published literature

2. **Add to Pipeline**
   - Add dataset to `MENINGIOMA_DATASETS` dictionary
   - Download and preprocess data
   - Run full pipeline on each dataset

3. **Cross-Dataset Analysis**
   - Compare top targets across datasets
   - Calculate overlap percentage
   - Identify consistent targets

4. **Meta-Analysis**
   - Combine results from all datasets
   - Weight by dataset size/quality
   - Generate consensus rankings

## Expected Outcomes
- **High Overlap (>70%)**: Strong validation
- **Medium Overlap (40-70%)**: Moderate validation
- **Low Overlap (<40%)**: May indicate dataset-specific effects

## Next Steps
1. Search for additional datasets
2. Contact data authors if needed
3. Implement cross-dataset analysis
"""
    framework_file.write_text(framework_content)
    logger.info(f"Created framework document: {framework_file}")
    
    return datasets

if __name__ == "__main__":
    perform_multi_dataset_validation()















