"""
Run Multi-Dataset Analysis
Orchestrates downloading, processing, and cross-dataset analysis
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.validation_03_cross_dataset_consistency import perform_cross_dataset_analysis

def load_all_available_datasets(config_path="config/config.yaml"):
    """
    Load all available processed datasets
    """
    logger = setup_logger()
    logger.info("Loading all available processed datasets...")
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    datasets = {}
    
    # Current dataset
    current_file = tables_dir / 'ranked_car_t_targets.csv'
    if current_file.exists():
        datasets['GSE183655'] = {
            'file': current_file,
            'name': 'GSE183655',
            'description': 'Current study dataset (8 patients, 57,114 cells)'
        }
        logger.info(f"  Found: GSE183655")
    
    # Additional datasets
    additional_datasets = ['GSE165341', 'GSE136661', 'GSE16581', 'PRJCA017724']
    
    for accession in additional_datasets:
        # Try different possible file names
        possible_files = [
            tables_dir / f'ranked_car_t_targets_{accession}.csv',
            tables_dir / f'{accession}_ranked_targets.csv',
            tables_dir / accession / 'ranked_car_t_targets.csv',
        ]
        
        for file_path in possible_files:
            if file_path.exists():
                datasets[accession] = {
                    'file': file_path,
                    'name': accession,
                    'description': f'Additional dataset: {accession}'
                }
                logger.info(f"  Found: {accession}")
                break
    
    return datasets

def run_multi_dataset_analysis(config_path="config/config.yaml"):
    """
    Run comprehensive multi-dataset analysis
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("MULTI-DATASET VALIDATION ANALYSIS")
    logger.info("="*80)
    
    # Load all available datasets
    datasets = load_all_available_datasets(config_path)
    
    if len(datasets) < 2:
        logger.warning(f"Only {len(datasets)} dataset(s) available. Need at least 2 for cross-dataset analysis.")
        logger.info("\nAvailable datasets:")
        for name, info in datasets.items():
            logger.info(f"  - {name}: {info['file']}")
        logger.info("\nTo add more datasets:")
        logger.info("1. Download additional datasets (see DATASET_DOWNLOAD_INSTRUCTIONS.md)")
        logger.info("2. Process through pipeline")
        logger.info("3. Re-run this script")
        return None
    
    logger.info(f"\nFound {len(datasets)} datasets for analysis:")
    for name, info in datasets.items():
        logger.info(f"  - {name}: {info['description']}")
    
    # Load ranked targets from each dataset
    logger.info("\nLoading ranked targets...")
    ranked_targets_list = []
    dataset_names = []
    
    for name, info in datasets.items():
        try:
            targets_df = pd.read_csv(info['file'])
            ranked_targets_list.append(targets_df)
            dataset_names.append(name)
            logger.info(f"  Loaded {name}: {len(targets_df)} targets")
        except Exception as e:
            logger.error(f"  Failed to load {name}: {e}")
            continue
    
    if len(ranked_targets_list) < 2:
        logger.error("Not enough datasets loaded for analysis")
        return None
    
    # Run cross-dataset analysis
    logger.info(f"\nRunning cross-dataset analysis on {len(ranked_targets_list)} datasets...")
    summary, consensus = perform_cross_dataset_analysis(
        ranked_targets_list=ranked_targets_list,
        dataset_names=dataset_names,
        config_path=config_path
    )
    
    # Generate final report
    logger.info("\n" + "="*80)
    logger.info("MULTI-DATASET VALIDATION COMPLETE")
    logger.info("="*80)
    
    logger.info(f"\nAnalysis Summary:")
    logger.info(f"  Datasets analyzed: {len(dataset_names)}")
    logger.info(f"  Consensus targets found: {len(consensus)}")
    
    if len(consensus) > 0:
        logger.info(f"\nTop 10 Consensus Targets:")
        for idx, (_, row) in enumerate(consensus.head(10).iterrows(), 1):
            logger.info(f"  {idx}. {row['gene_symbol']}: "
                       f"{row['frequency']}/{len(dataset_names)} datasets "
                       f"({row['frequency_percentage']:.1f}%)")
    
    return summary, consensus

if __name__ == "__main__":
    run_multi_dataset_analysis()















