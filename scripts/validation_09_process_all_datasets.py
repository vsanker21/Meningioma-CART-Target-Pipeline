"""
Process All Downloaded Datasets Through Pipeline
Runs the complete pipeline on each downloaded dataset
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import subprocess
import pandas as pd
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# Import pipeline modules
from scripts import main_pipeline

GEO_DATASETS = ['GSE165341', 'GSE136661', 'GSE16581']

def check_dataset_data(accession, project_root_path):
    """
    Check if dataset data is available
    """
    data_dir = project_root_path / 'data' / 'raw' / accession
    
    if not data_dir.exists():
        return False, None
    
    # Check for data files
    data_files = list(data_dir.glob('*'))
    if len(data_files) == 0:
        return False, None
    
    return True, data_dir

def create_dataset_config(accession, base_config, project_root_path):
    """
    Create dataset-specific config file
    """
    import yaml
    
    dataset_config = base_config.copy()
    dataset_config['dataset']['geo_accession'] = accession
    dataset_config['dataset']['data_dir'] = f"data/raw/{accession}"
    
    # Save config
    config_dir = project_root_path / 'config' / 'datasets'
    config_dir.mkdir(exist_ok=True)
    config_file = config_dir / f"config_{accession}.yaml"
    
    with open(config_file, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    return config_file

def process_dataset(accession, project_root_path):
    """
    Process a single dataset through the pipeline
    """
    logger = setup_logger()
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing Dataset: {accession}")
    logger.info(f"{'='*80}")
    
    # Check data availability
    has_data, data_dir = check_dataset_data(accession, project_root_path)
    if not has_data:
        logger.error(f"  No data found for {accession}")
        logger.info(f"  Please download data first: python scripts/validation_08_download_full_scrnaseq_data.py")
        return False
    
    logger.info(f"  Data directory: {data_dir}")
    logger.info(f"  Data files: {len(list(data_dir.glob('*')))} files found")
    
    # Load base config
    base_config = load_config()
    
    # Create dataset-specific config
    config_file = create_dataset_config(accession, base_config, project_root_path)
    logger.info(f"  Config file: {config_file}")
    
    # Run pipeline
    logger.info(f"  Running pipeline...")
    try:
        # Import and run pipeline
        from scripts.main_pipeline import run_pipeline
        
        # Run with dataset-specific config
        run_pipeline(
            config_path=str(config_file),
            start_from=1,
            end_at=8,
            skip_steps=None,
            run_advanced=True
        )
        
        # Check output
        tables_dir = project_root_path / base_config['output']['tables_dir']
        output_file = tables_dir / f'ranked_car_t_targets_{accession}.csv'
        
        if output_file.exists():
            logger.info(f"  ✓ Pipeline complete!")
            logger.info(f"  Output: {output_file}")
            return True
        else:
            logger.warning(f"  Pipeline completed but output file not found: {output_file}")
            return False
            
    except Exception as e:
        logger.error(f"  Pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def main():
    """
    Process all datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("PROCESSING ALL DATASETS THROUGH PIPELINE")
    logger.info("="*80)
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    
    results = {}
    
    for accession in GEO_DATASETS:
        success = process_dataset(accession, project_root_path)
        results[accession] = success
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("PROCESSING SUMMARY")
    logger.info(f"{'='*80}")
    
    successful = sum(1 for success in results.values() if success)
    logger.info(f"\nSuccessfully processed: {successful}/{len(results)} datasets")
    
    for accession, success in results.items():
        status = "✓" if success else "✗"
        logger.info(f"  {accession}: {status}")
    
    if successful > 0:
        logger.info(f"\nNext step: Run cross-dataset analysis")
        logger.info(f"  Run: python scripts/validation_05_run_multi_dataset_analysis.py")
    
    return results

if __name__ == "__main__":
    main()















