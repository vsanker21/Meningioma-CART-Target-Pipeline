"""
Run Pipeline on All Prepared Datasets
Executes the complete pipeline on each downloaded and prepared dataset
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.main_pipeline import run_pipeline

def run_pipeline_on_dataset(accession, config_file, logger):
    """
    Run complete pipeline on a dataset
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"Running Pipeline: {accession}")
    logger.info(f"{'='*80}")
    
    try:
        # Run pipeline
        results = run_pipeline(
            config_path=str(config_file),
            start_from=1,
            end_at=8,
            skip_steps=None,
            run_advanced=True
        )
        
        # Check output
        config = load_config(str(config_file))
        project_root_path = Path(config.get('project_root', project_root))
        tables_dir = project_root_path / config['output']['tables_dir']
        tables_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = tables_dir / f'ranked_car_t_targets_{accession}.csv'
        
        if output_file.exists():
            logger.info(f"  ✓ Pipeline complete!")
            logger.info(f"  Output: {output_file}")
            return True
        else:
            # Check if output is in default location
            default_tables_dir = project_root_path / 'results' / 'tables'
            default_output = default_tables_dir / f'ranked_car_t_targets_{accession}.csv'
            if default_output.exists():
                logger.info(f"  ✓ Pipeline complete!")
                logger.info(f"  Output: {default_output}")
                # Copy to dataset-specific location
                import shutil
                shutil.copy2(default_output, output_file)
                return True
            else:
                logger.warning(f"  Pipeline completed but output not found")
                logger.info(f"  Checked: {output_file}")
                logger.info(f"  Checked: {default_output}")
                return False
            
    except Exception as e:
        logger.error(f"  Pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def main():
    """
    Run pipeline on all prepared datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("RUNNING PIPELINE ON ALL PREPARED DATASETS")
    logger.info("="*80)
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    config_dir = project_root_path / 'config' / 'datasets'
    
    # Find all dataset configs
    config_files = list(config_dir.glob('config_*.yaml'))
    
    if not config_files:
        logger.warning("No dataset config files found")
        logger.info("Run: python scripts/validation_13_load_and_process_text_matrices.py first")
        return
    
    logger.info(f"Found {len(config_files)} dataset configs:")
    for cfg_file in config_files:
        logger.info(f"  - {cfg_file.name}")
    
    results = {}
    
    for config_file in config_files:
        accession = config_file.stem.replace('config_', '')
        success = run_pipeline_on_dataset(accession, config_file, logger)
        results[accession] = success
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info(f"{'='*80}")
    
    successful = sum(1 for success in results.values() if success)
    for accession, success in results.items():
        status = "✓" if success else "✗"
        logger.info(f"  {accession}: {status}")
    
    logger.info(f"\nSuccessfully processed: {successful}/{len(results)} datasets")
    
    if successful > 0:
        logger.info(f"\nNext: Run cross-dataset analysis")
        logger.info(f"  Run: python scripts/validation_05_run_multi_dataset_analysis.py")
    
    return results

if __name__ == "__main__":
    main()















