"""
Main Pipeline Script
Orchestrates all analysis modules for CAR-T target discovery
"""
import sys
from pathlib import Path
import argparse
import warnings
import importlib.util
from typing import Iterable, Optional

warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# Helper function to import modules with numeric prefixes
def import_module_from_file(module_name, file_path):
    """Import a module from a file path"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_pipeline(config_path="config/config.yaml",
                 start_from=1,
                 end_at=8,
                 skip_steps=None,
                 run_advanced=True,
                 advanced_modules: Optional[Iterable[str]] = None):
    """
    Run the complete CAR-T target discovery pipeline
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    start_from : int
        Module number to start from (1-8)
    end_at : int
        Module number to end at (1-8)
    skip_steps : list
        List of module numbers to skip
        
    Returns
    -------
    dict
        Dictionary with results from each module. Includes an 'advanced_modules'
        entry when VAE/GNN automation is executed.
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("CAR-T TARGET DISCOVERY PIPELINE")
    logger.info("="*80)
    logger.info(f"Starting from module {start_from}, ending at module {end_at}")
    
    if skip_steps:
        logger.info(f"Skipping modules: {skip_steps}")
    
    results = {}
    
    # Module 1: Data Download and Preprocessing
    if start_from <= 1 <= end_at and 1 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 1: DATA DOWNLOAD AND PREPROCESSING")
        logger.info("="*80)
        try:
            module1 = import_module_from_file(
                'data_download',
                project_root / 'scripts' / '01_data_download.py'
            )
            adata = module1.preprocess_data(config_path)
            results['preprocessed_data'] = adata
        except Exception as e:
            logger.error(f"Module 1 failed: {e}")
            if start_from == 1:
                raise
    
    # Module 2: Cell Type Annotation
    if start_from <= 2 <= end_at and 2 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 2: CELL TYPE ANNOTATION")
        logger.info("="*80)
        try:
            module2 = import_module_from_file(
                'cell_annotation',
                project_root / 'scripts' / '02_cell_annotation.py'
            )
            adata = module2.annotate_cells(config_path)
            results['annotated_data'] = adata
        except Exception as e:
            logger.error(f"Module 2 failed: {e}")
            if start_from == 2:
                raise
    
    # Module 3: Differential Expression
    if start_from <= 3 <= end_at and 3 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 3: DIFFERENTIAL EXPRESSION ANALYSIS")
        logger.info("="*80)
        try:
            module3 = import_module_from_file(
                'differential_expression',
                project_root / 'scripts' / '03_differential_expression.py'
            )
            de_df, consistent_genes = module3.analyze_differential_expression(config_path)
            results['de_results'] = de_df
            results['consistent_genes'] = consistent_genes
        except Exception as e:
            logger.error(f"Module 3 failed: {e}")
            if start_from == 3:
                raise
    
    # Module 4: Surface Protein Prediction
    if start_from <= 4 <= end_at and 4 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 4: SURFACE PROTEIN PREDICTION")
        logger.info("="*80)
        try:
            module4 = import_module_from_file(
                'surface_protein_prediction',
                project_root / 'scripts' / '04_surface_protein_prediction.py'
            )
            surface_proteins = module4.analyze_surface_proteins(config_path)
            results['surface_proteins'] = surface_proteins
        except Exception as e:
            logger.error(f"Module 4 failed: {e}")
            if start_from == 4:
                raise
    
    # Module 5: GTEx Comparison
    if start_from <= 5 <= end_at and 5 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 5: GTEx COMPARISON AND TUMOR SPECIFICITY")
        logger.info("="*80)
        try:
            module5 = import_module_from_file(
                'gtex_comparison',
                project_root / 'scripts' / '05_gtex_comparison.py'
            )
            tumor_specific = module5.analyze_tumor_specificity(config_path)
            results['tumor_specific'] = tumor_specific
        except Exception as e:
            logger.error(f"Module 5 failed: {e}")
            if start_from == 5:
                raise
    
    # Module 6: Scoring and Ranking
    if start_from <= 6 <= end_at and 6 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 6: MULTI-FACTOR SCORING AND RANKING")
        logger.info("="*80)
        try:
            module6 = import_module_from_file(
                'scoring_ranking',
                project_root / 'scripts' / '06_scoring_ranking.py'
            )
            ranked_targets = module6.rank_targets(config_path)
            results['ranked_targets'] = ranked_targets
        except Exception as e:
            logger.error(f"Module 6 failed: {e}")
            if start_from == 6:
                raise
    
    # Module 7: Bispecific Targets
    if start_from <= 7 <= end_at and 7 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 7: BISPECIFIC TARGET IDENTIFICATION")
        logger.info("="*80)
        try:
            module7 = import_module_from_file(
                'bispecific_targets',
                project_root / 'scripts' / '07_bispecific_targets.py'
            )
            bispecific_targets = module7.analyze_bispecific_targets(config_path)
            results['bispecific_targets'] = bispecific_targets
        except Exception as e:
            logger.error(f"Module 7 failed: {e}")
            if start_from == 7:
                raise
    
    # Module 8: Report Generation
    if start_from <= 8 <= end_at and 8 not in (skip_steps or []):
        logger.info("\n" + "="*80)
        logger.info("MODULE 8: REPORT GENERATION")
        logger.info("="*80)
        try:
            module8 = import_module_from_file(
                'generate_report',
                project_root / 'scripts' / '08_generate_report.py'
            )
            report = module8.generate_report(config_path)
            results['report'] = report
        except Exception as e:
            logger.error(f"Module 8 failed: {e}")
            if start_from == 8:
                raise
    
    ran_ranking = 'ranked_targets' in results
    if run_advanced and ran_ranking:
        from run_advanced_modules_14_15_16 import run_advanced_modules as run_adv

        adv_selection = tuple(str(m) for m in (advanced_modules or ("15", "16")))

        logger.info("\n" + "=" * 80)
        logger.info("TRIGGERING ADVANCED MODULES FOR FRESH VAE/GNN OUTPUTS")
        logger.info("=" * 80)

        advanced_results = run_adv(
            config_path=config_path,
            modules=adv_selection,
            summary=True,
            logger=logger,
        )
        results['advanced_modules'] = advanced_results
    
    logger.info("\n" + "="*80)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*80)
    
    return results


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='CAR-T Target Discovery Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python scripts/main_pipeline.py
  
  # Run from module 3 onwards
  python scripts/main_pipeline.py --start-from 3
  
  # Run only modules 1-3
  python scripts/main_pipeline.py --end-at 3
  
  # Skip specific modules
  python scripts/main_pipeline.py --skip 4 5
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file (default: config/config.yaml)'
    )
    
    parser.add_argument(
        '--start-from',
        type=int,
        default=1,
        choices=range(1, 9),
        help='Module number to start from (1-8, default: 1)'
    )
    
    parser.add_argument(
        '--end-at',
        type=int,
        default=8,
        choices=range(1, 9),
        help='Module number to end at (1-8, default: 8)'
    )
    
    parser.add_argument(
        '--skip',
        type=int,
        nargs='+',
        help='Module numbers to skip'
    )
    
    parser.add_argument(
        '--skip-advanced',
        action='store_true',
        help='Skip automatic execution of advanced modules 15 & 16 after the pipeline completes'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.start_from > args.end_at:
        raise ValueError("start-from must be <= end-at")
    
    # Run pipeline
    results = run_pipeline(
        config_path=args.config,
        start_from=args.start_from,
        end_at=args.end_at,
        skip_steps=args.skip,
        run_advanced=not args.skip_advanced,
    )
    
    return results


if __name__ == "__main__":
    results = main()

