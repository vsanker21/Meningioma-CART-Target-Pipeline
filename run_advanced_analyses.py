"""
Master script to run all advanced mathematical, statistical, and ML/DL analyses
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from datetime import datetime
import importlib.util

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def import_module_from_file(module_name, file_path):
    """Import a module from a file path"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def run_all_advanced_analyses(config_path="config/config.yaml", modules=None):
    """
    Run all advanced analyses
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    modules : list, optional
        List of module numbers to run. If None, runs all.
        Options: [9, 10, 11] for ML, Bayesian, Network analysis
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("ADVANCED MATHEMATICAL, STATISTICAL, AND ML/DL ANALYSES")
    logger.info("="*80)
    logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*80)
    
    if modules is None:
        modules = [9, 10, 11]
    
    results = {}
    
    # Module 9: Advanced ML Target Prioritization
    if 9 in modules:
        logger.info("\n" + "="*80)
        logger.info("MODULE 9: ADVANCED ML TARGET PRIORITIZATION")
        logger.info("="*80)
        try:
            module9 = import_module_from_file(
                'advanced_ml_target_prioritization',
                project_root / 'scripts' / '09_advanced_ml_target_prioritization.py'
            )
            ml_results = module9.advanced_ml_prioritization(config_path)
            results['ml_prioritization'] = ml_results
            logger.info("Module 9 completed successfully")
        except Exception as e:
            logger.error(f"Module 9 failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    # Module 10: Bayesian Differential Expression
    if 10 in modules:
        logger.info("\n" + "="*80)
        logger.info("MODULE 10: BAYESIAN DIFFERENTIAL EXPRESSION")
        logger.info("="*80)
        try:
            module10 = import_module_from_file(
                'bayesian_differential_expression',
                project_root / 'scripts' / '10_bayesian_differential_expression.py'
            )
            bayesian_results = module10.run_bayesian_de_analysis(config_path)
            results['bayesian_de'] = bayesian_results
            logger.info("Module 10 completed successfully")
        except Exception as e:
            logger.error(f"Module 10 failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    # Module 11: Network Analysis
    if 11 in modules:
        logger.info("\n" + "="*80)
        logger.info("MODULE 11: NETWORK ANALYSIS")
        logger.info("="*80)
        try:
            module11 = import_module_from_file(
                'network_analysis',
                project_root / 'scripts' / '11_network_analysis.py'
            )
            network_results = module11.run_network_analysis(config_path)
            results['network_analysis'] = network_results
            logger.info("Module 11 completed successfully")
        except Exception as e:
            logger.error(f"Module 11 failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("ADVANCED ANALYSES COMPLETE")
    logger.info("="*80)
    logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Modules executed: {modules}")
    logger.info(f"Results generated: {list(results.keys())}")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run advanced analyses')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Config file')
    parser.add_argument('--modules', type=int, nargs='+', default=[9, 10, 11],
                       help='Module numbers to run (9=ML, 10=Bayesian, 11=Network)')
    
    args = parser.parse_args()
    
    results = run_all_advanced_analyses(
        config_path=args.config,
        modules=args.modules
    )

