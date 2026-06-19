"""
Comparative Benchmark Analysis
Compares pipeline against baseline methods and published targets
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

def benchmark_against_baseline_methods(ranked_targets, config):
    """
    Compare against baseline methods (simple DE, fold-change, etc.)
    """
    logger = setup_logger()
    logger.info("Benchmarking against baseline methods...")
    
    # Baseline 1: Simple fold-change ranking
    if 'meningioma_mean_expr' in ranked_targets.columns and 'gtex_brain_max_expr' in ranked_targets.columns:
        ranked_targets['baseline_fold_change'] = (
            ranked_targets['meningioma_mean_expr'] / 
            (ranked_targets['gtex_brain_max_expr'] + 0.1)
        )
        ranked_targets['baseline_fold_change_rank'] = ranked_targets['baseline_fold_change'].rank(ascending=False)
    
    # Baseline 2: Specificity-only ranking
    if 'tumor_specificity_score' in ranked_targets.columns:
        ranked_targets['baseline_specificity_rank'] = ranked_targets['tumor_specificity_score'].rank(ascending=False)
    
    # Baseline 3: Expression-only ranking
    if 'meningioma_mean_expr' in ranked_targets.columns:
        ranked_targets['baseline_expression_rank'] = ranked_targets['meningioma_mean_expr'].rank(ascending=False)
    
    # Baseline 4: Clonality-only ranking
    if 'clonality' in ranked_targets.columns:
        ranked_targets['baseline_clonality_rank'] = ranked_targets['clonality'].rank(ascending=False)
    
    logger.info("Baseline methods calculated")
    return ranked_targets

def compare_with_known_car_t_targets(ranked_targets):
    """
    Compare predictions with known CAR-T targets
    """
    logger = setup_logger()
    logger.info("Comparing with known CAR-T targets...")
    
    # Known CAR-T targets
    known_targets = {
        'CD19', 'BCMA', 'CD22', 'CD20', 'CD33', 'CD123', 'CD70', 
        'HER2', 'GD2', 'EGFRvIII', 'IL13Rα2', 'B7-H3', 'MUC1', 'PSMA', 'Mesothelin'
    }
    
    # Check if any predicted targets match
    if 'gene_symbol' in ranked_targets.columns:
        ranked_targets['is_known_target'] = ranked_targets['gene_symbol'].isin(known_targets)
        known_found = ranked_targets['is_known_target'].sum()
        
        logger.info(f"Found {known_found} known CAR-T targets in predictions")
        
        if known_found > 0:
            known_in_predictions = ranked_targets[ranked_targets['is_known_target']]
            logger.info("Known targets found:")
            for _, row in known_in_predictions.iterrows():
                logger.info(f"  {row['gene_symbol']}: Rank {row.get('rank', 'N/A')}, "
                           f"Score {row.get('combined_car_t_score', 0):.2f}")
    
    return ranked_targets

def calculate_precision_at_k(ranked_targets, known_targets_set, k_values=[10, 20, 50]):
    """
    Calculate precision@K for known targets
    """
    if 'gene_symbol' not in ranked_targets.columns:
        return {}
    
    precision_results = {}
    for k in k_values:
        top_k = ranked_targets.head(k)
        if 'is_known_target' in top_k.columns:
            precision_k = top_k['is_known_target'].sum() / k
            precision_results[f'precision_at_{k}'] = precision_k
        else:
            known_in_top_k = top_k['gene_symbol'].isin(known_targets_set).sum()
            precision_k = known_in_top_k / k
            precision_results[f'precision_at_{k}'] = precision_k
    
    return precision_results

def perform_benchmark_analysis(config_path="config/config.yaml"):
    """
    Perform comprehensive benchmark analysis
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("COMPARATIVE BENCHMARK ANALYSIS")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    logger.info(f"Analyzing {len(ranked_targets)} targets")
    
    # 1. Benchmark against baseline methods
    ranked_targets = benchmark_against_baseline_methods(ranked_targets, config)
    
    # 2. Compare with known CAR-T targets
    ranked_targets = compare_with_known_car_t_targets(ranked_targets)
    
    # 3. Calculate precision@K
    known_targets_set = {
        'CD19', 'BCMA', 'CD22', 'CD20', 'CD33', 'CD123', 'CD70', 
        'HER2', 'GD2', 'EGFRvIII', 'IL13Rα2', 'B7-H3', 'MUC1', 'PSMA', 'Mesothelin'
    }
    precision_results = calculate_precision_at_k(ranked_targets, known_targets_set)
    
    logger.info("\nPrecision@K Results:")
    for metric, value in precision_results.items():
        logger.info(f"  {metric}: {value:.2%}")
    
    # 4. Rank correlation with baselines
    if 'baseline_fold_change_rank' in ranked_targets.columns:
        from scipy.stats import spearmanr
        our_rank = ranked_targets['rank'] if 'rank' in ranked_targets.columns else range(1, len(ranked_targets)+1)
        
        correlations = {}
        for baseline_col in ['baseline_fold_change_rank', 'baseline_specificity_rank', 
                           'baseline_expression_rank', 'baseline_clonality_rank']:
            if baseline_col in ranked_targets.columns:
                corr, pval = spearmanr(our_rank, ranked_targets[baseline_col])
                correlations[baseline_col] = {'correlation': corr, 'p_value': pval}
                logger.info(f"\nRank correlation with {baseline_col}:")
                logger.info(f"  Spearman ρ: {corr:.4f}, p-value: {pval:.4e}")
    
    # Save results
    ranked_targets.to_csv(tables_dir / 'ranked_targets_with_benchmarks.csv', index=False)
    logger.info(f"\nSaved benchmark results to {tables_dir / 'ranked_targets_with_benchmarks.csv'}")
    
    # Save summary
    summary = {
        'precision_at_k': precision_results,
        'rank_correlations': correlations if 'correlations' in locals() else {},
    }
    
    import json
    summary_file = tables_dir / 'benchmark_analysis_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Saved benchmark summary to {summary_file}")
    
    return ranked_targets, summary

if __name__ == "__main__":
    perform_benchmark_analysis()















