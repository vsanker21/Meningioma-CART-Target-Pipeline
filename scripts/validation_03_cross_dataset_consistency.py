"""
Cross-Dataset Consistency Analysis
Compares results across multiple meningioma scRNA-seq datasets
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def calculate_target_overlap(targets_list_1, targets_list_2, top_k=10):
    """
    Calculate overlap between two target lists
    
    Parameters
    ----------
    targets_list_1 : list
        First list of target gene symbols
    targets_list_2 : list
        Second list of target gene symbols
    top_k : int
        Number of top targets to compare
        
    Returns
    -------
    dict
        Overlap metrics
    """
    top_1 = set(targets_list_1[:top_k])
    top_2 = set(targets_list_2[:top_k])
    
    overlap = top_1 & top_2
    union = top_1 | top_2
    
    return {
        'overlap_count': len(overlap),
        'overlap_percentage': len(overlap) / top_k * 100,
        'jaccard_similarity': len(overlap) / len(union) if union else 0,
        'overlapping_targets': list(overlap)
    }

def calculate_rank_correlation(ranked_targets_1, ranked_targets_2, gene_col='gene_symbol'):
    """
    Calculate rank correlation between two ranked target lists
    
    Parameters
    ----------
    ranked_targets_1 : pd.DataFrame
        First ranked targets
    ranked_targets_2 : pd.DataFrame
        Second ranked targets
    gene_col : str
        Column name for gene identifier
        
    Returns
    -------
    dict
        Correlation metrics
    """
    # Ensure rank column exists
    if 'rank' not in ranked_targets_1.columns:
        ranked_targets_1 = ranked_targets_1.copy()
        ranked_targets_1['rank'] = range(1, len(ranked_targets_1) + 1)
    if 'rank' not in ranked_targets_2.columns:
        ranked_targets_2 = ranked_targets_2.copy()
        ranked_targets_2['rank'] = range(1, len(ranked_targets_2) + 1)
    
    # Merge on gene symbol
    merged = ranked_targets_1[[gene_col, 'rank']].merge(
        ranked_targets_2[[gene_col, 'rank']],
        on=gene_col,
        suffixes=('_1', '_2'),
        how='inner'
    )
    
    if len(merged) < 5:
        return {
            'n_common': len(merged),
            'spearman_r': np.nan,
            'spearman_p': np.nan,
            'pearson_r': np.nan,
            'pearson_p': np.nan
        }
    
    # Calculate correlations
    spearman_r, spearman_p = spearmanr(merged['rank_1'], merged['rank_2'])
    from scipy.stats import pearsonr
    pearson_r, pearson_p = pearsonr(merged['rank_1'], merged['rank_2'])
    
    return {
        'n_common': len(merged),
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p
    }

def identify_consensus_targets(ranked_targets_list, dataset_names, top_k=10):
    """
    Identify consensus targets across multiple datasets
    
    Parameters
    ----------
    ranked_targets_list : list
        List of DataFrames with ranked targets
    dataset_names : list
        List of dataset names
    top_k : int
        Number of top targets to consider
        
    Returns
    -------
    pd.DataFrame
        Consensus targets with frequency across datasets
    """
    from collections import Counter
    
    # Get top K from each dataset
    all_top_targets = []
    for targets_df, dataset_name in zip(ranked_targets_list, dataset_names):
        if 'gene_symbol' in targets_df.columns:
            top_k_targets = targets_df.head(top_k)['gene_symbol'].tolist()
        else:
            top_k_targets = targets_df.head(top_k)['gene_name'].tolist()
        
        all_top_targets.extend([(target, dataset_name) for target in top_k_targets])
    
    # Count frequency
    target_counts = Counter([target for target, _ in all_top_targets])
    
    # Create consensus dataframe
    consensus_data = []
    for target, count in target_counts.most_common():
        datasets_with_target = [name for t, name in all_top_targets if t == target]
        consensus_data.append({
            'gene_symbol': target,
            'frequency': count,
            'frequency_percentage': count / len(dataset_names) * 100,
            'datasets': ', '.join(datasets_with_target),
            'n_datasets': len(set(datasets_with_target))
        })
    
    consensus_df = pd.DataFrame(consensus_data)
    consensus_df = consensus_df.sort_values('frequency', ascending=False)
    
    return consensus_df

def perform_cross_dataset_analysis(ranked_targets_list, dataset_names, config_path="config/config.yaml"):
    """
    Perform comprehensive cross-dataset consistency analysis
    
    Parameters
    ----------
    ranked_targets_list : list
        List of DataFrames with ranked targets from each dataset
    dataset_names : list
        List of dataset names
    config_path : str
        Path to config file
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("CROSS-DATASET CONSISTENCY ANALYSIS")
    logger.info("="*80)
    
    if len(ranked_targets_list) < 2:
        logger.error("Need at least 2 datasets for cross-dataset analysis")
        return None
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    logger.info(f"Analyzing {len(ranked_targets_list)} datasets: {', '.join(dataset_names)}")
    
    # 1. Calculate pairwise overlaps
    logger.info("\nCalculating pairwise target overlaps...")
    overlap_results = {}
    
    for i, (targets_1, name_1) in enumerate(zip(ranked_targets_list, dataset_names)):
        for j, (targets_2, name_2) in enumerate(zip(ranked_targets_list, dataset_names)):
            if i >= j:
                continue
            
            # Get gene column
            gene_col = 'gene_symbol' if 'gene_symbol' in targets_1.columns else 'gene_name'
            
            # Get top targets
            top_1 = targets_1.head(10)[gene_col].tolist()
            top_2 = targets_2.head(10)[gene_col].tolist()
            
            # Calculate overlap
            overlap = calculate_target_overlap(top_1, top_2, top_k=10)
            
            # Calculate rank correlation
            corr = calculate_rank_correlation(targets_1, targets_2, gene_col=gene_col)
            
            pair_name = f"{name_1}_vs_{name_2}"
            overlap_results[pair_name] = {
                **overlap,
                **corr
            }
            
            logger.info(f"\n{name_1} vs {name_2}:")
            logger.info(f"  Top 10 Overlap: {overlap['overlap_count']}/10 ({overlap['overlap_percentage']:.1f}%)")
            logger.info(f"  Jaccard Similarity: {overlap['jaccard_similarity']:.4f}")
            if not np.isnan(corr['spearman_r']):
                logger.info(f"  Rank Correlation (Spearman): {corr['spearman_r']:.4f} (p={corr['spearman_p']:.4e})")
            if overlap['overlapping_targets']:
                logger.info(f"  Common Targets: {', '.join(overlap['overlapping_targets'][:5])}")
    
    # 2. Identify consensus targets
    logger.info("\nIdentifying consensus targets...")
    consensus_targets = identify_consensus_targets(ranked_targets_list, dataset_names, top_k=10)
    
    logger.info(f"\nConsensus Targets (appearing in top 10 of multiple datasets):")
    high_consensus = consensus_targets[consensus_targets['frequency'] >= 2]
    for idx, (_, row) in enumerate(high_consensus.head(10).iterrows(), 1):
        logger.info(f"  {idx}. {row['gene_symbol']}: {row['frequency']}/{len(dataset_names)} datasets "
                   f"({row['frequency_percentage']:.1f}%)")
    
    # 3. Save results
    overlap_df = pd.DataFrame(overlap_results).T
    overlap_file = tables_dir / 'cross_dataset_overlap_analysis.csv'
    overlap_df.to_csv(overlap_file)
    logger.info(f"\nSaved overlap analysis to {overlap_file}")
    
    consensus_file = tables_dir / 'consensus_targets_across_datasets.csv'
    consensus_targets.to_csv(consensus_file, index=False)
    logger.info(f"Saved consensus targets to {consensus_file}")
    
    # 4. Generate summary
    summary = {
        'n_datasets': len(dataset_names),
        'pairwise_overlaps': overlap_results,
        'consensus_targets_count': len(high_consensus),
        'top_consensus_targets': consensus_targets.head(10).to_dict('records')
    }
    
    import json
    summary_file = tables_dir / 'cross_dataset_analysis_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"Saved summary to {summary_file}")
    
    return summary, consensus_targets

def analyze_current_dataset_only(config_path="config/config.yaml"):
    """
    Analyze current dataset and prepare for multi-dataset analysis
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("PREPARING FOR MULTI-DATASET VALIDATION")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load current dataset results
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    logger.info(f"Current dataset (GSE183655): {len(ranked_targets)} targets")
    logger.info(f"Top 10 targets:")
    for idx, (_, row) in enumerate(ranked_targets.head(10).iterrows(), 1):
        gene = row.get('gene_symbol', row.get('gene_name', 'N/A'))
        score = row.get('combined_car_t_score', 0)
        logger.info(f"  {idx}. {gene}: {score:.2f}")
    
    # Create framework for when additional datasets are available
    logger.info("\n" + "="*80)
    logger.info("MULTI-DATASET ANALYSIS FRAMEWORK READY")
    logger.info("="*80)
    logger.info("\nTo perform cross-dataset analysis:")
    logger.info("1. Download additional meningioma scRNA-seq datasets")
    logger.info("2. Run pipeline on each dataset")
    logger.info("3. Load ranked targets from each dataset")
    logger.info("4. Call perform_cross_dataset_analysis() with all datasets")
    
    # Example usage (commented out until additional datasets available)
    example_code = """
# Example: When additional datasets are available
# ranked_targets_gse183655 = pd.read_csv('results/tables/ranked_car_t_targets.csv')
# ranked_targets_gse165341 = pd.read_csv('results/tables/ranked_car_t_targets_gse165341.csv')
# 
# summary, consensus = perform_cross_dataset_analysis(
#     ranked_targets_list=[ranked_targets_gse183655, ranked_targets_gse165341],
#     dataset_names=['GSE183655', 'GSE165341']
# )
"""
    
    logger.info("\nExample code (when additional datasets available):")
    logger.info(example_code)
    
    return ranked_targets

if __name__ == "__main__":
    analyze_current_dataset_only()

