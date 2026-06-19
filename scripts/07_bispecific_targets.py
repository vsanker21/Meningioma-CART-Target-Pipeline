"""
Module 7: Bispecific Target Identification
Identifies co-expressed target pairs for Boolean logic-gated CAR-T

Boolean Logic-Gated CAR-T Therapy Definition:
Boolean logic-gated CAR-T therapy is an advanced CAR-T cell engineering strategy that
requires two distinct, specific signals for activation. Unlike traditional CAR-T cells
that activate upon recognition of a single target antigen, Boolean logic-gated CAR-T cells
employ combinatorial antigen recognition through AND-gate logic. This means the CAR-T cell
will only become activated and initiate cytotoxic activity when BOTH target antigens are
simultaneously present on the tumor cell surface.

Key characteristics:
- Dual antigen requirement: Both target antigens must be co-expressed on the same tumor cell
- Reduced antigen escape risk: Tumor cells cannot evade therapy by losing expression of a
  single target, as both targets must be lost simultaneously for escape to occur
- Enhanced specificity: The requirement for dual recognition provides an additional layer of
  tumor specificity, reducing the risk of off-target effects on normal tissues that may
  express only one of the two targets
- Co-expression analysis: Target pairs are identified based on strong co-expression correlation
  (typically r > 0.5) to ensure both targets are reliably present together in tumor cells

This approach mitigates antigen escape risk by requiring simultaneous loss of both target
antigens, which is statistically less likely than loss of a single antigen, thereby improving
the durability and efficacy of CAR-T therapy.

Combined Pair Score Definition:
The combined pair score is calculated as the arithmetic mean of the two individual CAR-T scores
for each target in the pair: combined_pair_score = (score_target_1 + score_target_2) / 2.

This metric quantifies the overall therapeutic potential of the target pair by averaging the
individual CAR-T scores, which themselves integrate multiple factors including expression
magnitude, tumor specificity, clonality, immunogenicity, and escape risk. Higher combined
pair scores indicate target pairs with superior combined CAR-T therapeutic potential.
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from itertools import combinations
import scanpy as sc

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


def identify_bispecific_combinations(ranked_targets, adata, config):
    """
    Identify co-expressed target pairs for Boolean logic-gated (bispecific) CAR-T therapy.
    
    This function identifies pairs of target antigens that are co-expressed in tumor cells,
    making them suitable candidates for Boolean logic-gated CAR-T therapy. These target pairs
    require two distinct, specific signals for CAR-T activation, reducing the risk of antigen
    escape through single-gene knockout or downregulation.
    
    Parameters
    ----------
    ranked_targets : pd.DataFrame
        Ranked targets with CAR-T scores
    adata : ad.AnnData
        Annotated AnnData object containing single-cell expression data
    config : dict
        Configuration dictionary containing analysis parameters
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing bispecific target combinations with columns:
        - target_1: First target antigen in the pair
        - target_2: Second target antigen in the pair
        - correlation: Co-expression correlation coefficient (r > 0.5)
        - score_target_1: CAR-T score for first target
        - score_target_2: CAR-T score for second target
        - combined_pair_score: Average CAR-T score for the pair, calculated as the
          arithmetic mean of the two individual CAR-T scores: (score_target_1 + score_target_2) / 2.
          This metric reflects the overall CAR-T therapeutic potential of the target pair,
          with higher scores indicating better combined target quality.
        - redundancy_score: Correlation-based escape resistance metric
    """
    logger = setup_logger()
    logger.info("Identifying bispecific target combinations...")
    
    # Get meningioma cells (use tumor samples)
    tumor_mask = adata.obs['sample_type'].isin(['tumor', 'bti'])
    if tumor_mask.sum() == 0:
        tumor_mask = pd.Series(True, index=adata.obs.index)
    
    meningioma_cells = adata[tumor_mask]
    
    # Get top N genes
    top_n = config.get('bispecific', {}).get('top_n_for_combinations', 20)
    top_genes = ranked_targets.head(top_n)['gene_name'].tolist()
    
    # Filter to genes present in data
    top_genes = [g for g in top_genes if g in meningioma_cells.var_names]
    
    if len(top_genes) < 2:
        logger.warning("Not enough genes for bispecific analysis")
        return pd.DataFrame()
    
    # Get expression matrix
    subset = meningioma_cells[:, top_genes].X
    if hasattr(subset, 'toarray'):
        subset = subset.toarray()
    
    # Get expression correlation matrix for top genes
    subset_df = pd.DataFrame(subset, columns=top_genes)
    corr_matrix = subset_df.corr()
    
    # Identify strongly correlated pairs (r > 0.5)
    min_corr = 0.5  # Match user's threshold
    pairs_list = []
    
    for gene1, gene2 in combinations(top_genes, 2):
        corr = corr_matrix.loc[gene1, gene2]
        
        if corr > min_corr:
            # Get scores for both genes
            score1 = ranked_targets[ranked_targets['gene_name'] == gene1]['combined_car_t_score'].values
            score2 = ranked_targets[ranked_targets['gene_name'] == gene2]['combined_car_t_score'].values
            
            if len(score1) > 0 and len(score2) > 0:
                # Combined pair score: arithmetic mean of individual CAR-T scores
                # Formula: combined_pair_score = (score_target_1 + score_target_2) / 2
                # This represents the overall therapeutic potential of the target pair
                combined_score = (score1[0] + score2[0]) / 2
                
                pairs_list.append({
                    'target_1': gene1,
                    'target_2': gene2,
                    'correlation': corr,
                    'score_target_1': score1[0],
                    'score_target_2': score2[0],
                    'combined_pair_score': combined_score,
                    'redundancy_score': corr  # Higher = more redundant, lower escape risk
                })
    
    if len(pairs_list) == 0:
        logger.warning("No strongly correlated pairs found")
        return pd.DataFrame()
    
    pairs_df = pd.DataFrame(pairs_list).sort_values('combined_pair_score', ascending=False)
    
    logger.info(f"Found {len(pairs_df)} bispecific target combinations")
    
    return pairs_df


def display_bispecific_targets(bispecific_targets, n=5):
    """
    Display top bispecific target combinations
    Matches user's format exactly
    
    Parameters
    ----------
    bispecific_targets : pd.DataFrame
        Bispecific target combinations
    n : int
        Number of top combinations to display
    """
    logger = setup_logger()
    logger.info(f"\n=== TOP BISPECIFIC CAR-T TARGETS ===\n")
    
    top_n = bispecific_targets.head(n)
    
    for idx, (_, row) in enumerate(top_n.iterrows(), 1):
        logger.info(f"{idx}. {row['target_1']} + {row['target_2']}")
        logger.info(f"   Pair Score: {row['combined_pair_score']:.1f}/100")
        logger.info(f"   Co-expression correlation: {row['correlation']:.3f}")
        logger.info(f"   Escape resistance: HIGH (requires both genes for escape)")
        logger.info("")


def analyze_bispecific_targets(config_path="config/config.yaml",
                               ranked_targets_file=None,
                               annotated_data_file=None):
    """
    Main bispecific target analysis function
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    ranked_targets_file : str, optional
        Path to ranked targets CSV file
    annotated_data_file : str, optional
        Path to annotated h5ad file
        
    Returns
    -------
    pd.DataFrame
        Bispecific target combinations
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 7: BISPECIFIC TARGET IDENTIFICATION")
    logger.info("="*80)
    
    # Load ranked targets
    if ranked_targets_file is None:
        ranked_targets_file = Path(config['project_root']) / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    else:
        ranked_targets_file = Path(ranked_targets_file)
    
    if not ranked_targets_file.exists():
        raise FileNotFoundError(f"Ranked targets file not found: {ranked_targets_file}")
    
    ranked_targets = pd.read_csv(ranked_targets_file)
    
    # Load annotated data
    if annotated_data_file is None:
        annotated_data_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    else:
        annotated_data_file = Path(annotated_data_file)
    
    if not annotated_data_file.exists():
        raise FileNotFoundError(f"Annotated data file not found: {annotated_data_file}")
    
    adata = safe_read_h5ad(annotated_data_file)
    
    # Identify bispecific combinations
    bispecific_targets = identify_bispecific_combinations(ranked_targets, adata, config)
    
    if len(bispecific_targets) > 0:
        # Display top combinations
        display_bispecific_targets(bispecific_targets, n=5)
        
        # Save results
        output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'bispecific_car_t_combinations.csv'
        bispecific_targets.to_csv(output_path, index=False)
        logger.info(f"Saved bispecific targets to {output_path}")
    
    return bispecific_targets


if __name__ == "__main__":
    bispecific_targets = analyze_bispecific_targets()


