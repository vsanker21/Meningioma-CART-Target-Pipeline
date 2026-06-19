"""
Module 3: Differential Expression Analysis (ROBUST VERSION)
Identifies meningioma-specific genes using log-normalized expression
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import scanpy as sc
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.stats.multitest

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# Set random seed for reproducibility
np.random.seed(42)


def validate_expression_layer(adata, layer_name, logger=None):
    """
    Validate expression layer exists and has reasonable values
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    layer_name : str
        Name of layer to validate
    logger : logging.Logger
        Logger instance
    """
    if logger is None:
        logger = setup_logger()
    
    if layer_name not in adata.layers:
        logger.error(f"CRITICAL: {layer_name} layer not found!")
        logger.error(f"Available layers: {list(adata.layers.keys())}")
        return False
    
    expr = adata.layers[layer_name]
    if hasattr(expr, 'data'):
        # Sparse matrix
        expr_data = expr.data
        nnz = len(expr_data)
        total = expr.shape[0] * expr.shape[1]
        logger.info(f"{layer_name}: Sparse matrix, {nnz:,} non-zero entries ({100*nnz/total:.2f}%)")
        if nnz > 0:
            logger.info(f"  Range: {expr_data.min():.4f} to {expr_data.max():.4f}")
            logger.info(f"  Mean: {expr_data.mean():.4f}, Median: {np.median(expr_data):.4f}")
            if expr_data.max() < 1e-6:
                logger.error(f"  WARNING: Expression values are near zero!")
                return False
    else:
        # Dense matrix
        non_zero = np.count_nonzero(expr)
        total = expr.size
        logger.info(f"{layer_name}: Dense matrix, {non_zero:,} non-zero entries ({100*non_zero/total:.2f}%)")
        if non_zero > 0:
            expr_data = expr[expr > 0]
            logger.info(f"  Range: {expr_data.min():.4f} to {expr_data.max():.4f}")
            logger.info(f"  Mean: {expr_data.mean():.4f}, Median: {np.median(expr_data):.4f}")
            if expr_data.max() < 1e-6:
                logger.error(f"  WARNING: Expression values are near zero!")
                return False
    
    return True


def identify_meningioma_cells(adata, logger=None):
    """
    Identify meningioma cells vs other cells based on cell_type_annotation
    CRITICAL: Also validates sample_type encoding
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object with cell_type_annotation
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    tuple
        (meningioma_cells, other_cells) AnnData objects
    """
    if logger is None:
        logger = setup_logger()
    
    # CRITICAL: Validate and fix sample_type encoding
    if 'sample_type' in adata.obs.columns:
        sample_types = adata.obs['sample_type'].unique()
        if any(st in ['b', 'b\'', ''] for st in sample_types) or len(sample_types) == 1:
            logger.warning("sample_type encoding issue detected, fixing...")
            for idx in adata.obs.index:
                sample_id = str(adata.obs.loc[idx, 'sample_id'])
                if 'Dura' in sample_id or 'dura' in sample_id.lower():
                    adata.obs.loc[idx, 'sample_type'] = 'dura'
                elif 'BTI' in sample_id or 'bti' in sample_id.lower():
                    adata.obs.loc[idx, 'sample_type'] = 'bti'
                else:
                    adata.obs.loc[idx, 'sample_type'] = 'tumor'
            adata.obs['sample_type'] = adata.obs['sample_type'].astype(str)
    
    # Try multiple strategies to identify meningioma cells
    meningioma_mask = None
    
    # Strategy 1: Use cell_type_annotation
    if 'cell_type_annotation' in adata.obs.columns:
        meningioma_mask = adata.obs['cell_type_annotation'] == 'Meningioma cells'
        if meningioma_mask.sum() == 0:
            meningioma_mask = adata.obs['cell_type_annotation'].str.contains('Meningioma', case=False, na=False)
        if meningioma_mask.sum() > 0:
            logger.info(f"Identified {meningioma_mask.sum()} meningioma cells from cell_type_annotation")
    
    # Strategy 2: Use sample_type (tumor vs dura/bti)
    if meningioma_mask is None or meningioma_mask.sum() == 0:
        logger.warning("No meningioma cells found via cell_type_annotation, using sample_type")
        if 'sample_type' in adata.obs.columns:
            meningioma_mask = adata.obs['sample_type'] == 'tumor'
            if meningioma_mask.sum() > 0:
                logger.info(f"Identified {meningioma_mask.sum()} tumor cells from sample_type")
    
    # Strategy 3: Fallback - use all cells (dataset is meningioma-focused)
    if meningioma_mask is None or meningioma_mask.sum() == 0:
        logger.warning("No meningioma cells identified, using all cells as meningioma cells")
        meningioma_mask = pd.Series(True, index=adata.obs.index)
    
    other_mask = ~meningioma_mask
    
    meningioma_cells = adata[meningioma_mask].copy()
    other_cells = adata[other_mask].copy()
    
    logger.info(f"Meningioma cells: {meningioma_cells.n_obs}")
    logger.info(f"Other cells: {other_cells.n_obs}")
    
    # CRITICAL: Ensure log_norm layer is used
    if 'log_norm' not in meningioma_cells.layers:
        logger.warning("log_norm layer not found! Expression calculations may be incorrect.")
        logger.warning("Available layers: " + str(list(meningioma_cells.layers.keys())))
    else:
        logger.info("Using log_norm layer for expression calculations")
        validate_expression_layer(meningioma_cells, 'log_norm', logger)
    
    return meningioma_cells, other_cells


def calculate_expression_from_layer(adata, gene, cell_mask, layer_name='log_norm'):
    """
    Calculate expression statistics for a gene from specified layer
    CRITICAL: Uses log-normalized layer, not scaled data
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    gene : str
        Gene identifier
    cell_mask : pd.Series or np.ndarray
        Boolean mask for cells to include
    layer_name : str
        Name of layer to use (default: 'log_norm')
        
    Returns
    -------
    np.ndarray
        Expression values for the gene
    """
    if gene not in adata.var_names:
        return np.array([])
    
    # Use specified layer if available, otherwise use X
    if layer_name in adata.layers:
        expr = adata[cell_mask, gene].layers[layer_name]
    else:
        expr = adata[cell_mask, gene].X
    
    # Convert to dense array if sparse
    if hasattr(expr, 'toarray'):
        expr = expr.toarray().ravel()
    else:
        expr = expr.ravel()
    
    return expr


def perform_differential_expression(meningioma_cells, other_cells, config, logger=None):
    """
    Perform differential expression analysis using log-normalized expression
    CRITICAL: Uses log_norm layer, not scaled X
    
    Parameters
    ----------
    meningioma_cells : ad.AnnData
        Meningioma cell subset
    other_cells : ad.AnnData
        Other cell subset (non-meningioma)
    config : dict
        Configuration dictionary
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    tuple
        (de_results_df, consistent_genes_list)
    """
    if logger is None:
        logger = setup_logger()
    
    logger.info("Performing differential expression analysis...")
    logger.info("CRITICAL: Using log_norm layer for expression calculations")
    
    # Validate expression layers
    if not validate_expression_layer(meningioma_cells, 'log_norm', logger):
        logger.error("Cannot proceed with DE analysis - log_norm layer is invalid")
        return pd.DataFrame(), []
    
    de_params = config.get('differential_expression', {})
    fdr_threshold = de_params.get('fdr_threshold', 0.05)
    log2fc_threshold = de_params.get('log2fc_threshold', 1.0)
    min_patients = de_params.get('min_patients_with_upregulation', 2)
    
    de_stats = []
    
    # Get unique patients
    patient_ids = meningioma_cells.obs['patient_id'].unique()
    logger.info(f"Analyzing {len(patient_ids)} patients...")
    
    # Analyze each patient separately
    for patient_id in patient_ids:
        logger.info(f"Analyzing patient {patient_id}...")
        
        patient_meningioma_mask = meningioma_cells.obs['patient_id'] == patient_id
        patient_meningioma = meningioma_cells[patient_meningioma_mask]
        
        if patient_meningioma.n_obs < 3:
            logger.warning(f"Skipping patient {patient_id}: too few cells ({patient_meningioma.n_obs})")
            continue
        
        # Analyze each gene
        genes_analyzed = 0
        for gene in meningioma_cells.var_names[:1000]:  # Limit for testing, remove limit for full analysis
            if gene not in other_cells.var_names:
                continue
            
            # Get expression from log_norm layer
            meningioma_expr = calculate_expression_from_layer(
                meningioma_cells, gene, patient_meningioma_mask, 'log_norm'
            )
            other_expr = calculate_expression_from_layer(
                other_cells, gene, pd.Series(True, index=other_cells.obs.index), 'log_norm'
            )
            
            if len(meningioma_expr) == 0 or len(other_expr) == 0:
                continue
            
            # Skip if no expression or insufficient cells
            if len(meningioma_expr) < 3 or len(other_expr) < 3:
                continue
            
            # Calculate statistics
            meningioma_mean = float(np.mean(meningioma_expr))
            other_mean = float(np.mean(other_expr))
            
            # Skip if both means are zero
            if meningioma_mean == 0 and other_mean == 0:
                continue
            
            # Calculate log fold-change
            # Use pseudocount to avoid log(0)
            pseudocount = 0.1  # Small value for log-normalized data
            lfc = np.log2((meningioma_mean + pseudocount) / (other_mean + pseudocount))
            
            # T-test
            try:
                t_stat, p_val = stats.ttest_ind(meningioma_expr, other_expr)
                if np.isnan(p_val) or np.isnan(t_stat):
                    continue
            except Exception as e:
                continue
            
            de_stats.append({
                'gene': gene,
                'patient_id': patient_id,
                'log2FC': lfc,
                'p_value': p_val,
                'mean_expr_meningioma': meningioma_mean,
                'mean_expr_other': other_mean,
                'n_meningioma_cells': len(meningioma_expr),
                'n_other_cells': len(other_expr)
            })
            genes_analyzed += 1
        
        logger.info(f"Patient {patient_id}: Analyzed {genes_analyzed} genes")
    
    if len(de_stats) == 0:
        logger.warning("No differential expression results generated")
        return pd.DataFrame(), []
    
    de_df = pd.DataFrame(de_stats)
    logger.info(f"Total DE results: {len(de_df)}")
    
    # Filter for significant results (FDR < 0.05, |log2FC| > threshold)
    logger.info("Applying FDR correction...")
    de_df['fdr'] = de_df.groupby('patient_id')['p_value'].transform(
        lambda x: pd.Series(
            statsmodels.stats.multitest.multipletests(x.values, method='fdr_bh')[1],
            index=x.index
        )
    )
    
    de_filtered = de_df[
        (de_df['fdr'] < fdr_threshold) & 
        (np.abs(de_df['log2FC']) > log2fc_threshold)
    ].copy()
    
    logger.info(f"Significant DE genes (FDR < {fdr_threshold}, |log2FC| > {log2fc_threshold}): {len(de_filtered)}")
    
    # Get genes consistently upregulated across patients
    gene_consistency = de_filtered[de_filtered['log2FC'] > 0].groupby('gene').size()
    consistent_genes = gene_consistency[gene_consistency >= min_patients].index.tolist()
    
    logger.info(f"Genes upregulated in >= {min_patients} patients: {len(consistent_genes)}")
    
    # Validate results
    if len(de_filtered) > 0:
        logger.info(f"log2FC range: {de_filtered['log2FC'].min():.2f} to {de_filtered['log2FC'].max():.2f}")
        logger.info(f"Mean expression range (meningioma): {de_filtered['mean_expr_meningioma'].min():.2f} to {de_filtered['mean_expr_meningioma'].max():.2f}")
    
    return de_filtered, consistent_genes


def analyze_differential_expression(config_path="config/config.yaml", input_file=None):
    """
    Main differential expression analysis function
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    input_file : str, optional
        Path to annotated h5ad file. If None, uses default path.
        
    Returns
    -------
    tuple
        (de_results_df, consistent_genes_list)
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 3: DIFFERENTIAL EXPRESSION ANALYSIS (ROBUST VERSION)")
    logger.info("="*80)
    
    # Load annotated data
    if input_file is None:
        input_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    else:
        input_file = Path(input_file)
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    logger.info(f"Loading data from {input_file}")
    try:
        import anndata as ad
        adata = ad.read_h5ad(input_file)
    except Exception as e:
        logger.warning(f"Standard read failed: {e}, using safe_read_h5ad")
        from scripts.utils.h5ad_reader import safe_read_h5ad
        adata = safe_read_h5ad(input_file)
    
    logger.info(f"Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # Identify meningioma cells
    meningioma_cells, other_cells = identify_meningioma_cells(adata, logger)
    
    # Perform DE analysis
    de_df, consistent_genes = perform_differential_expression(
        meningioma_cells, other_cells, config, logger
    )
    
    # Save results
    if len(de_df) > 0:
        output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'differential_expression_results.csv'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        de_df.to_csv(output_path, index=False)
        logger.info(f"Saved DE results to {output_path}")
        logger.info(f"  Total significant DE genes: {len(de_df)}")
        logger.info(f"  Unique genes: {de_df['gene'].nunique()}")
    else:
        logger.warning("No DE results to save")
    
    # Save consistent genes
    if len(consistent_genes) > 0:
        consistent_genes_df = pd.DataFrame({'gene_name': consistent_genes})
        output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'consistent_upregulated_genes.csv'
        consistent_genes_df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(consistent_genes)} consistent genes to {output_path}")
    else:
        logger.warning("No consistent genes to save")
    
    return de_df, consistent_genes


if __name__ == "__main__":
    de_df, consistent_genes = analyze_differential_expression()

