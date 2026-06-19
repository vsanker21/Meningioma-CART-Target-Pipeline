"""
Module 3: Differential Expression Analysis
Identifies meningioma-specific genes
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
from scripts.utils.h5ad_reader import safe_read_h5ad


def identify_meningioma_cells(adata, config=None):
    """
    Identify meningioma cells vs other cells based on cell_type_annotation
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object with cell_type_annotation
        
    Returns
    -------
    tuple
        (meningioma_cells, other_cells) AnnData objects
    """
    logger = setup_logger()
    config = config or {}
    metadata_cfg = config.get('metadata', {})

    def _clean_series(series):
        def _normalize_value(val):
            if isinstance(val, bytes):
                try:
                    return val.decode('utf-8').strip()
                except UnicodeDecodeError:
                    return val.decode('latin-1', errors='ignore').strip()
            return str(val).strip()

        return series.apply(_normalize_value)

    # Candidate columns for explicit cell type annotations
    candidate_cell_cols = metadata_cfg.get('cell_type_columns', []) or []
    default_cell_cols = ['cell_type_annotation', 'predicted_cell_type', 'cell_type', 'annotation', 'celltype']
    for col in default_cell_cols:
        if col not in candidate_cell_cols:
            candidate_cell_cols.append(col)

    meningioma_mask = None
    other_mask = None

    # Strategy 1: direct cell type annotations containing "Meningioma"
    for col in candidate_cell_cols:
        if col in adata.obs.columns:
            values = _clean_series(adata.obs[col])
            mask = values.str.contains('meningioma', case=False, na=False)
            if mask.sum() > 0:
                meningioma_mask = mask
                other_mask = ~mask
                logger.info(f"Identified meningioma cells using column '{col}'")
                break

    # Strategy 2: use configured sample type labels
    if meningioma_mask is None or meningioma_mask.sum() == 0:
        sample_type_candidates = []
        if metadata_cfg.get('sample_type_column'):
            sample_type_candidates.append(metadata_cfg['sample_type_column'])
        sample_type_candidates.extend(['sample_type', 'SampleType'])

        tumor_labels = {lab.lower() for lab in metadata_cfg.get('tumor_sample_labels', [])}
        if not tumor_labels:
            tumor_labels = {'tumor', 'meningioma'}
        control_labels = {lab.lower() for lab in metadata_cfg.get('control_sample_labels', [])}
        if not control_labels:
            control_labels = {'dura', 'control', 'normal', 'bti', 'blood', 'pbmc'}

        for col in sample_type_candidates:
            if col in adata.obs.columns:
                values = _clean_series(adata.obs[col]).str.lower()
                tumor_mask = values.isin(tumor_labels)
                control_mask = values.isin(control_labels)

                if tumor_mask.sum() == 0:
                    continue

                if control_mask.sum() == 0:
                    logger.warning(
                        f"No control labels found in '{col}'. Using non-tumor cells as controls."
                    )
                    control_mask = ~tumor_mask

                meningioma_mask = tumor_mask
                other_mask = control_mask
                logger.info(
                    f"Identified meningioma cells using sample type column '{col}' "
                    f"(tumor cells={meningioma_mask.sum()}, control cells={other_mask.sum()})"
                )
                break

    # Strategy 3: fallback to patient grouping if available
    if meningioma_mask is None or meningioma_mask.sum() == 0:
        patient_col = metadata_cfg.get('patient_id_column') or 'patient_id'
        if patient_col in adata.obs.columns:
            values = _clean_series(adata.obs[patient_col])
            if values.nunique() > 1:
                # Use the first patient as meningioma (assuming patient groups correspond to tumors)
                first_patient = values.iloc[0]
                meningioma_mask = values == first_patient
                other_mask = values != first_patient
                logger.warning(
                    f"Falling back to patient-based split using '{patient_col}'. "
                    f"Assigning patient '{first_patient}' as meningioma group."
                )

    if meningioma_mask is None or meningioma_mask.sum() == 0:
        logger.warning("No meningioma cells identified from annotations. Using all cells as meningioma cells.")
        meningioma_mask = pd.Series(True, index=adata.obs.index)
        other_mask = pd.Series(False, index=adata.obs.index)
    elif not isinstance(meningioma_mask, pd.Series):
        meningioma_mask = pd.Series(meningioma_mask, index=adata.obs.index)
        other_mask = pd.Series(other_mask, index=adata.obs.index)
    else:
        # Ensure masks are aligned and boolean
        meningioma_mask = meningioma_mask.astype(bool)
        other_mask = other_mask.astype(bool)
    
    meningioma_cells = adata[meningioma_mask].copy()
    other_cells = adata[other_mask].copy()
    
    logger.info(f"Meningioma cells: {meningioma_cells.n_obs}")
    logger.info(f"Other cells: {other_cells.n_obs}")
    
    return meningioma_cells, other_cells


def perform_differential_expression(meningioma_cells, other_cells, config):
    """
    Perform differential expression analysis using scanpy's rank_genes_groups
    Matches user's approach: meningioma cells vs all other cells
    
    Parameters
    ----------
    meningioma_cells : ad.AnnData
        Meningioma cell subset
    other_cells : ad.AnnData
        Other cell subset (non-meningioma)
    config : dict
        Configuration dictionary
        
    Returns
    -------
    tuple
        (de_results_df, consistent_genes_list)
    """
    logger = setup_logger()
    logger.info("Performing differential expression analysis...")
    
    de_params = config.get('differential_expression', {})
    fdr_threshold = de_params.get('fdr_threshold', 0.05)
    log2fc_threshold = de_params.get('log2fc_threshold', 1.0)
    min_patients = de_params.get('min_patients_with_upregulation', 2)
    
    # Differential expression: Meningioma cells vs. all other cells
    # Use scanpy's rank_genes_groups with patient_id as groupby
    logger.info("Running scanpy rank_genes_groups...")
    sc.tl.rank_genes_groups(
        meningioma_cells,
        groupby='patient_id',
        method='t-test',
        key_added='meningioma_diff'
    )
    
    # Extract results
    if 'meningioma_diff' not in meningioma_cells.uns:
        logger.warning("rank_genes_groups failed, falling back to manual calculation")
        return perform_differential_expression_manual(meningioma_cells, other_cells, config)
    
    de_results = pd.DataFrame(meningioma_cells.uns['meningioma_diff']['names'])
    
    # Convert to longer format and add statistics
    logger.info("Extracting DE statistics...")
    de_stats = []
    
    for idx, row in de_results.iterrows():
        for patient_id in de_results.columns:
            gene = row[patient_id]
            
            if pd.isna(gene) or gene not in meningioma_cells.var_names:
                continue
            
            # Get expression values for this patient's meningioma cells
            patient_meningioma = meningioma_cells[
                meningioma_cells.obs['patient_id'] == patient_id
            ]
            
            if patient_meningioma.n_obs == 0:
                continue
            
            meningioma_expr = patient_meningioma[:, gene].X
            if hasattr(meningioma_expr, 'toarray'):
                meningioma_expr = meningioma_expr.toarray().ravel()
            else:
                meningioma_expr = meningioma_expr.ravel()
            
            # Get expression from all other cells
            if gene not in other_cells.var_names:
                continue
            
            other_expr = other_cells[:, gene].X
            if hasattr(other_expr, 'toarray'):
                other_expr = other_expr.toarray().ravel()
            else:
                other_expr = other_expr.ravel()
            
            # Skip if no expression or insufficient cells
            if np.sum(meningioma_expr) == 0 and np.sum(other_expr) == 0:
                continue
            
            if len(meningioma_expr) < 3 or len(other_expr) < 3:
                continue
            
            # T-test
            try:
                t_stat, p_val = stats.ttest_ind(meningioma_expr, other_expr)
                if np.isnan(p_val) or np.isnan(t_stat):
                    continue
            except:
                continue
            
            # Calculate log fold-change
            meningioma_mean = np.mean(meningioma_expr) + 1e-6
            other_mean = np.mean(other_expr) + 1e-6
            lfc = np.log2(meningioma_mean / other_mean)
            
            de_stats.append({
                'gene': gene,
                'patient_id': patient_id,
                'log2FC': lfc,
                'p_value': p_val,
                'mean_expr_meningioma': meningioma_mean,
                'mean_expr_other': other_mean
            })
    
    de_df = pd.DataFrame(de_stats)
    
    if len(de_df) == 0:
        logger.warning("No differential expression results generated")
        return pd.DataFrame(), []
    
    # Filter for significant results (FDR < 0.05, |log2FC| > 1)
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
    
    logger.info(f"Significant DE genes: {len(de_filtered)}")
    
    # Get genes consistently upregulated across patients
    gene_consistency = de_filtered[de_filtered['log2FC'] > 0].groupby('gene').size()
    consistent_genes = gene_consistency[gene_consistency >= min_patients].index.tolist()
    
    logger.info(f"Genes upregulated in >= {min_patients} patients: {len(consistent_genes)}")
    
    return de_filtered, consistent_genes


def perform_differential_expression_manual(meningioma_cells, other_cells, config):
    """
    Fallback manual DE analysis if scanpy rank_genes_groups fails
    """
    logger = setup_logger()
    logger.info("Using manual DE analysis...")
    
    de_params = config.get('differential_expression', {})
    fdr_threshold = de_params.get('fdr_threshold', 0.05)
    log2fc_threshold = de_params.get('log2fc_threshold', 1.0)
    min_patients = de_params.get('min_patients_with_upregulation', 2)
    
    de_stats = []
    
    for patient_id in meningioma_cells.obs['patient_id'].unique():
        logger.info(f"Analyzing patient {patient_id}...")
        
        patient_meningioma = meningioma_cells[
            meningioma_cells.obs['patient_id'] == patient_id
        ]
        
        if patient_meningioma.n_obs == 0:
            continue
        
        for gene in meningioma_cells.var_names:
            if gene not in other_cells.var_names:
                continue
            
            meningioma_expr = patient_meningioma[:, gene].X
            if hasattr(meningioma_expr, 'toarray'):
                meningioma_expr = meningioma_expr.toarray().ravel()
            else:
                meningioma_expr = meningioma_expr.ravel()
            
            other_expr = other_cells[:, gene].X
            if hasattr(other_expr, 'toarray'):
                other_expr = other_expr.toarray().ravel()
            else:
                other_expr = other_expr.ravel()
            
            if np.sum(meningioma_expr) == 0 and np.sum(other_expr) == 0:
                continue
            
            if len(meningioma_expr) < 3 or len(other_expr) < 3:
                continue
            
            try:
                t_stat, p_val = stats.ttest_ind(meningioma_expr, other_expr)
                if np.isnan(p_val) or np.isnan(t_stat):
                    continue
            except:
                continue
            
            meningioma_mean = np.mean(meningioma_expr) + 1e-6
            other_mean = np.mean(other_expr) + 1e-6
            lfc = np.log2(meningioma_mean / other_mean)
            
            de_stats.append({
                'gene': gene,
                'patient_id': patient_id,
                'log2FC': lfc,
                'p_value': p_val,
                'mean_expr_meningioma': meningioma_mean,
                'mean_expr_other': other_mean
            })
    
    de_df = pd.DataFrame(de_stats)
    
    if len(de_df) == 0:
        return pd.DataFrame(), []
    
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
    
    gene_consistency = de_filtered[de_filtered['log2FC'] > 0].groupby('gene').size()
    consistent_genes = gene_consistency[gene_consistency >= min_patients].index.tolist()
    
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
    logger.info("MODULE 3: DIFFERENTIAL EXPRESSION ANALYSIS")
    logger.info("="*80)
    
    # Load annotated data
    if input_file is None:
        input_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    else:
        input_file = Path(input_file)
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    logger.info(f"Loading data from {input_file}")
    adata = safe_read_h5ad(input_file)
    
    # Identify meningioma cells
    meningioma_cells, other_cells = identify_meningioma_cells(adata, config)
    
    # Perform DE analysis
    de_df, consistent_genes = perform_differential_expression(
        meningioma_cells, other_cells, config
    )
    
    # Save results
    if len(de_df) > 0:
        output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'differential_expression_results.csv'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        de_df.to_csv(output_path, index=False)
        logger.info(f"Saved DE results to {output_path}")
    else:
        logger.warning("No DE results to save")
    
    # Save consistent genes
    consistent_genes_df = pd.DataFrame({'gene_name': consistent_genes})
    output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'consistent_upregulated_genes.csv'
    consistent_genes_df.to_csv(output_path, index=False)
    logger.info(f"Saved consistent genes to {output_path}")
    
    return de_df, consistent_genes


if __name__ == "__main__":
    de_df, consistent_genes = analyze_differential_expression()

