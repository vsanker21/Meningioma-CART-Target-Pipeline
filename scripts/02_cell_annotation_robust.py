"""
Module 2: Cell Type Annotation (ROBUST VERSION)
Performs dimensionality reduction, clustering, and cell type annotation
with proper normalization and encoding
"""
import sys
import logging
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import time
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

sc.settings.verbosity = 3
sc.settings.set_figure_params(dpi=80, facecolor='white')

# Set random seed for reproducibility
np.random.seed(42)
import random
random.seed(42)

MODULE_LOGGER_NAME = "cart_discovery.module02"


def flush_logger_handlers(logger: logging.Logger) -> None:
    """Force flush all logger handlers (helps ensure Windows consoles update)."""
    for handler in logger.handlers:
        try:
            handler.flush()
        except Exception:
            continue


def log_progress(logger: logging.Logger, message: str, level: int = logging.INFO, flush: bool = True) -> None:
    """Emit a log message with optional immediate handler flush."""
    if level == logging.INFO:
        logger.info(message)
    elif level == logging.WARNING:
        logger.warning(message)
    elif level == logging.ERROR:
        logger.error(message)
    else:
        logger.log(level, message)

    if flush:
        flush_logger_handlers(logger)


@contextmanager
def log_stage(logger: logging.Logger, stage_name: str):
    """Context manager to log start/finish (with timing) for processing stages."""
    start_time = time.perf_counter()
    log_progress(logger, f"[START] {stage_name}")
    try:
        yield
    except Exception:
        logger.exception(f"Exception while running stage '{stage_name}'")
        log_progress(logger, f"[FAILED] {stage_name}", level=logging.ERROR)
        raise
    else:
        elapsed = time.perf_counter() - start_time
        log_progress(logger, f"[COMPLETE] {stage_name} in {elapsed:.2f}s")


def get_module_logger(logger=None):
    if logger is not None:
        return logger
    existing = logging.getLogger(MODULE_LOGGER_NAME)
    if existing.handlers:
        return existing
    return setup_logger(name=MODULE_LOGGER_NAME)


def validate_expression_data(adata, stage="", logger=None):
    """
    Validate expression data after normalization
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    stage : str
        Stage name for logging
    logger : logging.Logger
        Logger instance
    """
    logger = get_module_logger(logger)
    
    logger.info(f"=== Expression Data Validation at {stage} ===")
    
    # Check if raw counts are stored
    if 'raw_counts' in adata.layers:
        logger.info("✓ Raw counts layer found")
        raw_expr = adata.layers['raw_counts']
        if hasattr(raw_expr, 'data'):
            logger.info(f"  Raw counts range: {raw_expr.data.min():.0f} to {raw_expr.data.max():.0f}")
        else:
            logger.info(f"  Raw counts range: {raw_expr.min():.0f} to {raw_expr.max():.0f}")
    else:
        logger.warning("⚠️  Raw counts layer not found")
    
    # Check normalized data
    if 'log_norm' in adata.layers:
        logger.info("✓ Log-normalized layer found")
        log_expr = adata.layers['log_norm']
        if hasattr(log_expr, 'data'):
            logger.info(f"  Log-norm range: {log_expr.data.min():.2f} to {log_expr.data.max():.2f}")
        else:
            logger.info(f"  Log-norm range: {log_expr.min():.2f} to {log_expr.max():.2f}")
    
    # Check current X
    if sparse.issparse(adata.X):
        logger.info(
            f"Current X (sparse): range {adata.X.data.min():.2f} to {adata.X.data.max():.2f}"
        )
    else:
        dense_view = np.asarray(adata.X)
        logger.info(
            f"Current X (dense): range {dense_view.min():.2f} to {dense_view.max():.2f}"
        )
    
    logger.info("="*80)


def normalize_and_scale(adata, config, logger=None):
    """
    Normalize and scale the data
    CRITICAL: Store raw counts and log-normalized data properly
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        Normalized and scaled AnnData object
    """
    logger = get_module_logger(logger)
    log_progress(logger, "Starting normalization and scaling")
    
    # CRITICAL: Store raw counts if not already stored
    if 'raw_counts' not in adata.layers:
        log_progress(logger, "Storing raw counts layer before normalization")
        adata.layers['raw_counts'] = adata.X.copy()
    else:
        log_progress(logger, "Raw counts layer already present; skipping re-assignment")
    
    # CRITICAL: Normalization - use raw counts
    with log_stage(logger, f"Normalize total counts (target_sum={config['analysis']['target_sum']})"):
        sc.pp.normalize_total(adata, target_sum=config['analysis']['target_sum'])
    
    # CRITICAL: Log-transform
    with log_stage(logger, "Apply log1p transformation"):
        sc.pp.log1p(adata)
    
    # Store log-normalized counts for downstream analysis
    adata.layers['log_norm'] = adata.X.copy()

    # Validate normalization
    if hasattr(adata.X, 'data'):
        expr_sample = adata.X.data[:1000] if len(adata.X.data) > 1000 else adata.X.data
    else:
        expr_sample = adata.X.flatten()[:10000]
        expr_sample = expr_sample[expr_sample > 0]
    
    if expr_sample.size > 0:
        log_progress(logger, f"After normalization sample stats — range {expr_sample.min():.2f} to {expr_sample.max():.2f}")
        log_progress(logger, f"  Mean: {expr_sample.mean():.2f}, Median: {np.median(expr_sample):.2f}", flush=False)
    else:
        log_progress(logger, "No non-zero expression values sampled after normalization", level=logging.WARNING)
    
    if expr_sample.size > 0 and expr_sample.max() < 1e-6:
        log_progress(logger, "⚠️  CRITICAL: Expression values still near zero after normalization!", level=logging.ERROR)
        log_progress(logger, "  This suggests normalization failed or data is already normalized", level=logging.ERROR)
    else:
        log_progress(logger, "✓ Normalization successful")
    
    # Highly variable genes
    with log_stage(logger, "Identify highly variable genes"):
        try:
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=config['analysis']['n_top_genes'],
                batch_key='patient_id',
                flavor='seurat_v3',
                subset=False
            )
        except ImportError:
            log_progress(logger, "seurat_v3 flavor requires scikit-misc, using seurat instead", level=logging.WARNING)
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=config['analysis']['n_top_genes'],
                batch_key='patient_id',
                flavor='seurat',
                subset=False
            )
    
    log_progress(logger, f"Found {adata.var['highly_variable'].sum()} highly variable genes")
    
    # Scale (for PCA/dimensionality reduction only)
    with log_stage(logger, "Scale data for PCA"):
        sc.pp.scale(adata, max_value=10)
    
    # Validate after normalization
    validate_expression_data(adata, "After normalization", logger)
    log_progress(logger, "Normalization and scaling complete")
    
    return adata


def dimensionality_reduction(adata, config, logger=None):
    """
    Perform PCA and UMAP
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        AnnData object with PCA and UMAP
    """
    logger = get_module_logger(logger)
    log_progress(logger, "Starting dimensionality reduction")
    
    # PCA
    with log_stage(logger, f"Compute PCA ({config['analysis']['n_pcs']} components)"):
        sc.tl.pca(adata, n_comps=config['analysis']['n_pcs'], svd_solver='arpack', random_state=42)
    
    # Neighborhood graph
    with log_stage(logger, f"Build neighborhood graph (n_neighbors={config['analysis']['n_neighbors']})"):
        sc.pp.neighbors(adata, n_neighbors=config['analysis']['n_neighbors'], n_pcs=30, random_state=42)
    
    # UMAP
    with log_stage(logger, "Compute UMAP embedding"):
        sc.tl.umap(adata, random_state=42)
    
    # Leiden clustering at multiple resolutions
    for res in config['analysis']['leiden_resolutions']:
        with log_stage(logger, f"Leiden clustering at resolution {res}"):
            sc.tl.leiden(adata, resolution=res, key_added=f'leiden_{res}', random_state=42)
    
    log_progress(logger, "Dimensionality reduction complete")
    
    return adata


def annotate_cell_types(adata, config, logger=None):
    """
    Annotate cell types using marker genes
    CRITICAL: Ensure annotations are stored as strings
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        AnnData object with cell type annotations
    """
    logger = get_module_logger(logger)
    log_progress(logger, "Starting cell type annotation")
    
    # Convert config markers to proper format
    cell_type_markers = {}
    for key, value in config['cell_type_markers'].items():
        cell_type_name = key.replace('_', ' ')
        cell_type_markers[cell_type_name] = {
            'positive': value['positive'],
            'negative': value['negative']
        }
    
    # Use log-normalized data for scoring
    if 'log_norm' in adata.layers:
        # Temporarily use log-normalized data for scoring
        original_X = adata.X.copy()
        adata.X = adata.layers['log_norm'].copy()
    
    # Calculate marker scores
    for cell_type, markers in cell_type_markers.items():
        positive_genes = [g for g in markers['positive'] if g in adata.var_names]
        negative_genes = [g for g in markers['negative'] if g in adata.var_names]
        log_progress(
            logger,
            f"Scoring markers for {cell_type}: {len(positive_genes)} positive, {len(negative_genes)} negative genes",
        )

        if len(positive_genes) > 0:
            with log_stage(logger, f"{cell_type} positive marker scoring"):
                sc.tl.score_genes(adata, positive_genes, score_name=f'{cell_type}_score_pos', use_raw=False)
        
        if len(negative_genes) > 0:
            with log_stage(logger, f"{cell_type} negative marker scoring"):
                sc.tl.score_genes(adata, negative_genes, score_name=f'{cell_type}_score_neg', use_raw=False)
        
        # Combined score
        if len(positive_genes) > 0 and len(negative_genes) > 0:
            adata.obs[f'{cell_type}_score'] = (
                adata.obs[f'{cell_type}_score_pos'] - 
                adata.obs[f'{cell_type}_score_neg']
            )
        elif len(positive_genes) > 0:
            adata.obs[f'{cell_type}_score'] = adata.obs[f'{cell_type}_score_pos']
        else:
            adata.obs[f'{cell_type}_score'] = 0
    
    # Restore original X if we switched it
    if 'log_norm' in adata.layers:
        adata.X = original_X
    
    # Assign cell type based on highest score
    score_cols = [col for col in adata.obs.columns 
                  if col.endswith('_score') and not col.endswith('_pos') and not col.endswith('_neg')]
    
    if len(score_cols) > 0:
        adata.obs['predicted_cell_type'] = (
            adata.obs[score_cols].idxmax(axis=1).str.replace('_score', '')
        )
        
        # Filter low-confidence annotations
        max_scores = adata.obs[score_cols].max(axis=1)
        adata.obs.loc[max_scores < 0.1, 'predicted_cell_type'] = 'Unknown'
    else:
        adata.obs['predicted_cell_type'] = 'Unknown'
    
    # CRITICAL: Ensure predicted_cell_type is string type
    adata.obs['predicted_cell_type'] = adata.obs['predicted_cell_type'].astype(str)
    
    # Also use reference-based annotation
    with log_stage(logger, "Reference-based annotation"):
        adata = reference_based_annotation(adata, cell_type_markers, logger)
    
    # CRITICAL: Ensure cell_type_annotation is string type
    adata.obs['cell_type_annotation'] = adata.obs['cell_type_annotation'].astype(str)
    
    log_progress(logger, "Cell type distribution:")
    log_progress(logger, str(adata.obs['cell_type_annotation'].value_counts()), flush=False)
    
    return adata


def reference_based_annotation(adata, cell_type_markers, logger=None):
    """
    Reference-based cell type annotation using cosine similarity
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    cell_type_markers : dict
        Dictionary of cell type markers
        
    Returns
    -------
    ad.AnnData
        AnnData object with reference-based annotations
    """
    logger = get_module_logger(logger)
    log_progress(logger, "Running reference-based annotation via cosine similarity")
    
    # Use log-normalized data for annotation
    if 'log_norm' in adata.layers:
        X_for_annotation = adata.layers['log_norm']
        if hasattr(X_for_annotation, 'toarray'):
            X_full = X_for_annotation.toarray()
        else:
            X_full = X_for_annotation
    else:
        if hasattr(adata.X, 'toarray'):
            X_full = adata.X.toarray()
        else:
            X_full = adata.X
    
    # Create reference expression profiles for each cell type
    reference_profiles = {}
    
    for cell_type, markers in cell_type_markers.items():
        positive_markers = [g for g in markers['positive'] if g in adata.var_names]
        
        if len(positive_markers) == 0:
            continue
        
        # Create reference profile: mean expression of positive markers across all cells
        try:
            marker_indices = [adata.var_names.get_loc(g) for g in positive_markers if g in adata.var_names]
            if len(marker_indices) > 0:
                marker_expr = X_full[:, marker_indices]
                reference_profiles[cell_type] = marker_expr.mean(axis=0)
        except Exception as e:
            log_progress(logger, f"Error creating reference profile for {cell_type}: {e}", level=logging.WARNING)
            continue
    
    if len(reference_profiles) == 0:
        log_progress(logger, "No reference profiles created, using predicted_cell_type", level=logging.WARNING)
        adata.obs['cell_type_annotation'] = adata.obs.get('predicted_cell_type', 'Unknown')
        adata.obs['cell_type_annotation'] = adata.obs['cell_type_annotation'].astype(str)
        return adata
    
    # Build reference array for cosine similarity
    all_marker_genes = set()
    for markers in cell_type_markers.values():
        all_marker_genes.update([g for g in markers['positive'] if g in adata.var_names])
    all_marker_genes = sorted(list(all_marker_genes))
    
    if len(all_marker_genes) == 0:
        log_progress(logger, "No marker genes found, using predicted_cell_type", level=logging.WARNING)
        adata.obs['cell_type_annotation'] = adata.obs.get('predicted_cell_type', 'Unknown')
        adata.obs['cell_type_annotation'] = adata.obs['cell_type_annotation'].astype(str)
        return adata
    
    # Build reference profiles
    reference_list = []
    reference_names = []
    
    for cell_type, markers in cell_type_markers.items():
        if cell_type not in reference_profiles:
            continue
        
        positive_markers = [g for g in markers['positive'] if g in adata.var_names]
        if len(positive_markers) == 0:
            continue
        
        # Create reference profile vector for all genes (zeros for non-markers)
        ref_profile = np.zeros(X_full.shape[1])
        
        # Fill in marker gene positions
        for i, gene in enumerate(positive_markers):
            if gene in adata.var_names and i < len(reference_profiles[cell_type]):
                gene_idx = adata.var_names.get_loc(gene)
                ref_profile[gene_idx] = reference_profiles[cell_type][i]
        
        reference_list.append(ref_profile)
        reference_names.append(cell_type)
    
    if len(reference_list) == 0:
        log_progress(logger, "No valid reference profiles, using predicted_cell_type", level=logging.WARNING)
        adata.obs['cell_type_annotation'] = adata.obs.get('predicted_cell_type', 'Unknown')
        adata.obs['cell_type_annotation'] = adata.obs['cell_type_annotation'].astype(str)
        return adata
    
    # Calculate cosine similarity
    reference_array = np.array(reference_list)
    similarities = cosine_similarity(X_full, reference_array)
    
    # Assign cell type based on highest similarity
    similarities_df = pd.DataFrame(
        similarities,
        columns=reference_names,
        index=adata.obs_names
    )
    
    adata.obs['annotation_similarity'] = similarities_df.max(axis=1)
    adata.obs['cell_type_annotation'] = similarities_df.idxmax(axis=1)
    
    # Filter out low-confidence annotations
    low_confidence_mask = adata.obs['annotation_similarity'] < 0.3
    adata.obs.loc[low_confidence_mask, 'cell_type_annotation'] = 'Unknown'
    
    # CRITICAL: Ensure cell_type_annotation is string type
    adata.obs['cell_type_annotation'] = adata.obs['cell_type_annotation'].astype(str)
    
    log_progress(logger, "Reference-based annotation complete")
    
    return adata


def visualize_annotation(adata, config, logger=None):
    """
    Generate visualization plots for cell type annotation
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
    """
    logger = get_module_logger(logger)
    log_progress(logger, "Generating annotation visualizations")
    
    # Convert config markers to proper format
    cell_type_markers = {}
    for key, value in config['cell_type_markers'].items():
        cell_type_name = key.replace('_', ' ')
        cell_type_markers[cell_type_name] = {
            'positive': value['positive'],
            'negative': value['negative']
        }
    
    # Create 1x2 subplot layout
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # UMAP colored by predicted cell type (fallback to curated annotation)
    umap_color = 'cell_type_annotation'
    umap_title = 'Cell Type Annotation (scRNA-seq)'
    if 'predicted_cell_type' in adata.obs.columns:
        predicted_series = adata.obs['predicted_cell_type'].astype(str)
        if predicted_series.notna().any() and (predicted_series != '').any():
            adata.obs['predicted_cell_type'] = predicted_series.fillna('Unknown')
            umap_color = 'predicted_cell_type'
            umap_title = 'Predicted Cell Type Annotation (scRNA-seq)'

    sc.pl.umap(
        adata,
        color=umap_color,
        ax=axes[0],
        show=False,
        legend_loc='right margin'
    )
    axes[0].set_title(umap_title)
    
    # Dotplot of marker genes
    marker_genes_plot = []
    for cell_type, markers in cell_type_markers.items():
        marker_genes_plot.extend(markers['positive'][:3])
    marker_genes_plot = list(set(marker_genes_plot))
    marker_genes_plot = [g for g in marker_genes_plot if g in adata.var_names]
    
    if len(marker_genes_plot) > 0:
        sc.pl.dotplot(adata, marker_genes_plot, groupby='cell_type_annotation', 
                     ax=axes[1], show=False, use_raw=False)
    else:
        axes[1].text(0.5, 0.5, 'No marker genes available', 
                   ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Marker Genes Dotplot')
    
    plt.tight_layout()
    
    output_path = Path(config['project_root']) / config['output']['figures_dir'] / 'cell_type_annotation.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    log_progress(logger, f"Saved annotation plot to {output_path}")
    plt.close()


def annotate_cells(config_path="config/config.yaml", input_file=None):
    """
    Main cell annotation function with robust validation
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    input_file : str, optional
        Path to preprocessed h5ad file. If None, uses default path.
        
    Returns
    -------
    ad.AnnData
        Annotated AnnData object
    """
    config = load_config(config_path)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logger(name=MODULE_LOGGER_NAME, run_id=run_id)
    
    log_progress(logger, "="*80)
    log_progress(logger, "MODULE 2: CELL TYPE ANNOTATION (ROBUST VERSION)")
    log_progress(logger, "="*80)
    log_progress(logger, f"Run ID: {logger.run_id}")
    log_progress(logger, f"Logging to: {logger.log_file}")
    
    # Load preprocessed data
    if input_file is None:
        input_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_processed.h5ad'
    else:
        input_file = Path(input_file)
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    log_progress(logger, f"Loading data from {input_file}")
    
    # Use standard anndata read (should work now with fixed encoding)
    try:
        adata = ad.read_h5ad(input_file)
        log_progress(logger, "✓ Loaded using standard anndata")
    except Exception as e:
        log_progress(logger, f"Standard read failed: {e}, using safe_read_h5ad", level=logging.WARNING)
        from scripts.utils.h5ad_reader import safe_read_h5ad
        with log_stage(logger, "Fallback to safe_read_h5ad"):
            adata = safe_read_h5ad(input_file)
    
    log_progress(logger, f"Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # CRITICAL: Verify and fix sample_type encoding
    sample_types = adata.obs['sample_type'].unique()
    log_progress(logger, f"Sample types after loading: {sample_types}")
    
    if any(st in ['b', 'b\'', ''] for st in sample_types) or len(sample_types) == 1:
        log_progress(logger, "⚠️  Sample type encoding issue detected, fixing...", level=logging.WARNING)
        # Recover from sample_id
        for idx in adata.obs.index:
            sample_id = str(adata.obs.loc[idx, 'sample_id'])
            if 'Dura' in sample_id or 'dura' in sample_id.lower():
                adata.obs.loc[idx, 'sample_type'] = 'dura'
            elif 'BTI' in sample_id or 'bti' in sample_id.lower():
                adata.obs.loc[idx, 'sample_type'] = 'bti'
            else:
                adata.obs.loc[idx, 'sample_type'] = 'tumor'
        
        # Ensure string type
        adata.obs['sample_type'] = adata.obs['sample_type'].astype(str)
        log_progress(logger, f"✓ Fixed sample types: {adata.obs['sample_type'].unique()}")
    
    # Validate sample_type
    log_progress(logger, f"Sample type counts:\n{adata.obs['sample_type'].value_counts()}", flush=False)
    
    # Normalize and scale
    with log_stage(logger, "Normalization and scaling workflow"):
        adata = normalize_and_scale(adata, config, logger)
    
    # Dimensionality reduction
    with log_stage(logger, "Dimensionality reduction workflow"):
        adata = dimensionality_reduction(adata, config, logger)
    
    # Annotate cell types
    with log_stage(logger, "Cell type annotation workflow"):
        adata = annotate_cell_types(adata, config, logger)
    
    # Visualize
    with log_stage(logger, "Visualization export"):
        visualize_annotation(adata, config, logger)
    
    # CRITICAL: Final encoding check before saving
    log_progress(logger, "Final encoding validation before saving...")
    for col in ['patient_id', 'sample_type', 'sample_id', 'cell_type_annotation']:
        if col in adata.obs.columns:
            adata.obs[col] = adata.obs[col].astype(str)
            # Remove any 'b' prefix
            adata.obs[col] = adata.obs[col].str.replace(r"^b'|'$", '', regex=True)
            adata.obs[col] = adata.obs[col].str.replace(r'^b"|"$', '', regex=True)
    
    # Save annotated data
    output_path = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    log_progress(logger, f"Saving annotated data to {output_path}...")
    with log_stage(logger, "Write annotated AnnData to disk"):
        adata.write(output_path)
    log_progress(logger, f"✓ Saved annotated data to {output_path}")
    
    # Verify saved file
    log_progress(logger, "Verifying saved file...")
    try:
        with log_stage(logger, "Read-back verification of annotated AnnData"):
            test_adata = ad.read_h5ad(output_path)
        test_types = test_adata.obs['sample_type'].unique()
        log_progress(logger, f"✓ File verified. Sample types: {test_types}")
        if 'log_norm' in test_adata.layers:
            log_progress(logger, "✓ Log-normalized layer present")
        if 'raw_counts' in test_adata.layers:
            log_progress(logger, "✓ Raw counts layer present")
    except Exception as e:
        log_progress(logger, f"⚠️  Error verifying saved file: {e}", level=logging.ERROR)
    
    log_progress(logger, "Module 2 complete")
    return adata


if __name__ == "__main__":
    adata = annotate_cells()

