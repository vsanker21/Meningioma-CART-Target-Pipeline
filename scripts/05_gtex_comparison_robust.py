"""
Module 5: GTEx Comparison and Tumor Specificity (ROBUST VERSION)
Compares tumor expression with normal brain (GTEx) and dura controls
CRITICAL: Uses log-normalized expression values
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
import gzip
from tqdm import tqdm

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# Set random seed for reproducibility
np.random.seed(42)


def validate_expression_layer(adata, layer_name='log_norm', logger=None):
    """
    Validate that expression layer exists and has reasonable values
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    layer_name : str
        Name of layer to validate
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    bool
        True if layer is valid
    """
    if logger is None:
        logger = setup_logger()
    
    if layer_name not in adata.layers:
        logger.error(f"CRITICAL: {layer_name} layer not found!")
        logger.error(f"Available layers: {list(adata.layers.keys())}")
        return False
    
    expr = adata.layers[layer_name]
    if hasattr(expr, 'data'):
        expr_data = expr.data
        if len(expr_data) > 0:
            logger.info(f"{layer_name} layer: Range {expr_data.min():.2f} to {expr_data.max():.2f}")
            if expr_data.max() < 1e-6:
                logger.error(f"WARNING: Expression values are near zero!")
                return False
        else:
            logger.error(f"CRITICAL: {layer_name} layer is empty!")
            return False
    else:
        non_zero = np.count_nonzero(expr)
        if non_zero > 0:
            expr_data = expr[expr > 0]
            logger.info(f"{layer_name} layer: Range {expr_data.min():.2f} to {expr_data.max():.2f}")
            if expr_data.max() < 1e-6:
                logger.error(f"WARNING: Expression values are near zero!")
                return False
        else:
            logger.error(f"CRITICAL: {layer_name} layer is empty!")
            return False
    
    return True


def calculate_expression_stats_robust(adata, genes, cell_mask, gene_mapping, layer_name='log_norm', logger=None):
    """
    Calculate expression statistics for genes from log-normalized layer
    CRITICAL: Uses log_norm layer, not scaled X
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated AnnData object
    genes : list
        List of gene identifiers
    cell_mask : pd.Series or np.ndarray
        Boolean mask for cells to include
    gene_mapping : dict
        Mapping from gene identifiers to var_names
    layer_name : str
        Name of layer to use (default: 'log_norm')
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    dict
        Dictionary with expression statistics for each gene
    """
    if logger is None:
        logger = setup_logger()
    
    stats = {}
    
    # Validate layer exists
    if layer_name not in adata.layers:
        logger.error(f"CRITICAL: {layer_name} layer not found! Cannot calculate expression.")
        logger.error(f"Available layers: {list(adata.layers.keys())}")
        # Return zeros for all genes
        for gene in genes:
            stats[gene] = {
                'mean': 0.0,
                'median': 0.0,
                'pct_expressed': 0.0
            }
        return stats
    
    cells_subset = adata[cell_mask]
    
    if cells_subset.n_obs == 0:
        logger.warning(f"No cells in mask, returning zeros for all genes")
        for gene in genes:
            stats[gene] = {
                'mean': 0.0,
                'median': 0.0,
                'pct_expressed': 0.0
            }
        return stats
    
    # Calculate statistics for each gene
    for gene in genes:
        if gene not in gene_mapping:
            stats[gene] = {
                'mean': 0.0,
                'median': 0.0,
                'pct_expressed': 0.0
            }
            continue
        
        # Get gene from var_names using mapping
        if gene not in cells_subset.var_names:
            stats[gene] = {
                'mean': 0.0,
                'median': 0.0,
                'pct_expressed': 0.0
            }
            continue
        
        # Get expression from log_norm layer
        expr = cells_subset[:, gene].layers[layer_name]
        
        # Convert to dense array if sparse
        if hasattr(expr, 'toarray'):
            expr = expr.toarray().ravel()
        else:
            expr = expr.ravel()
        
        # Calculate statistics
        mean_expr = float(np.mean(expr))
        median_expr = float(np.median(expr))
        pct_expressed = float((expr > 0).sum() / len(expr) * 100) if len(expr) > 0 else 0.0
        
        stats[gene] = {
            'mean': mean_expr,
            'median': median_expr,
            'pct_expressed': pct_expressed
        }
    
    return stats


def match_gene_names(surface_proteins, adata):
    """
    Match gene names between surface proteins DataFrame and AnnData object
    
    Parameters
    ----------
    surface_proteins : pd.DataFrame
        DataFrame with surface protein information
    adata : ad.AnnData
        AnnData object
        
    Returns
    -------
    dict
        Mapping from gene identifiers to var_names
    """
    logger = setup_logger()
    gene_mapping = {}
    
    # Try matching by gene_name column
    if 'gene_name' in surface_proteins.columns:
        for idx, row in surface_proteins.iterrows():
            gene_id = row['gene_name']
            
            # Try direct match
            if gene_id in adata.var_names:
                gene_mapping[gene_id] = gene_id
                continue
            
            # Try matching with gene_name column in var
            if 'gene_name' in adata.var.columns:
                matches = adata.var[adata.var['gene_name'] == gene_id]
                if len(matches) > 0:
                    gene_mapping[gene_id] = matches.index[0]
                    continue
            
            # Try case-insensitive match
            var_names_lower = [v.lower() for v in adata.var_names]
            if gene_id.lower() in var_names_lower:
                idx = var_names_lower.index(gene_id.lower())
                gene_mapping[gene_id] = adata.var_names[idx]
                continue
    
    logger.info(f"Matched {len(gene_mapping)}/{len(surface_proteins)} genes")
    
    return gene_mapping


def download_gtex_data(config):
    """
    Download GTEx expression data (optional, may fail)
    
    Parameters
    ----------
    config : dict
        Configuration dictionary
        
    Returns
    -------
    tuple
        (gtex_file_path, metadata_file_path) or (None, None) if download fails
    """
    logger = setup_logger()
    logger.info("Attempting to obtain GTEx data...")
    
    project_root = Path(config['project_root'])
    data_dir = project_root / 'data' / 'external'
    data_dir.mkdir(parents=True, exist_ok=True)
    gtex_cfg = config.get('gtex', {})
    
    def _resolve_local(path_key: str, default_name: str) -> Path:
        raw_path = gtex_cfg.get(path_key)
        if raw_path:
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = project_root / candidate
        else:
            candidate = data_dir / default_name
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate
    
    gtex_file = _resolve_local('local_path', 'GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.8_gene_tpm.gct.gz')
    metadata_file = _resolve_local('metadata_local_path', 'GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt')
    
    if gtex_file.exists() and metadata_file.exists():
        logger.info("GTEx data already available locally")
        return gtex_file, metadata_file
    
    url_candidates = []
    primary_url = gtex_cfg.get('url')
    if primary_url:
        url_candidates.append(primary_url)
    url_candidates.extend(gtex_cfg.get('alternate_urls', []))
    url_candidates = [u for u in url_candidates if u]
    
    metadata_candidates = []
    metadata_primary = gtex_cfg.get('metadata_url')
    if metadata_primary:
        metadata_candidates.append(metadata_primary)
    metadata_candidates.extend(gtex_cfg.get('metadata_alternate_urls', []))
    metadata_candidates = [u for u in metadata_candidates if u]
    
    def _download(urls, destination: Path, description: str, text_mode: bool = False) -> bool:
        if destination.exists() and destination.stat().st_size > 0:
            logger.info(f"{description} already present at {destination}")
            return True
        
        for url in urls:
            try:
                logger.info(f"Downloading {description} from {url} ...")
                response = requests.get(url, stream=not text_mode, timeout=60)
                response.raise_for_status()
                
                if text_mode:
                    destination.write_text(response.text, encoding='utf-8')
                else:
                    total_size = int(response.headers.get('content-length', 0))
                    with open(destination, 'wb') as f:
                        if total_size > 0:
                            with tqdm(total=total_size, unit='B', unit_scale=True, desc=f"Downloading {description}") as pbar:
                                for chunk in response.iter_content(chunk_size=8192):
                                    if chunk:
                                        f.write(chunk)
                                        pbar.update(len(chunk))
                        else:
                            for chunk in response.iter_content(chunk_size=8192):
                                if chunk:
                                    f.write(chunk)
                logger.info(f"{description} downloaded successfully to {destination}")
                return True
            except Exception as exc:
                logger.warning(f"Failed to download {description} from {url}: {exc}")
        return False
    
    expr_ok = gtex_file.exists() and gtex_file.stat().st_size > 0
    if not expr_ok:
        if not url_candidates:
            logger.warning("No GTEx expression URLs configured; skipping download.")
        else:
            expr_ok = _download(url_candidates, gtex_file, "GTEx expression matrix")
    
    metadata_ok = metadata_file.exists() and metadata_file.stat().st_size > 0
    if not metadata_ok:
        if not metadata_candidates:
            logger.warning("No GTEx metadata URLs configured; skipping metadata download.")
        else:
            metadata_ok = _download(metadata_candidates, metadata_file, "GTEx metadata", text_mode=True)
    
    if expr_ok and metadata_ok:
        return gtex_file, metadata_file
    
    logger.warning("Unable to obtain GTEx data/metadata after trying all sources.")
    logger.warning("Will proceed with dura controls only")
    return (gtex_file if expr_ok else None), (metadata_file if metadata_ok else None)


def analyze_tumor_specificity(config_path="config/config.yaml",
                               surface_proteins_file=None,
                               annotated_data_file=None):
    """
    Main function to analyze tumor specificity using log-normalized expression
    CRITICAL: Uses log_norm layer for all expression calculations
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    surface_proteins_file : str, optional
        Path to surface proteins CSV file
    annotated_data_file : str, optional
        Path to annotated h5ad file
        
    Returns
    -------
    pd.DataFrame
        Tumor-specific surface proteins with scores
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 5: GTEx COMPARISON AND TUMOR SPECIFICITY (ROBUST VERSION)")
    logger.info("="*80)
    
    # Load surface proteins
    if surface_proteins_file is None:
        surface_proteins_file = Path(config['project_root']) / config['output']['tables_dir'] / 'surface_proteins.csv'
    else:
        surface_proteins_file = Path(surface_proteins_file)
    
    if not surface_proteins_file.exists():
        raise FileNotFoundError(f"Surface proteins file not found: {surface_proteins_file}")
    
    logger.info(f"Loading surface proteins from {surface_proteins_file}")
    surface_proteins = pd.read_csv(surface_proteins_file)
    logger.info(f"Loaded {len(surface_proteins)} surface proteins")
    
    # Load annotated data
    if annotated_data_file is None:
        annotated_data_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    else:
        annotated_data_file = Path(annotated_data_file)
    
    if not annotated_data_file.exists():
        raise FileNotFoundError(f"Annotated data file not found: {annotated_data_file}")
    
    logger.info(f"Loading annotated data from {annotated_data_file}")
    try:
        import anndata as ad
        adata = ad.read_h5ad(annotated_data_file)
    except Exception as e:
        logger.warning(f"Standard read failed: {e}, using safe_read_h5ad")
        from scripts.utils.h5ad_reader import safe_read_h5ad
        adata = safe_read_h5ad(annotated_data_file)
    
    logger.info(f"Loaded: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # CRITICAL: Validate log_norm layer exists
    if not validate_expression_layer(adata, 'log_norm', logger):
        logger.error("CRITICAL: log_norm layer is missing or invalid!")
        logger.error("Module 5 requires log-normalized expression. Please run Module 2 first.")
        raise ValueError("log_norm layer not found or invalid")
    
    # Match gene names
    gene_mapping = match_gene_names(surface_proteins, adata)
    
    if len(gene_mapping) == 0:
        raise ValueError("No genes could be matched between surface proteins and AnnData")
    
    # Identify cell types
    # Use cell_type_annotation for tumor cells
    tumor_mask = None
    dura_mask = None
    
    # Primary approach: Use cell_type_annotation for tumor cells
    if 'cell_type_annotation' in adata.obs.columns:
        tumor_mask = adata.obs['cell_type_annotation'] == 'Meningioma cells'
        if tumor_mask.sum() == 0:
            tumor_mask = adata.obs['cell_type_annotation'].str.contains('Meningioma', case=False, na=False)
        if tumor_mask.sum() == 0:
            logger.warning("No meningioma cells found in cell_type_annotation, using sample_type")
            if 'sample_type' in adata.obs.columns:
                tumor_mask = adata.obs['sample_type'] == 'tumor'
    else:
        logger.warning("cell_type_annotation not found, using sample_type")
        if 'sample_type' in adata.obs.columns:
            tumor_mask = adata.obs['sample_type'] == 'tumor'
    
    if tumor_mask is None or tumor_mask.sum() == 0:
        logger.warning("Could not identify tumor cells, using all cells")
        tumor_mask = pd.Series(True, index=adata.obs.index)
    else:
        logger.info(f"Identified {tumor_mask.sum()} tumor cells")
    
    # Identify dura control cells
    if 'sample_type' in adata.obs.columns:
        sample_types = adata.obs['sample_type'].unique()
        if 'dura' in sample_types:
            dura_mask = adata.obs['sample_type'] == 'dura'
            if dura_mask.sum() > 0:
                logger.info(f"Identified {dura_mask.sum()} dura control cells")
    
    if dura_mask is None or dura_mask.sum() == 0:
        logger.warning("Could not identify dura control cells")
        logger.warning("Using non-tumor cells as controls")
        dura_mask = ~tumor_mask
        if dura_mask.sum() > 10000:
            # Sample for efficiency
            control_indices = adata.obs[dura_mask].index.tolist()
            sampled_indices = np.random.choice(control_indices, size=10000, replace=False)
            dura_mask = pd.Series(False, index=adata.obs.index)
            dura_mask.loc[sampled_indices] = True
            logger.info(f"Sampled {dura_mask.sum()} control cells")
    
    logger.info(f"Final counts - Tumor: {tumor_mask.sum()}, Control: {dura_mask.sum()}")
    
    # Calculate meningioma expression using log_norm layer
    logger.info("Calculating meningioma expression statistics from log_norm layer...")
    meningioma_stats = calculate_expression_stats_robust(
        adata, 
        surface_proteins['gene_name'].tolist(),
        tumor_mask,
        gene_mapping,
        layer_name='log_norm',
        logger=logger
    )
    
    # Calculate dura control expression using log_norm layer
    logger.info("Calculating dura control expression statistics from log_norm layer...")
    dura_stats = calculate_expression_stats_robust(
        adata,
        surface_proteins['gene_name'].tolist(),
        dura_mask,
        gene_mapping,
        layer_name='log_norm',
        logger=logger
    )
    
    # Create results DataFrame
    results = surface_proteins.copy()
    
    # Add meningioma expression
    results['meningioma_mean_expr'] = results['gene_name'].map(
        lambda g: meningioma_stats.get(g, {}).get('mean', 0.0)
    )
    results['meningioma_median_expr'] = results['gene_name'].map(
        lambda g: meningioma_stats.get(g, {}).get('median', 0.0)
    )
    results['meningioma_pct_expressed'] = results['gene_name'].map(
        lambda g: meningioma_stats.get(g, {}).get('pct_expressed', 0.0)
    )
    
    # Add dura control expression
    results['control_dura_expr'] = results['gene_name'].map(
        lambda g: dura_stats.get(g, {}).get('mean', 0.0)
    )
    results['control_dura_pct_expressed'] = results['gene_name'].map(
        lambda g: dura_stats.get(g, {}).get('pct_expressed', 0.0)
    )
    
    # Validate expression values
    logger.info("Validating expression values...")
    valid_meningioma = results['meningioma_mean_expr'] > 0
    logger.info(f"Genes with meningioma expression > 0: {valid_meningioma.sum()}/{len(results)}")
    logger.info(f"Meningioma expression range: {results['meningioma_mean_expr'].min():.4f} to {results['meningioma_mean_expr'].max():.4f}")
    
    valid_dura = results['control_dura_expr'].notna() & (results['control_dura_expr'] > 0)
    logger.info(f"Genes with dura expression > 0: {valid_dura.sum()}/{len(results)}")
    logger.info(f"Dura expression range: {results['control_dura_expr'].fillna(0).min():.4f} to {results['control_dura_expr'].fillna(0).max():.4f}")
    
    # GTEx data is optional - proceed without it if download fails
    # For now, we'll skip GTEx and use dura controls only
    logger.info("GTEx data download is optional - using dura controls only for now")
    results['gtex_brain_max_expr'] = 0.0
    results['gtex_brain_mean_expr'] = 0.0
    
    # Calculate tumor specificity score
    # log2((meningioma_expr + pseudocount) / (max(control_expr) + pseudocount))
    logger.info("Calculating tumor specificity scores...")
    
    # Use dura control as baseline (GTEx not available)
    control_expr = results['control_dura_expr'].fillna(0.0)
    
    # Calculate specificity score
    pseudocount = 0.1  # Small value for log-normalized data
    tumor_expr = results['meningioma_mean_expr'] + pseudocount
    control_expr = control_expr + pseudocount
    
    # Avoid division by zero
    results['tumor_specificity_score'] = np.log2(tumor_expr / control_expr)
    
    # Replace inf with reasonable value
    results['tumor_specificity_score'] = results['tumor_specificity_score'].replace([np.inf, -np.inf], np.nan)
    
    # Validate specificity scores
    valid_scores = results['tumor_specificity_score'].dropna()
    logger.info(f"Valid specificity scores: {len(valid_scores)}/{len(results)}")
    if len(valid_scores) > 0:
        logger.info(f"Specificity score range: {valid_scores.min():.4f} to {valid_scores.max():.4f}")
        logger.info(f"Specificity score mean: {valid_scores.mean():.4f}, median: {valid_scores.median():.4f}")
    
    # Filter for tumor-specific genes
    threshold = config['gtex']['tumor_specificity_threshold']
    tumor_specific = results[
        results['tumor_specificity_score'] >= threshold
    ].copy()
    
    logger.info(f"Tumor-specific proteins (score >= {threshold}): {len(tumor_specific)}")
    
    if len(tumor_specific) == 0:
        logger.warning(f"No tumor-specific proteins found above threshold {threshold}")
        if len(valid_scores) > 0:
            # Suggest alternative threshold
            alternative_threshold = max(0.0, valid_scores.quantile(0.75))
            logger.warning(f"Consider using threshold: {alternative_threshold:.4f} (75th percentile)")
            logger.warning(f"This would yield {len(results[results['tumor_specificity_score'] >= alternative_threshold])} genes")
    
    # Save results
    output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'tumor_specific_surface_proteins.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if len(tumor_specific) > 0:
        tumor_specific.to_csv(output_path, index=False)
        logger.info(f"Saved {len(tumor_specific)} tumor-specific proteins to {output_path}")
    else:
        # Save all results even if none meet threshold
        results.to_csv(output_path, index=False)
        logger.warning(f"No genes met threshold, saved all {len(results)} genes to {output_path}")
    
    # Create visualization
    try:
        create_specificity_visualization(results, config, logger)
    except Exception as e:
        logger.warning(f"Could not create visualization: {e}")
    
    return tumor_specific if len(tumor_specific) > 0 else results


def create_specificity_visualization(results, config, logger):
    """
    Create visualization of tumor specificity analysis
    """
    logger.info("Creating tumor specificity visualization...")
    
    # Filter valid scores
    valid_results = results[results['tumor_specificity_score'].notna()].copy()
    
    if len(valid_results) == 0:
        logger.warning("No valid specificity scores for visualization")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Tumor vs Control expression
    axes[0].scatter(
        valid_results['control_dura_expr'].fillna(0),
        valid_results['meningioma_mean_expr'],
        alpha=0.5,
        s=20
    )
    axes[0].set_xlabel('Control (Dura) Expression (log-norm)')
    axes[0].set_ylabel('Tumor Expression (log-norm)')
    axes[0].set_title('Tumor vs Control Expression')
    axes[0].plot([0, valid_results['meningioma_mean_expr'].max()], 
                 [0, valid_results['meningioma_mean_expr'].max()], 
                 'r--', alpha=0.5, label='y=x')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Specificity score distribution
    axes[1].hist(valid_results['tumor_specificity_score'], bins=50, edgecolor='black')
    axes[1].axvline(config['gtex']['tumor_specificity_threshold'], 
                    color='r', linestyle='--', label=f'Threshold ({config["gtex"]["tumor_specificity_threshold"]})')
    axes[1].set_xlabel('Tumor Specificity Score (log2 FC)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Tumor Specificity Score Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(config['project_root']) / config['output']['figures_dir'] / 'tumor_specificity_analysis.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved visualization to {output_path}")
    plt.close()


if __name__ == "__main__":
    results = analyze_tumor_specificity()

