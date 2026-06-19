"""
Module 5: GTEx Comparison and Tumor Specificity
Compares tumor expression with normal brain (GTEx) and dura controls
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import requests
import gzip
from tqdm import tqdm
import matplotlib.pyplot as plt

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


def download_gtex_data(config):
    """
    Download GTEx expression data and metadata
    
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
    
    project_root = Path(config['project_root'])
    external_dir = project_root / 'data' / 'external'
    external_dir.mkdir(parents=True, exist_ok=True)
    gtex_cfg = config.get('gtex', {})
    
    def _resolve_local(path_key: str, default_name: str) -> Path:
        raw_path = gtex_cfg.get(path_key)
        if raw_path:
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = project_root / candidate
        else:
            candidate = external_dir / default_name
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate
    
    gtex_file = _resolve_local('local_path', 'GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.8_gene_tpm.gct.gz')
    metadata_file = _resolve_local('metadata_local_path', 'GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt')
    
    if gtex_file.exists() and metadata_file.exists():
        logger.info("GTEx data files already exist locally, skipping download")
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
    logger.warning("Continuing without GTEx data - will use dura controls only")
    return (gtex_file if expr_ok else None), (metadata_file if metadata_ok else None)


def load_gtex_data(gtex_file, metadata_file, brain_tissues, logger):
    """
    Load and process GTEx expression data for brain tissues
    
    Parameters
    ----------
    gtex_file : Path
        Path to GTEx expression GCT file
    metadata_file : Path
        Path to GTEx metadata file
    brain_tissues : list
        List of brain tissue names to extract
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    pd.DataFrame or None
        DataFrame with brain tissue expression (genes x tissues) or None if loading fails
    """
    if gtex_file is None or not gtex_file.exists():
        return None
    
    try:
        logger.info("Loading GTEx expression data...")
        
        # Load metadata to map samples to tissues
        metadata = pd.read_csv(metadata_file, sep='\t', low_memory=False)
        
        # Find brain tissue samples
        brain_samples = []
        for tissue in brain_tissues:
            tissue_samples = metadata[
                metadata['SMTSD'].str.contains(tissue, case=False, na=False)
            ]['SAMPID'].tolist()
            brain_samples.extend(tissue_samples)
        
        if not brain_samples:
            logger.warning("No brain tissue samples found in GTEx metadata")
            return None
        
        logger.info(f"Found {len(brain_samples)} brain tissue samples")
        
        # Load GTEx expression data (GCT format)
        # GCT format: #1.2 header (2 lines), then column headers, then data
        logger.info("Reading GTEx GCT file (this may take a few minutes)...")
        
        # Try to load efficiently - first check file size to decide approach
        file_size_mb = gtex_file.stat().st_size / (1024 * 1024)
        
        if file_size_mb > 500:  # Large file, use memory-efficient approach
            logger.info(f"Large GTEx file ({file_size_mb:.1f} MB), using memory-efficient loading...")
            
            # Read GCT file efficiently - only load brain sample columns
            with gzip.open(gtex_file, 'rt') as f:
                # Skip header lines (GCT format has 2-3 header lines)
                version_line = f.readline().strip()
                dims_line = f.readline().strip()
                dims = dims_line.split('\t')
                
                try:
                    n_genes = int(dims[0])
                    n_samples = int(dims[1]) if len(dims) > 1 else None
                except (ValueError, IndexError):
                    # If dimensions line parsing fails, we'll proceed without exact counts
                    # and just read until EOF
                    n_genes = None
                    n_samples = None
                    logger.warning("Could not parse GCT dimensions, reading file sequentially")
                
                # Read column headers
                header = f.readline().strip().split('\t')
                # First column is Name/Description, second is Description/Gene, then samples
                # GTEx format: Name, Description, then sample IDs
                if len(header) < 3:
                    # Try reading next line as header
                    header = f.readline().strip().split('\t')
                
                # Sample columns start after Name and Description
                sample_cols = [col for col in header[2:] if col.strip()]
                
                # Find indices of brain samples (exact match or prefix match)
                brain_sample_indices = []
                brain_sample_names = []
                for i, col in enumerate(sample_cols):
                    # GTEx sample IDs might have format like GTEX-XXXX-XXXX-SM-YYYY
                    # Match by checking if any brain sample ID is in the column name
                    for brain_samp in brain_samples:
                        if brain_samp in col or col in brain_samp:
                            brain_sample_indices.append(i)
                            brain_sample_names.append(col)
                            break
                
                if not brain_sample_indices:
                    logger.warning("Brain samples not found in GTEx expression data")
                    logger.warning(f"Looking for {len(brain_samples)} samples in {len(sample_cols)} columns")
                    logger.warning(f"First 5 brain samples: {brain_samples[:5]}")
                    logger.warning(f"First 5 GTEx columns: {sample_cols[:5]}")
                    return None
                
                logger.info(f"Found {len(brain_sample_indices)} brain sample columns")
                
                # Read gene expression data (only brain samples)
                gene_ids = []
                expression_matrix = []
                
                line_count = 0
                for line in tqdm(f, desc="Reading GTEx", unit="lines"):
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        gene_id = parts[0].strip()
                        if gene_id:  # Skip empty lines
                            gene_ids.append(gene_id)
                            # Extract expression for brain samples only (skip first 2 columns)
                            expr_values = []
                            for idx in brain_sample_indices:
                                col_idx = idx + 2  # Skip Name and Description columns
                                if col_idx < len(parts):
                                    try:
                                        expr_values.append(float(parts[col_idx]))
                                    except (ValueError, IndexError):
                                        expr_values.append(0.0)
                                else:
                                    expr_values.append(0.0)
                            expression_matrix.append(expr_values)
                            line_count += 1
                            
                            # Limit reading if file is extremely large (safety check)
                            if line_count >= 60000:  # Limit to ~60k genes
                                break
            
            # Convert to DataFrame
            if not gene_ids:
                logger.warning("No genes read from GTEx file")
                return None
                
            gtex_expr = pd.DataFrame(
                expression_matrix,
                index=gene_ids,
                columns=brain_sample_names
            )
        else:
            # Smaller file, use simpler pandas approach
            logger.info("Using pandas to load GTEx file...")
            with gzip.open(gtex_file, 'rt') as f:
                # Skip first 2-3 header lines
                for _ in range(3):
                    f.readline()
                
                # Read with pandas (memory intensive but simpler)
                gtex_expr = pd.read_csv(f, sep='\t', index_col=0, nrows=60000)
                # Drop Description column if present
                if gtex_expr.shape[1] > 0 and 'Description' in gtex_expr.columns:
                    gtex_expr = gtex_expr.drop('Description', axis=1)
                
                # Filter to brain samples only
                brain_cols = [col for col in gtex_expr.columns 
                            if any(samp in str(col) for samp in brain_samples)]
                if brain_cols:
                    gtex_expr = gtex_expr[brain_cols]
                else:
                    logger.warning("Brain samples not found in GTEx expression data")
                    return None
        
        # Group by tissue type
        brain_expr_by_tissue = {}
        for tissue in brain_tissues:
            tissue_samples = metadata[
                metadata['SMTSD'].str.contains(tissue, case=False, na=False)
            ]['SAMPID'].tolist()
            # Match sample IDs to column names
            tissue_cols = []
            for col in gtex_expr.columns:
                for samp in tissue_samples:
                    if samp in str(col) or str(col) in samp:
                        tissue_cols.append(col)
                        break
            
            if tissue_cols:
                # Calculate mean expression across samples for this tissue
                brain_expr_by_tissue[tissue] = gtex_expr[tissue_cols].mean(axis=1)
        
        if not brain_expr_by_tissue:
            logger.warning("Could not extract brain tissue expression")
            return None
        
        # Convert to DataFrame (genes x tissues)
        brain_expr_df = pd.DataFrame(brain_expr_by_tissue)
        logger.info(f"GTEx data loaded: {brain_expr_df.shape[0]} genes, {brain_expr_df.shape[1]} tissues")
        
        return brain_expr_df
        
    except Exception as e:
        logger.warning(f"Failed to load GTEx data: {e}")
        return None


def match_gene_names(surface_proteins, adata):
    """
    Match gene names between surface proteins and AnnData object
    Handles both Ensembl IDs and gene symbols
    
    Parameters
    ----------
    surface_proteins : pd.DataFrame
        Surface proteins DataFrame with 'gene_name' column
    adata : ad.AnnData
        Annotated AnnData object
        
    Returns
    -------
    dict
        Mapping from surface protein gene names to AnnData var_names indices
    """
    logger = setup_logger()
    
    # Get var_names (typically Ensembl IDs)
    var_names = adata.var_names.values
    
    # Check if var has gene_name column
    has_gene_symbols = 'gene_name' in adata.var.columns
    
    gene_mapping = {}
    unmatched = []
    
    for gene in surface_proteins['gene_name']:
        # Try direct match with var_names (Ensembl IDs)
        if gene in var_names:
            idx = list(var_names).index(gene)
            gene_mapping[gene] = idx
        elif has_gene_symbols:
            # Try matching with gene symbols
            gene_symbols = adata.var['gene_name'].values
            matches = np.where(gene_symbols == gene)[0]
            if len(matches) > 0:
                gene_mapping[gene] = matches[0]
            else:
                unmatched.append(gene)
        else:
            unmatched.append(gene)
    
    if unmatched:
        logger.warning(f"{len(unmatched)} genes could not be matched in AnnData")
        if len(unmatched) <= 10:
            logger.warning(f"Unmatched genes: {unmatched}")
        else:
            logger.warning(f"First 10 unmatched: {unmatched[:10]}")
    
    logger.info(f"Matched {len(gene_mapping)}/{len(surface_proteins)} genes")
    
    return gene_mapping


def calculate_expression_stats(adata, genes, cell_mask, gene_mapping):
    """
    Calculate expression statistics for genes in specified cells
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated AnnData object
    genes : list
        List of gene identifiers
    cell_mask : pd.Series or np.ndarray
        Boolean mask for cells to include
    gene_mapping : dict
        Mapping from gene identifiers to var indices
        
    Returns
    -------
    dict
        Dictionary with expression statistics for each gene
    """
    stats = {}
    
    cells_subset = adata[cell_mask]
    
    for gene in genes:
        if gene not in gene_mapping:
            stats[gene] = {
                'mean': 0.0,
                'median': 0.0,
                'pct_expressed': 0.0
            }
            continue
        
        var_idx = gene_mapping[gene]
        
        # Get expression values
        if var_idx < cells_subset.shape[1]:
            expr = cells_subset[:, var_idx].X
            if hasattr(expr, 'toarray'):
                expr = expr.toarray().ravel()
            else:
                expr = expr.ravel()
            
            # Calculate statistics
            mean_expr = float(np.mean(expr))
            median_expr = float(np.median(expr))
            pct_expressed = float((expr > 0).sum() / len(expr) * 100)
            
            stats[gene] = {
                'mean': mean_expr,
                'median': median_expr,
                'pct_expressed': pct_expressed
            }
        else:
            stats[gene] = {
                'mean': 0.0,
                'median': 0.0,
                'pct_expressed': 0.0
            }
    
    return stats


def analyze_tumor_specificity(config_path="config/config.yaml",
                               surface_proteins_file=None,
                               annotated_data_file=None):
    """
    Main function to analyze tumor specificity by comparing with GTEx and dura controls
    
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
    logger.info("MODULE 5: GTEx COMPARISON AND TUMOR SPECIFICITY")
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
    logger.info("Note: This may take 1-2 minutes for large files...")
    # Load using h5py reader directly (faster, skips problematic uns data)
    try:
        from scripts.utils.h5ad_reader import read_h5ad_to_anndata
        adata = read_h5ad_to_anndata(annotated_data_file, load_obsm=False, load_uns=False)
        logger.info(f"Loaded data using h5py: {adata.shape[0]} cells, {adata.shape[1]} genes")
    except Exception as e:
        logger.warning(f"h5py reader failed: {e}, trying standard method...")
        adata = safe_read_h5ad(annotated_data_file)
        logger.info(f"Loaded data using standard method: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # Match gene names
    gene_mapping = match_gene_names(surface_proteins, adata)
    
    if len(gene_mapping) == 0:
        raise ValueError("No genes could be matched between surface proteins and AnnData")
    
    # Identify cell types
    # Use cell_type_annotation for tumor cells (same approach as Module 3)
    # For dura controls, try to identify from sample metadata, but if that fails,
    # use non-meningioma cells as controls (less ideal but functional)
    
    tumor_mask = None
    dura_mask = None
    
    # Primary approach: Use cell_type_annotation for tumor cells
    if 'cell_type_annotation' in adata.obs.columns:
        # Try exact match first
        tumor_mask = adata.obs['cell_type_annotation'] == 'Meningioma cells'
        if tumor_mask.sum() == 0:
            # Try case-insensitive match
            tumor_mask = adata.obs['cell_type_annotation'].str.contains('Meningioma', case=False, na=False)
        if tumor_mask.sum() == 0:
            # If still 0, check if column has encoding issues (all values the same)
            unique_values = adata.obs['cell_type_annotation'].unique()
            if len(unique_values) == 1 and str(unique_values[0]) in ['b', 'b\'', '']:
                logger.warning("cell_type_annotation appears to have encoding issues. Using all cells as tumor cells.")
                tumor_mask = pd.Series(True, index=adata.obs.index)
            else:
                logger.warning(f"cell_type_annotation values: {unique_values[:5]}. No 'Meningioma' found. Using all cells as tumor cells.")
                tumor_mask = pd.Series(True, index=adata.obs.index)
        else:
            logger.info(f"Identified {tumor_mask.sum()} meningioma tumor cells from cell_type_annotation")
    else:
        logger.warning("cell_type_annotation column not found! Using all cells as tumor cells.")
        tumor_mask = pd.Series(True, index=adata.obs.index)
    
    # Try to identify dura control cells
    # First try sample_type (if properly decoded)
    if 'sample_type' in adata.obs.columns:
        sample_types = adata.obs['sample_type'].unique()
        # Check if properly decoded (not just 'b')
        if len(sample_types) > 1 or (len(sample_types) == 1 and sample_types[0] not in ['b', 'b\'', '']):
            dura_mask = adata.obs['sample_type'] == 'dura'
            if dura_mask.sum() > 0:
                logger.info(f"Identified {dura_mask.sum()} dura control cells from sample_type")
    
    # If dura not found, try to infer from cell names/indices
    # (In the original data, dura samples might be identifiable by other means)
    if dura_mask is None or dura_mask.sum() == 0:
        logger.warning("Could not identify dura control cells from sample_type.")
        logger.warning("Using non-meningioma cells as controls (this is less ideal but will work).")
        # Use all non-meningioma cells as controls
        if tumor_mask is not None:
            dura_mask = ~tumor_mask
            # Limit to a reasonable number if too many (sample for speed)
            if dura_mask.sum() > 10000:
                logger.info(f"Sampling {10000} control cells from {dura_mask.sum()} non-meningioma cells")
                control_indices = adata.obs[dura_mask].index.tolist()
                import random
                random.seed(42)
                sampled_indices = random.sample(control_indices, min(10000, len(control_indices)))
                dura_mask = pd.Series(False, index=adata.obs.index)
                dura_mask.loc[sampled_indices] = True
        else:
            dura_mask = pd.Series(False, index=adata.obs.index)
    
    logger.info(f"Final counts - Tumor cells: {tumor_mask.sum()}, Control cells: {dura_mask.sum()}")
    
    # Calculate meningioma expression
    logger.info("Calculating meningioma expression statistics...")
    meningioma_stats = calculate_expression_stats(
        adata, 
        surface_proteins['gene_name'].tolist(),
        tumor_mask,
        gene_mapping
    )
    
    # Calculate dura control expression
    logger.info("Calculating dura control expression statistics...")
    dura_stats = calculate_expression_stats(
        adata,
        surface_proteins['gene_name'].tolist(),
        dura_mask,
        gene_mapping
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
    
    # Try to load GTEx data
    gtex_file, metadata_file = download_gtex_data(config)
    brain_expr_df = None
    
    if gtex_file and metadata_file:
        brain_expr_df = load_gtex_data(
            gtex_file,
            metadata_file,
            config['gtex']['brain_tissues'],
            logger
        )
    
    # Add GTEx expression if available
    if brain_expr_df is not None:
        logger.info("Matching genes with GTEx data...")
        
        # GTEx uses Ensembl IDs (like ENSG00000000971)
        # Surface proteins also use Ensembl IDs, so should match directly
        # But handle case where GTEx might have different ID format
        
        def get_gtex_expr(gene_id):
            """Get GTEx expression for a gene"""
            try:
                if gene_id in brain_expr_df.index:
                    # Direct match
                    max_expr = brain_expr_df.loc[gene_id].max()
                    mean_expr = brain_expr_df.loc[gene_id].mean()
                    return max_expr, mean_expr
                else:
                    # Try matching with different Ensembl ID formats
                    # Sometimes IDs have version numbers (ENSG00000000971.1)
                    gene_base = gene_id.split('.')[0]  # Remove version if present
                    
                    # Check if base ID matches
                    matching_ids = [idx for idx in brain_expr_df.index 
                                  if idx.startswith(gene_base)]
                    if matching_ids:
                        # Use first match (or could average all versions)
                        matched_id = matching_ids[0]
                        max_expr = brain_expr_df.loc[matched_id].max()
                        mean_expr = brain_expr_df.loc[matched_id].mean()
                        return max_expr, mean_expr
                    
                    return 0.0, 0.0
            except Exception:
                return 0.0, 0.0
        
        # Map GTEx expression to results
        gtex_max = []
        gtex_mean = []
        matched_count = 0
        
        for gene in results['gene_name']:
            max_expr, mean_expr = get_gtex_expr(gene)
            gtex_max.append(max_expr)
            gtex_mean.append(mean_expr)
            if max_expr > 0:
                matched_count += 1
        
        results['gtex_brain_max_expr'] = gtex_max
        results['gtex_brain_mean_expr'] = gtex_mean
        
        logger.info(f"Matched {matched_count}/{len(results)} genes with GTEx data")
    else:
        logger.info("GTEx data not available, using dura controls only")
        results['gtex_brain_max_expr'] = 0.0
        results['gtex_brain_mean_expr'] = 0.0
    
    # Calculate tumor specificity score
    # log2((meningioma_expr + 0.1) / (max(brain_expr, dura_expr) + 0.1))
    logger.info("Calculating tumor specificity scores...")
    
    # Use max of GTEx brain max and dura control as baseline
    control_expr = results[['gtex_brain_max_expr', 'control_dura_expr']].max(axis=1)
    
    results['tumor_specificity_score'] = np.log2(
        (results['meningioma_mean_expr'] + 0.1) / (control_expr + 0.1)
    )
    
    # Also calculate median-based score
    control_expr_median = results[['gtex_brain_max_expr', 'control_dura_expr']].max(axis=1)
    results['tumor_specificity_score_median'] = np.log2(
        (results['meningioma_median_expr'] + 0.1) / (control_expr_median + 0.1)
    )
    
    # Combined score (average of mean and median)
    results['tumor_specificity_score_combined'] = (
        results['tumor_specificity_score'] + results['tumor_specificity_score_median']
    ) / 2
    
    # Filter for tumor-specific genes
    threshold = config['gtex']['tumor_specificity_threshold']
    
    # Check score distribution first
    valid_scores = results['tumor_specificity_score'].dropna()
    if len(valid_scores) > 0:
        logger.info(f"Tumor specificity score statistics:")
        logger.info(f"  Min: {valid_scores.min():.4f}")
        logger.info(f"  Max: {valid_scores.max():.4f}")
        logger.info(f"  Mean: {valid_scores.mean():.4f}")
        logger.info(f"  Median: {valid_scores.median():.4f}")
        logger.info(f"  Genes with score >= {threshold}: {(valid_scores >= threshold).sum()}")
    
    tumor_specific = results[results['tumor_specificity_score'] >= threshold].copy()
    
    logger.info(f"Tumor-specific surface proteins (score >= {threshold}): {len(tumor_specific)}")
    if len(tumor_specific) > 0:
        logger.info(f"Score range: {tumor_specific['tumor_specificity_score'].min():.2f} - {tumor_specific['tumor_specificity_score'].max():.2f}")
    else:
        logger.warning("No tumor-specific proteins found above threshold")
        # If threshold is too high, use a lower threshold or just return top genes
        if len(valid_scores) > 0:
            # Use top 100 genes by specificity score, or genes with score > 0
            alternative_threshold = max(0.0, valid_scores.quantile(0.9))  # Top 10%
            logger.warning(f"Using alternative threshold: {alternative_threshold:.4f} (90th percentile)")
            tumor_specific = results[results['tumor_specificity_score'] >= alternative_threshold].copy()
            if len(tumor_specific) > 100:
                tumor_specific = tumor_specific.nlargest(100, 'tumor_specificity_score')
            logger.info(f"Found {len(tumor_specific)} genes with alternative threshold")
    
    # Save results
    output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'tumor_specific_surface_proteins.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tumor_specific.to_csv(output_path, index=False)
    logger.info(f"Saved tumor-specific proteins to {output_path}")
    
    # Create visualization
    try:
        logger.info("Creating tumor specificity visualization...")
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot: Meningioma vs Control Expression
        control_expr_plot = results[['gtex_brain_max_expr', 'control_dura_expr']].max(axis=1)
        axes[0].scatter(
            control_expr_plot,
            results['meningioma_mean_expr'],
            s=50, alpha=0.5, label='All surface proteins'
        )
        
        # Highlight tumor-specific targets
        if len(tumor_specific) > 0:
            tumor_control = tumor_specific[['gtex_brain_max_expr', 'control_dura_expr']].max(axis=1)
            axes[0].scatter(
                tumor_control,
                tumor_specific['meningioma_mean_expr'],
                s=100, c='red', marker='*', label='Tumor-specific', zorder=5
            )
        
        # Diagonal line
        max_val = max(
            control_expr_plot.max() if len(control_expr_plot) > 0 else 1.0,
            results['meningioma_mean_expr'].max() if len(results) > 0 else 1.0
        )
        if max_val > 0:
            axes[0].plot([0, max_val], [0, max_val], 'r--', alpha=0.5)
        
        axes[0].set_xlabel('Control Max Expression (GTEx Brain or Dura)')
        axes[0].set_ylabel('Meningioma Mean Expression')
        axes[0].set_title('Expression: Tumor vs Normal')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Histogram of specificity scores
        axes[1].hist(results['tumor_specificity_score'], bins=50, alpha=0.7, edgecolor='black')
        if len(tumor_specific) > 0:
            axes[1].axvline(threshold, color='red', linestyle='--', label=f'Threshold ({threshold})')
        axes[1].set_xlabel('Tumor Specificity Score (log2 fold-change)')
        axes[1].set_ylabel('Number of Genes')
        axes[1].set_title('Distribution of Tumor Specificity Scores')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        figure_path = Path(config['project_root']) / config['output']['figures_dir'] / 'tumor_specificity_analysis.png'
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved figure to {figure_path}")
    except Exception as e:
        logger.warning(f"Could not create visualization: {e}")
    
    return tumor_specific


if __name__ == "__main__":
    tumor_specific = analyze_tumor_specificity()
