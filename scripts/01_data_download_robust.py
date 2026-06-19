"""
Module 1: Data Download and Preprocessing (ROBUST VERSION)
Downloads GSE183655 dataset and performs quality control with proper validation
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import anndata as ad
import scanpy as sc
import pandas as pd
import numpy as np
from scipy import sparse
import urllib.request
import tarfile
import gzip
from tqdm import tqdm

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# Set scanpy settings
sc.settings.verbosity = 3
sc.settings.set_figure_params(dpi=80, facecolor='white')

# Set random seed for reproducibility
np.random.seed(42)


def validate_adata(adata, stage="", logger=None):
    """
    Validate AnnData object at various stages
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object to validate
    stage : str
        Stage name for logging
    logger : logging.Logger
        Logger instance
    """
    if logger is None:
        logger = setup_logger()
    
    logger.info(f"=== Validation at {stage} ===")
    logger.info(f"Shape: {adata.shape[0]} cells x {adata.shape[1]} genes")
    
    # Check required columns
    required_obs = ['patient_id', 'sample_type', 'sample_id']
    missing_obs = [col for col in required_obs if col not in adata.obs.columns]
    if missing_obs:
        logger.warning(f"Missing obs columns: {missing_obs}")
    else:
        logger.info(f"Required obs columns present: {required_obs}")
        # Validate sample_type values
        sample_types = adata.obs['sample_type'].unique()
        logger.info(f"Sample types found: {sample_types}")
        if len(sample_types) == 1 and sample_types[0] in ['b', 'b\'', '']:
            logger.error(f"WARNING  CRITICAL: sample_type encoding issue detected: {sample_types}")
    
    # Check var columns
    if 'gene_name' not in adata.var.columns:
        logger.warning("gene_name column missing in var")
    else:
        logger.info(f"gene_name column present: {adata.var['gene_name'].notna().sum()}/{len(adata)} values")
    
    # Check expression matrix
    if sparse.issparse(adata.X):
        logger.info(f"Expression matrix: Sparse ({adata.X.format})")
        nnz = adata.X.nnz
        logger.info(f"Non-zero entries: {nnz:,} ({100*nnz/(adata.shape[0]*adata.shape[1]):.2f}%)")
        if nnz == 0:
            logger.error("CRITICAL: Expression matrix is empty!")
    else:
        logger.info(f"Expression matrix: Dense")
        non_zero = np.count_nonzero(adata.X)
        logger.info(f"Non-zero entries: {non_zero:,} ({100*non_zero/(adata.shape[0]*adata.shape[1]):.2f}%)")
    
    # Check expression value ranges
    if sparse.issparse(adata.X):
        expr_data = adata.X.data
    else:
        expr_data = adata.X.flatten()
        expr_data = expr_data[expr_data > 0]  # Only non-zero
    
    if len(expr_data) > 0:
        logger.info(f"Expression value range: {expr_data.min():.2f} to {expr_data.max():.2f}")
        logger.info(f"Expression mean: {expr_data.mean():.2f}, median: {np.median(expr_data):.2f}")
        if expr_data.max() < 1e-10:
            logger.error("WARNING  CRITICAL: Expression values are near zero!")
    else:
        logger.error("WARNING  CRITICAL: No non-zero expression values!")
    
    logger.info("="*80)


def download_geo_data(config):
    """
    Download GSE183655 dataset from GEO
    
    Parameters
    ----------
    config : dict
        Configuration dictionary
        
    Returns
    -------
    str
        Path to downloaded data directory
    """
    logger = setup_logger()
    logger.info("Starting data download...")
    
    data_dir = Path(config['project_root']) / config['dataset']['data_dir']
    data_dir.mkdir(parents=True, exist_ok=True)
    
    url = config['dataset']['data_url']
    tar_path = data_dir / "GSE183655_RAW.tar"
    
    if tar_path.exists():
        logger.info(f"Data already downloaded at {tar_path}")
        return data_dir
    
    logger.info(f"Downloading from {url}...")
    try:
        urllib.request.urlretrieve(url, tar_path)
        logger.info("Download complete. Extracting...")
        
        with tarfile.open(tar_path, 'r') as tar:
            tar.extractall(path=data_dir)
        
        logger.info("Extraction complete")
        return data_dir
    except Exception as e:
        logger.error(f"Error downloading data: {e}")
        raise


def load_sample_data(data_dir, pattern, logger):
    """
    Load a single sample from the dataset using a file pattern
    CRITICAL: Ensures sample_type is stored as string, not bytes
    
    Parameters
    ----------
    data_dir : Path
        Directory containing data files
    pattern : str
        File pattern to match (e.g., 'GSM5567093_MSC1')
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    ad.AnnData or None
        AnnData object or None if file not found
    """
    # Try different file extensions
    matrix_path = data_dir / f"{pattern}_matrix.mtx.gz"
    barcodes_path = data_dir / f"{pattern}_barcodes.tsv.gz"
    features_path = data_dir / f"{pattern}_features.tsv.gz"
    
    if not matrix_path.exists():
        matrix_path = data_dir / f"{pattern}_matrix.mtx"
    if not barcodes_path.exists():
        barcodes_path = data_dir / f"{pattern}_barcodes.tsv"
    if not features_path.exists():
        features_path = data_dir / f"{pattern}_features.tsv"
    
    if matrix_path.exists() and barcodes_path.exists() and features_path.exists():
        try:
            # Load matrix (handle gzip)
            from scipy.io import mmread
            if str(matrix_path).endswith('.gz'):
                X = mmread(gzip.open(matrix_path, 'rb')).T.tocsr()
            else:
                X = mmread(str(matrix_path)).T.tocsr()
            
            # Load barcodes - ensure strings
            if str(barcodes_path).endswith('.gz'):
                barcodes = pd.read_csv(gzip.open(barcodes_path, 'rt'), sep='\t', header=None, dtype=str)[0].values
            else:
                barcodes = pd.read_csv(barcodes_path, sep='\t', header=None, dtype=str)[0].values
            
            # Load features - ensure strings
            if str(features_path).endswith('.gz'):
                features = pd.read_csv(gzip.open(features_path, 'rt'), sep='\t', header=None, dtype=str)
            else:
                features = pd.read_csv(features_path, sep='\t', header=None, dtype=str)
            
            # Create AnnData object
            adata = ad.AnnData(X=X)
            
            # Ensure barcodes are strings
            adata.obs_names = [f"{pattern}_{b}" for b in barcodes]
            
            # Ensure gene IDs are strings
            if len(features.columns) > 0:
                gene_ids = features[0].values.astype(str)
            else:
                gene_ids = features.index.values.astype(str)
            adata.var_names = gene_ids
            
            # Store gene names
            if len(features.columns) > 1:
                adata.var['gene_name'] = features[1].values.astype(str)
            else:
                adata.var['gene_name'] = adata.var_names.astype(str)
            
            if len(features.columns) > 2:
                adata.var['feature_type'] = features[2].values.astype(str)
            else:
                adata.var['feature_type'] = 'Gene Expression'
            
            # Extract patient ID and sample type from pattern
            # CRITICAL: Store as explicit strings, not categorical (to avoid encoding issues)
            if 'Dura' in pattern or 'dura' in pattern.lower():
                sample_type = 'dura'
                patient_id = pattern.split('_')[1].split('-')[0]  # Extract MSC4 from MSC4-Dura
            elif 'BTI' in pattern or 'bti' in pattern.lower():
                sample_type = 'bti'
                patient_id = pattern.split('_')[1].split('-')[0]  # Extract MSC5 from MSC5-BTI
            else:
                sample_type = 'tumor'
                patient_id = pattern.split('_')[1] if '_' in pattern else pattern  # Extract MSC1 from GSM5567093_MSC1
            
            # Store as explicit string arrays (not categorical)
            adata.obs['patient_id'] = pd.Series([patient_id] * len(adata), dtype='string', index=adata.obs_names)
            adata.obs['sample_type'] = pd.Series([sample_type] * len(adata), dtype='string', index=adata.obs_names)
            adata.obs['sample_id'] = pd.Series([pattern] * len(adata), dtype='string', index=adata.obs_names)
            
            # Validate sample_type was set correctly
            unique_types = adata.obs['sample_type'].unique()
            if len(unique_types) != 1 or unique_types[0] != sample_type:
                logger.error(f"WARNING: sample_type mismatch for {pattern}: expected '{sample_type}', got {unique_types}")
            else:
                logger.info(f"OK {pattern}: {len(adata)} cells, type='{sample_type}', patient='{patient_id}'")
            
            return adata
        except Exception as e:
            logger.error(f"Error loading {pattern}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None
    
    return None


def aggregate_samples(data_dir, config):
    """
    Aggregate all samples into a single AnnData object
    CRITICAL: Ensures proper encoding of categorical columns
    
    Parameters
    ----------
    data_dir : Path
        Directory containing data files
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        Combined AnnData object
    """
    logger = setup_logger()
    logger.info("Aggregating samples...")
    
    # Find all matrix files to identify samples
    matrix_files = list(data_dir.glob("*_matrix.mtx*"))
    
    if len(matrix_files) == 0:
        raise ValueError("No matrix files found in data directory")
    
    # Extract patterns from filenames
    patterns = []
    for matrix_file in matrix_files:
        pattern = matrix_file.name.replace('_matrix.mtx.gz', '').replace('_matrix.mtx', '')
        patterns.append(pattern)
    
    logger.info(f"Found {len(patterns)} samples to load")
    
    adata_list = []
    for pattern in patterns:
        adata = load_sample_data(data_dir, pattern, logger)
        if adata is not None:
            logger.info(f"Loaded {pattern}: {adata.n_obs} cells")
            adata_list.append(adata)
        else:
            logger.warning(f"Failed to load {pattern}")
    
    if len(adata_list) == 0:
        raise ValueError("No samples could be loaded. Please check data directory and file naming.")
    
    # Concatenate all samples
    logger.info(f"Concatenating {len(adata_list)} samples...")
    adata = ad.concat(adata_list, axis=0, join='outer', label='sample_id', index_unique='-')
    
    # CRITICAL: Ensure categorical columns are properly stored as strings
    # Convert to string type to avoid encoding issues
    for col in ['patient_id', 'sample_type', 'sample_id']:
        if col in adata.obs.columns:
            # Convert to string, handling any encoding issues
            adata.obs[col] = adata.obs[col].astype(str)
            # Remove any 'b' prefix that might have appeared
            adata.obs[col] = adata.obs[col].str.replace(r"^b'|'$", '', regex=True)
            adata.obs[col] = adata.obs[col].str.replace(r'^b"|"$', '', regex=True)
    
    # Ensure gene_name column exists after concatenation
    if 'gene_name' not in adata.var.columns:
        logger.info("gene_name column missing after concatenation, creating from var_names...")
        adata.var['gene_name'] = adata.var_names.values.astype(str)
    else:
        # Fill any missing values with var_names
        missing_mask = adata.var['gene_name'].isna()
        if missing_mask.any():
            logger.info(f"Filling {missing_mask.sum()} missing gene_name values with var_names...")
            adata.var.loc[missing_mask, 'gene_name'] = adata.var_names[missing_mask].values.astype(str)
        # Ensure gene_name is string type
        adata.var['gene_name'] = adata.var['gene_name'].astype(str)
    
    logger.info(f"Combined dataset shape: {adata.shape}")
    logger.info(f"Number of samples: {len(adata.obs['sample_id'].unique())}")
    
    # Validate sample types
    sample_types = adata.obs['sample_type'].unique()
    logger.info(f"Sample types after concatenation: {sample_types}")
    logger.info(f"Sample type counts:\n{adata.obs['sample_type'].value_counts()}")
    
    # Validate the data
    validate_adata(adata, "After aggregation", logger)
    
    return adata


def perform_qc(adata, config):
    """
    Perform quality control on the dataset
    CRITICAL: Store raw counts before normalization
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        QC-filtered AnnData object with raw counts stored
    """
    logger = setup_logger()
    logger.info("Performing quality control...")
    
    # CRITICAL: Store raw counts before any processing
    logger.info("Storing raw counts...")
    adata.layers['raw_counts'] = adata.X.copy()
    
    qc_params = config['qc']
    
    # Ensure gene_name exists, use var_names as fallback
    if 'gene_name' not in adata.var.columns:
        logger.warning("gene_name column not found, using var_names for QC metrics")
        adata.var['gene_name'] = adata.var_names.values.astype(str)
    else:
        adata.var['gene_name'] = adata.var['gene_name'].astype(str)
    
    # Convert to Series if needed for string operations
    gene_names = pd.Series(adata.var['gene_name'].values, index=adata.var_names)
    
    # Calculate QC metrics
    adata.var['mt'] = gene_names.str.startswith('MT-').fillna(False)
    adata.var['rp'] = (
        gene_names.str.startswith('RPS').fillna(False) |
        gene_names.str.startswith('RPL').fillna(False)
    )
    
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt', 'rp'], percent_top=None, log1p=False, inplace=True)
    
    initial_cells = adata.n_obs
    initial_genes = adata.n_vars
    
    # Filter cells
    logger.info(f"Initial cells: {initial_cells}")
    logger.info(f"Filtering criteria:")
    logger.info(f"  - Min genes per cell: {qc_params['min_genes_per_cell']}")
    logger.info(f"  - Max mitochondrial %: {qc_params['max_mitochondrial_pct']}")
    
    # Get filtering masks
    min_genes_mask = adata.obs['n_genes_by_counts'] > qc_params['min_genes_per_cell']
    max_mt_mask = adata.obs['pct_counts_mt'] < qc_params['max_mitochondrial_pct']
    
    logger.info(f"  - Cells passing min_genes filter: {min_genes_mask.sum()}/{len(min_genes_mask)}")
    logger.info(f"  - Cells passing max_mt filter: {max_mt_mask.sum()}/{len(max_mt_mask)}")
    
    adata = adata[
        min_genes_mask & max_mt_mask,
        :
    ].copy()
    
    # Also update layers
    if 'raw_counts' in adata.layers:
        adata.layers['raw_counts'] = adata.layers['raw_counts'][adata.obs_names, :]
    
    logger.info(f"Cells after QC: {adata.n_obs} ({100*adata.n_obs/initial_cells:.1f}%)")
    
    # Filter genes
    logger.info(f"Filtering genes (min_cells={qc_params['min_cells_per_gene']})...")
    sc.pp.filter_genes(adata, min_cells=qc_params['min_cells_per_gene'])
    logger.info(f"Genes after QC: {adata.n_vars} ({100*adata.n_vars/initial_genes:.1f}%)")
    
    # Note: raw_counts layer will be updated during normalization in Module 2
    
    # Validate after QC
    validate_adata(adata, "After QC", logger)
    
    return adata


def preprocess_data(config_path="config/config.yaml"):
    """
    Main preprocessing function with robust validation
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
        
    Returns
    -------
    ad.AnnData
        Preprocessed AnnData object
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 1: DATA DOWNLOAD AND PREPROCESSING (ROBUST VERSION)")
    logger.info("="*80)
    
    # Download data
    data_dir = download_geo_data(config)
    
    # Load and aggregate samples
    adata = aggregate_samples(data_dir, config)
    
    # Perform QC
    adata = perform_qc(adata, config)
    
    # CRITICAL: Ensure all string columns are properly encoded before saving
    logger.info("Finalizing data encoding...")
    for col in ['patient_id', 'sample_type', 'sample_id']:
        if col in adata.obs.columns:
            adata.obs[col] = adata.obs[col].astype(str)
    
    # Validate sample_type one more time before saving
    sample_types = adata.obs['sample_type'].unique()
    logger.info(f"Final sample_type validation: {sample_types}")
    if any(st in ['b', 'b\'', ''] for st in sample_types):
        logger.error("WARNING  CRITICAL: sample_type encoding issue detected before saving!")
        logger.error("Fixing sample_type values...")
        # Try to recover from sample_id
        for idx in adata.obs.index:
            sample_id = str(adata.obs.loc[idx, 'sample_id'])
            if 'Dura' in sample_id or 'dura' in sample_id.lower():
                adata.obs.loc[idx, 'sample_type'] = 'dura'
            elif 'BTI' in sample_id or 'bti' in sample_id.lower():
                adata.obs.loc[idx, 'sample_type'] = 'bti'
            else:
                adata.obs.loc[idx, 'sample_type'] = 'tumor'
        
        logger.info(f"Fixed sample_type values: {adata.obs['sample_type'].unique()}")
    
    # Save preprocessed data
    output_path = Path(config['project_root']) / config['dataset']['data_dir'].replace('raw', 'processed') / 'meningioma_scrnaseq_processed.h5ad'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Saving preprocessed data to {output_path}...")
    adata.write(output_path)
    logger.info(f"OK Saved preprocessed data to {output_path}")
    
    # Verify file can be read back correctly
    logger.info("Verifying saved file can be read correctly...")
    try:
        test_adata = ad.read_h5ad(output_path)
        test_types = test_adata.obs['sample_type'].unique()
        logger.info(f"OK File read successfully. Sample types: {test_types}")
        if any(st in ['b', 'b\'', ''] for st in test_types):
            logger.error("WARNING  CRITICAL: Encoding issue persists after saving!")
        else:
            logger.info("OK Sample type encoding is correct")
    except Exception as e:
        logger.error(f"WARNING  Error verifying saved file: {e}")
    
    # Generate QC report
    generate_qc_report(adata, config)
    
    return adata


def generate_qc_report(adata, config):
    """
    Generate QC report with visualizations
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
    """
    import matplotlib.pyplot as plt
    
    logger = setup_logger()
    logger.info("Generating QC report...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Cells per patient
    cells_per_patient = adata.obs.groupby('patient_id').size()
    axes[0, 0].bar(range(len(cells_per_patient)), cells_per_patient.values)
    axes[0, 0].set_xticks(range(len(cells_per_patient)))
    axes[0, 0].set_xticklabels(cells_per_patient.index, rotation=45, ha='right')
    axes[0, 0].set_title('Cells per Patient')
    axes[0, 0].set_ylabel('Number of Cells')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Genes per cell distribution
    axes[0, 1].hist(adata.obs['n_genes_by_counts'], bins=50, edgecolor='black')
    axes[0, 1].set_title('Genes per Cell Distribution')
    axes[0, 1].set_xlabel('Number of Genes')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Mitochondrial percentage
    axes[1, 0].hist(adata.obs['pct_counts_mt'], bins=50, edgecolor='black')
    axes[1, 0].set_title('Mitochondrial Content Distribution')
    axes[1, 0].set_xlabel('% Mitochondrial Genes')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Sample type composition
    sample_type_counts = adata.obs['sample_type'].value_counts()
    axes[1, 1].bar(range(len(sample_type_counts)), sample_type_counts.values)
    axes[1, 1].set_xticks(range(len(sample_type_counts)))
    axes[1, 1].set_xticklabels(sample_type_counts.index, rotation=45, ha='right')
    axes[1, 1].set_title('Cells by Sample Type')
    axes[1, 1].set_ylabel('Number of Cells')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = Path(config['project_root']) / config['output']['figures_dir'] / 'qc_metrics.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved QC plot to {output_path}")
    plt.close()


if __name__ == "__main__":
    adata = preprocess_data()

