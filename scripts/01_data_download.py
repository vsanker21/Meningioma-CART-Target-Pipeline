"""
Module 1: Data Download and Preprocessing
Downloads GSE183655 dataset and performs quality control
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

try:
    from scripts.utils.config_loader import load_config
    from scripts.utils.logger import setup_logger
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from scripts.utils.config_loader import load_config
    from scripts.utils.logger import setup_logger

# Set scanpy settings
sc.settings.verbosity = 3
sc.settings.set_figure_params(dpi=80, facecolor='white')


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


def load_sample_data(data_dir, pattern):
    """
    Load a single sample from the dataset using a file pattern
    
    Parameters
    ----------
    data_dir : Path
        Directory containing data files
    pattern : str
        File pattern to match (e.g., 'GSM5567093_MSC1')
        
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
            # Use scanpy's read_10x_mtx or scipy.io.mmread
            from scipy.io import mmread
            if str(matrix_path).endswith('.gz'):
                import gzip
                X = mmread(gzip.open(matrix_path, 'rb')).T.tocsr()
            else:
                X = mmread(str(matrix_path)).T.tocsr()
            
            # Load barcodes
            if str(barcodes_path).endswith('.gz'):
                barcodes = pd.read_csv(gzip.open(barcodes_path, 'rt'), sep='\t', header=None)[0].values
            else:
                barcodes = pd.read_csv(barcodes_path, sep='\t', header=None)[0].values
            
            # Load features
            if str(features_path).endswith('.gz'):
                features = pd.read_csv(gzip.open(features_path, 'rt'), sep='\t', header=None)
            else:
                features = pd.read_csv(features_path, sep='\t', header=None)
            
            # Create AnnData object
            adata = ad.AnnData(X=X)
            adata.obs_names = [f"{pattern}_{b}" for b in barcodes]
            adata.var_names = features[0].values if len(features.columns) > 0 else features.index.values
            
            if len(features.columns) > 1:
                adata.var['gene_name'] = features[1].values
            else:
                adata.var['gene_name'] = adata.var_names
            
            if len(features.columns) > 2:
                adata.var['feature_type'] = features[2].values
            else:
                adata.var['feature_type'] = 'Gene Expression'
            
            # Extract patient ID and sample type from pattern
            # Pattern format: GSM5567093_MSC1 or GSM5567097_MSC4-Dura
            if 'Dura' in pattern:
                sample_type = 'dura'
                patient_id = pattern.split('_')[1].split('-')[0]  # Extract MSC4 from MSC4-Dura
            elif 'BTI' in pattern:
                sample_type = 'bti'
                patient_id = pattern.split('_')[1].split('-')[0]  # Extract MSC5 from MSC5-BTI
            else:
                sample_type = 'tumor'
                patient_id = pattern.split('_')[1]  # Extract MSC1 from GSM5567093_MSC1
            
            adata.obs['patient_id'] = patient_id
            adata.obs['sample_type'] = sample_type
            
            return adata
        except Exception as e:
            logger = setup_logger()
            logger.warning(f"Error loading {pattern}: {e}")
            return None
    
    return None


def aggregate_samples(data_dir, config):
    """
    Aggregate all samples into a single AnnData object
    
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
    import glob
    matrix_files = list(data_dir.glob("*_matrix.mtx*"))
    
    if len(matrix_files) == 0:
        raise ValueError("No matrix files found in data directory")
    
    # Extract patterns from filenames
    patterns = []
    for matrix_file in matrix_files:
        # Extract pattern: GSM5567093_MSC1 from GSM5567093_MSC1_matrix.mtx.gz
        pattern = matrix_file.name.replace('_matrix.mtx.gz', '').replace('_matrix.mtx', '')
        patterns.append(pattern)
    
    logger.info(f"Found {len(patterns)} samples to load")
    
    adata_list = []
    for pattern in patterns:
        adata = load_sample_data(data_dir, pattern)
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
    
    # Ensure gene_name column exists after concatenation
    if 'gene_name' not in adata.var.columns:
        logger.info("gene_name column missing after concatenation, creating from var_names...")
        adata.var['gene_name'] = adata.var_names.values
    else:
        # Fill any missing values with var_names
        missing_mask = adata.var['gene_name'].isna()
        if missing_mask.any():
            logger.info(f"Filling {missing_mask.sum()} missing gene_name values with var_names...")
            adata.var.loc[missing_mask, 'gene_name'] = adata.var_names[missing_mask].values
    
    logger.info(f"Combined dataset shape: {adata.shape}")
    logger.info(f"Number of samples: {len(adata.obs['sample_id'].unique())}")
    
    return adata


def perform_qc(adata, config):
    """
    Perform quality control on the dataset
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        QC-filtered AnnData object
    """
    logger = setup_logger()
    logger.info("Performing quality control...")
    
    qc_params = config['qc']
    
    # Ensure gene_name exists, use var_names as fallback
    if 'gene_name' not in adata.var.columns:
        logger.warning("gene_name column not found, using var_names for QC metrics")
        adata.var['gene_name'] = adata.var_names.values
    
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
    adata = adata[
        (adata.obs['n_genes_by_counts'] > qc_params['min_genes_per_cell']) &
        (adata.obs['pct_counts_mt'] < qc_params['max_mitochondrial_pct']),
        :
    ].copy()
    
    logger.info(f"Cells after QC: {adata.n_obs} ({100*adata.n_obs/initial_cells:.1f}%)")
    
    # Filter genes
    sc.pp.filter_genes(adata, min_cells=qc_params['min_cells_per_gene'])
    logger.info(f"Genes after QC: {adata.n_vars} ({100*adata.n_vars/initial_genes:.1f}%)")
    
    return adata


def preprocess_data(config_path="config/config.yaml"):
    """
    Main preprocessing function
    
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
    logger.info("MODULE 1: DATA DOWNLOAD AND PREPROCESSING")
    logger.info("="*80)
    
    # Download data
    data_dir = download_geo_data(config)
    
    # Load and aggregate samples
    adata = aggregate_samples(data_dir, config)
    
    # Perform QC
    adata = perform_qc(adata, config)
    
    # Save preprocessed data
    output_path = Path(config['project_root']) / config['dataset']['data_dir'].replace('raw', 'processed') / 'meningioma_scrnaseq_processed.h5ad'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write(output_path)
    logger.info(f"Saved preprocessed data to {output_path}")
    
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
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved QC plot to {output_path}")
    plt.close()


if __name__ == "__main__":
    adata = preprocess_data()

