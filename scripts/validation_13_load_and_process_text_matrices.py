"""
Load Text-Based Expression Matrices and Process Through Pipeline
Handles both scRNA-seq and bulk RNA-seq text matrices
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import scanpy as sc
import anndata as ad
import numpy as np
import gzip
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def load_text_matrix_to_annadata(text_file, logger):
    """
    Load text-based expression matrix and convert to AnnData
    """
    logger.info(f"Loading text matrix: {text_file.name}")
    
    try:
        # Read the file - handle different formats
        logger.info(f"  Reading file (this may take a while for large files)...")
        
        # Try reading first few lines to understand format
        with gzip.open(text_file, 'rt') as f:
            first_lines = [f.readline() for _ in range(5)]
        
        # Check format
        sep = '\t' if '\t' in first_lines[0] else ','
        header = first_lines[0].strip().split(sep)
        
        # Handle microarray format (ILMN probes) or standard format
        if 'ID_REF' in header[0] or 'ILMN' in first_lines[1]:
            # Microarray format - skip detection columns
            logger.info(f"  Detected microarray format")
            # Read skipping detection columns
            expression_df = pd.read_csv(text_file, sep=sep, index_col=0, compression='gzip')
            # Remove detection columns (columns with "Detection" in name)
            detection_cols = [col for col in expression_df.columns if 'Detection' in str(col)]
            expression_df = expression_df.drop(columns=detection_cols)
            sample_names = [col for col in expression_df.columns if col not in detection_cols]
        else:
            # Standard format
            expression_df = pd.read_csv(text_file, sep=sep, index_col=0, compression='gzip')
            sample_names = expression_df.columns.tolist()
        
        logger.info(f"  Found {len(sample_names)} samples")
        logger.info(f"  Loaded: {expression_df.shape[0]} genes/probes x {expression_df.shape[1]} samples")
        
        # Convert to AnnData
        # Transpose: samples x genes (cells x genes for scRNA-seq)
        adata = ad.AnnData(X=expression_df.T.values)
        adata.var_names = expression_df.index.values
        adata.obs_names = expression_df.columns.values
        
        # Add gene names
        adata.var['gene_name'] = adata.var_names
        
        logger.info(f"  ✓ Created AnnData: {adata.n_obs} cells/samples, {adata.n_vars} genes")
        
        return adata
        
    except Exception as e:
        logger.error(f"  Failed to load: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def determine_data_type(adata, logger):
    """
    Determine if data is scRNA-seq or bulk RNA-seq
    """
    logger.info("Determining data type...")
    
    # Heuristics:
    # - scRNA-seq: typically >1000 cells, sparse matrix, many zeros
    # - bulk RNA-seq: typically <100 samples, denser matrix
    
    n_samples = adata.n_obs
    sparsity = (adata.X == 0).sum() / adata.X.size if hasattr(adata.X, 'size') else 0
    
    if n_samples > 1000:
        logger.info(f"  Appears to be scRNA-seq: {n_samples} cells, sparsity: {sparsity:.2%}")
        return 'scrna_seq'
    elif n_samples < 200:
        logger.info(f"  Appears to be bulk RNA-seq: {n_samples} samples")
        return 'bulk_rna_seq'
    else:
        logger.info(f"  Ambiguous: {n_samples} samples, sparsity: {sparsity:.2%}")
        return 'unknown'

def process_gse165341(project_root_path, logger):
    """
    Process GSE165341 dataset
    """
    logger.info(f"\n{'='*80}")
    logger.info("Processing GSE165341")
    logger.info(f"{'='*80}")
    
    data_dir = project_root_path / 'data' / 'raw' / 'GSE165341'
    
    # Load non-normalized data (prefer raw counts)
    text_file = data_dir / 'GSE165341_non-normalized.txt.gz'
    if not text_file.exists():
        text_file = data_dir / 'GSE165341_normalized.txt.gz'
    
    if not text_file.exists():
        logger.error("  No data file found")
        return False
    
    # Load data
    adata = load_text_matrix_to_annadata(text_file, logger)
    if adata is None:
        return False
    
    # Determine data type
    data_type = determine_data_type(adata, logger)
    
    if data_type == 'bulk_rna_seq':
        logger.warning("  This appears to be bulk RNA-seq, not scRNA-seq")
        logger.warning("  Pipeline is designed for scRNA-seq data")
        logger.info("  Will attempt to process anyway, but results may differ")
    
    # Save processed data
    processed_dir = project_root_path / 'data' / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_file = processed_dir / 'GSE165341_processed.h5ad'
    
    logger.info(f"  Saving to: {output_file}")
    adata.write(output_file)
    logger.info(f"  ✓ Saved")
    
    # Create config
    base_config = load_config()
    dataset_config = base_config.copy()
    dataset_config['dataset']['geo_accession'] = 'GSE165341'
    dataset_config['dataset']['data_dir'] = 'data/raw/GSE165341'
    dataset_config['dataset']['processed_data'] = str(output_file.relative_to(project_root_path))
    
    # Update output paths to be dataset-specific
    dataset_config['output']['tables_dir'] = f"results/tables/GSE165341"
    dataset_config['output']['figures_dir'] = f"results/figures/GSE165341"
    
    config_dir = project_root_path / 'config' / 'datasets'
    config_dir.mkdir(exist_ok=True)
    config_file = config_dir / 'config_GSE165341.yaml'
    
    import yaml
    with open(config_file, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    logger.info(f"  ✓ Created config: {config_file}")
    
    return True, config_file, output_file

def process_gse136661(project_root_path, logger):
    """
    Process GSE136661 dataset
    """
    logger.info(f"\n{'='*80}")
    logger.info("Processing GSE136661")
    logger.info(f"{'='*80}")
    
    data_dir = project_root_path / 'data' / 'raw' / 'GSE136661'
    extracted_dir = data_dir / 'extracted'
    
    # Look for count files
    count_files = list(extracted_dir.glob('**/*counts*.txt.gz')) if extracted_dir.exists() else []
    
    if not count_files:
        logger.error("  No count files found")
        return False
    
    logger.info(f"  Found {len(count_files)} count files")
    
    # Load and combine count files
    logger.info("  Loading and combining count files...")
    count_dfs = []
    sample_names = []
    
    for count_file in count_files[:20]:  # Limit to first 20 for now
        sample_name = count_file.stem.replace('_htseq.counts', '').replace('.txt', '')
        try:
            df = pd.read_csv(count_file, sep='\t', index_col=0, compression='gzip', header=None, names=['count'])
            count_dfs.append(df)
            sample_names.append(sample_name)
            logger.info(f"    Loaded {sample_name}: {len(df)} genes")
        except Exception as e:
            logger.warning(f"    Failed to load {count_file.name}: {e}")
    
    if not count_dfs:
        logger.error("  No count files could be loaded")
        return False
    
    # Combine into matrix
    logger.info("  Combining into expression matrix...")
    expression_df = pd.concat(count_dfs, axis=1)
    expression_df.columns = sample_names
    
    logger.info(f"  Combined: {expression_df.shape[0]} genes x {expression_df.shape[1]} samples")
    
    # Convert to AnnData
    adata = ad.AnnData(X=expression_df.T.values)
    adata.var_names = expression_df.index.values
    adata.obs_names = expression_df.columns.values
    adata.var['gene_name'] = adata.var_names
    
    # Determine data type
    data_type = determine_data_type(adata, logger)
    
    # Save
    processed_dir = project_root_path / 'data' / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_file = processed_dir / 'GSE136661_processed.h5ad'
    
    logger.info(f"  Saving to: {output_file}")
    adata.write(output_file)
    logger.info(f"  ✓ Saved")
    
    # Create config
    base_config = load_config()
    dataset_config = base_config.copy()
    dataset_config['dataset']['geo_accession'] = 'GSE136661'
    dataset_config['dataset']['data_dir'] = 'data/raw/GSE136661'
    dataset_config['dataset']['processed_data'] = str(output_file.relative_to(project_root_path))
    dataset_config['output']['tables_dir'] = f"results/tables/GSE136661"
    dataset_config['output']['figures_dir'] = f"results/figures/GSE136661"
    
    config_dir = project_root_path / 'config' / 'datasets'
    config_dir.mkdir(exist_ok=True)
    config_file = config_dir / 'config_GSE136661.yaml'
    
    import yaml
    with open(config_file, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    logger.info(f"  ✓ Created config: {config_file}")
    
    return True, config_file, output_file

def main():
    """
    Load and prepare all datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("LOADING AND PREPARING DATASETS FOR PIPELINE")
    logger.info("="*80)
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    
    results = {}
    
    # Process GSE165341
    try:
        result = process_gse165341(project_root_path, logger)
        if result:
            success, config_file, processed_file = result
            results['GSE165341'] = {'success': success, 'config': config_file, 'processed': processed_file}
        else:
            results['GSE165341'] = {'success': False}
    except Exception as e:
        logger.error(f"GSE165341 processing failed: {e}")
        results['GSE165341'] = {'success': False}
    
    # Process GSE136661
    try:
        result = process_gse136661(project_root_path, logger)
        if result:
            success, config_file, processed_file = result
            results['GSE136661'] = {'success': success, 'config': config_file, 'processed': processed_file}
        else:
            results['GSE136661'] = {'success': False}
    except Exception as e:
        logger.error(f"GSE136661 processing failed: {e}")
        results['GSE136661'] = {'success': False}
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("PREPARATION SUMMARY")
    logger.info(f"{'='*80}")
    
    for accession, result in results.items():
        status = "✓" if result.get('success') else "✗"
        logger.info(f"  {accession}: {status}")
        if result.get('success'):
            logger.info(f"    Config: {result.get('config')}")
            logger.info(f"    Processed: {result.get('processed')}")
    
    successful = sum(1 for r in results.values() if r.get('success'))
    logger.info(f"\nSuccessfully prepared: {successful}/{len(results)} datasets")
    
    if successful > 0:
        logger.info(f"\nNext: Run pipeline on prepared datasets")
        logger.info(f"  Run: python scripts/validation_14_run_pipeline_on_all.py")
    
    return results

if __name__ == "__main__":
    main()

