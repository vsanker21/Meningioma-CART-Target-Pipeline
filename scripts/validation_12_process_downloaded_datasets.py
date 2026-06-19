"""
Process Downloaded Datasets Through Complete Pipeline
Adapts pipeline to work with different dataset formats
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
import tarfile
import gzip
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.main_pipeline import run_pipeline
import yaml

def find_data_files(data_dir):
    """
    Find scRNA-seq data files in various formats
    """
    logger = setup_logger()
    logger.info(f"Searching for data files in {data_dir}...")
    
    # Look for different file formats
    patterns = {
        '10x_mtx': list(data_dir.glob('**/matrix.mtx*')),
        '10x_barcodes': list(data_dir.glob('**/barcodes.tsv*')),
        '10x_features': list(data_dir.glob('**/features.tsv*')),
        '10x_genes': list(data_dir.glob('**/genes.tsv*')),
        'h5ad': list(data_dir.glob('**/*.h5ad')),
        'h5': list(data_dir.glob('**/*.h5')),
        'csv': list(data_dir.glob('**/*counts*.csv*')),
        'txt_gz': list(data_dir.glob('**/*normalized*.txt.gz')),
    }
    
    found = {k: v for k, v in patterns.items() if v}
    
    for pattern, files in found.items():
        logger.info(f"  Found {len(files)} {pattern} files")
        for f in files[:5]:
            logger.info(f"    - {f.relative_to(data_dir)}")
    
    return found

def load_10x_data(data_dir, logger):
    """
    Load 10x Genomics format data
    """
    logger.info("Attempting to load 10x format data...")
    
    # Find 10x files
    matrix_files = list(data_dir.glob('**/matrix.mtx*'))
    barcode_files = list(data_dir.glob('**/barcodes.tsv*'))
    feature_files = list(data_dir.glob('**/features.tsv*'))
    gene_files = list(data_dir.glob('**/genes.tsv*'))
    
    if not matrix_files:
        return None
    
    # Group by sample (assuming files are in sample subdirectories)
    samples = {}
    for matrix_file in matrix_files:
        sample_dir = matrix_file.parent
        sample_name = sample_dir.name
        
        barcode_file = next((f for f in barcode_files if sample_dir in f.parents), None)
        feature_file = next((f for f in feature_files if sample_dir in f.parents), None)
        gene_file = next((f for f in gene_files if sample_dir in f.parents), None)
        
        if barcode_file:
            samples[sample_name] = {
                'matrix': matrix_file,
                'barcodes': barcode_file,
                'features': feature_file or gene_file,
                'dir': sample_dir
            }
    
    if not samples:
        # Try loading from single directory
        sample_dir = matrix_files[0].parent
        barcode_file = barcode_files[0] if barcode_files else None
        feature_file = feature_files[0] if feature_files else (gene_files[0] if gene_files else None)
        
        if barcode_file and feature_file:
            logger.info(f"  Loading from single directory: {sample_dir}")
            try:
                adata = sc.read_10x_mtx(sample_dir, var_names='gene_symbols', cache=True)
                logger.info(f"  ✓ Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
                return adata
            except Exception as e:
                logger.warning(f"  Failed to load: {e}")
    
    # Load multiple samples
    adata_list = []
    for sample_name, files in samples.items():
        try:
            logger.info(f"  Loading sample: {sample_name}")
            adata = sc.read_10x_mtx(files['dir'], var_names='gene_symbols', cache=True)
            adata.obs['sample'] = sample_name
            adata_list.append(adata)
            logger.info(f"    ✓ {adata.n_obs} cells, {adata.n_vars} genes")
        except Exception as e:
            logger.warning(f"    Failed: {e}")
    
    if adata_list:
        # Concatenate
        logger.info(f"  Concatenating {len(adata_list)} samples...")
        adata = ad.concat(adata_list, join='outer', label='sample', index_unique='-')
        logger.info(f"  ✓ Combined: {adata.n_obs} cells, {adata.n_vars} genes")
        return adata
    
    return None

def load_text_matrix(data_dir, logger):
    """
    Load text-based expression matrix
    """
    logger.info("Attempting to load text matrix...")
    
    # Look for normalized/non-normalized text files
    text_files = list(data_dir.glob('**/*normalized*.txt.gz')) + \
                 list(data_dir.glob('**/*non-normalized*.txt.gz')) + \
                 list(data_dir.glob('**/*expression*.txt.gz'))
    
    if not text_files:
        return None
    
    # Try to load the first text file
    text_file = text_files[0]
    logger.info(f"  Loading: {text_file.name}")
    
    try:
        # Read as CSV/TSV
        df = pd.read_csv(text_file, sep='\t', index_col=0, compression='gzip', nrows=1000)
        logger.info(f"  File format: {df.shape[0]} rows x {df.shape[1]} columns (first 1000 rows)")
        logger.info(f"  Would need to load full file and convert to AnnData")
        logger.warning(f"  Full loading requires significant memory")
        return None  # Would need full implementation
    except Exception as e:
        logger.warning(f"  Failed to load text file: {e}")
        return None

def prepare_dataset_for_pipeline(accession, data_dir, project_root_path, logger):
    """
    Prepare dataset and create config for pipeline processing
    """
    logger.info(f"Preparing {accession} for pipeline processing...")
    
    # Find data files
    found_files = find_data_files(data_dir)
    
    # Try to load data
    adata = None
    
    # Method 1: Try 10x format
    if '10x_mtx' in found_files:
        adata = load_10x_data(data_dir, logger)
    
    # Method 2: Try text matrix
    if adata is None and ('txt_gz' in found_files or 'csv' in found_files):
        adata = load_text_matrix(data_dir, logger)
    
    # Method 3: Try h5ad
    if adata is None and 'h5ad' in found_files:
        h5ad_file = found_files['h5ad'][0]
        logger.info(f"  Loading h5ad: {h5ad_file}")
        try:
            adata = sc.read_h5ad(h5ad_file)
            logger.info(f"  ✓ Loaded: {adata.n_obs} cells, {adata.n_vars} genes")
        except Exception as e:
            logger.warning(f"  Failed: {e}")
    
    if adata is None:
        logger.error(f"  Could not load data for {accession}")
        logger.info(f"  Available files: {found_files}")
        return False
    
    # Save processed data
    processed_dir = project_root_path / 'data' / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_file = processed_dir / f'{accession}_processed.h5ad'
    
    logger.info(f"  Saving to: {output_file}")
    adata.write(output_file)
    logger.info(f"  ✓ Saved processed data")
    
    # Create dataset-specific config
    base_config = load_config()
    dataset_config = base_config.copy()
    
    # Update config for this dataset
    dataset_config['dataset']['geo_accession'] = accession
    dataset_config['dataset']['data_dir'] = f"data/raw/{accession}"
    dataset_config['dataset']['processed_data'] = str(output_file.relative_to(project_root_path))
    
    # Save config
    config_dir = project_root_path / 'config' / 'datasets'
    config_dir.mkdir(exist_ok=True)
    config_file = config_dir / f'config_{accession}.yaml'
    
    with open(config_file, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    logger.info(f"  ✓ Created config: {config_file}")
    
    return True, config_file, output_file

def process_dataset_through_pipeline(accession, config_file, logger):
    """
    Run the complete pipeline on a dataset
    """
    logger.info(f"Running pipeline for {accession}...")
    
    try:
        # Run pipeline
        results = run_pipeline(
            config_path=str(config_file),
            start_from=1,
            end_at=8,
            skip_steps=None,
            run_advanced=True
        )
        
        # Check for output
        config = load_config(str(config_file))
        project_root_path = Path(config.get('project_root', project_root))
        tables_dir = project_root_path / config['output']['tables_dir']
        output_file = tables_dir / f'ranked_car_t_targets_{accession}.csv'
        
        if output_file.exists():
            logger.info(f"  ✓ Pipeline complete!")
            logger.info(f"  Output: {output_file}")
            return True
        else:
            logger.warning(f"  Pipeline completed but output not found")
            return False
            
    except Exception as e:
        logger.error(f"  Pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def main():
    """
    Process all downloaded datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("PROCESSING DOWNLOADED DATASETS THROUGH PIPELINE")
    logger.info("="*80)
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    
    datasets_to_process = {
        'GSE165341': project_root_path / 'data' / 'raw' / 'GSE165341',
        'GSE136661': project_root_path / 'data' / 'raw' / 'GSE136661',
    }
    
    results = {}
    
    for accession, data_dir in datasets_to_process.items():
        if not data_dir.exists():
            logger.warning(f"Skipping {accession}: data directory not found")
            continue
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing: {accession}")
        logger.info(f"{'='*80}")
        
        # Prepare dataset
        prep_result = prepare_dataset_for_pipeline(accession, data_dir, project_root_path, logger)
        if not prep_result:
            results[accession] = False
            continue
        
        success, config_file, processed_file = prep_result
        
        if not success:
            results[accession] = False
            continue
        
        # Run pipeline
        pipeline_success = process_dataset_through_pipeline(accession, config_file, logger)
        results[accession] = pipeline_success
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("PROCESSING SUMMARY")
    logger.info(f"{'='*80}")
    
    successful = sum(1 for success in results.values() if success)
    for accession, success in results.items():
        status = "✓" if success else "✗"
        logger.info(f"  {accession}: {status}")
    
    logger.info(f"\nSuccessfully processed: {successful}/{len(results)} datasets")
    
    if successful > 0:
        logger.info(f"\nNext: Run cross-dataset analysis")
        logger.info(f"  Run: python scripts/validation_05_run_multi_dataset_analysis.py")
    
    return results

if __name__ == "__main__":
    main()















