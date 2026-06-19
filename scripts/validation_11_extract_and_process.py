"""
Extract Downloaded Files and Process Through Pipeline
Extracts .tar files and processes each dataset
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import tarfile
import gzip
import shutil
import pandas as pd
import scanpy as sc
import anndata as ad
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def extract_tar_file(tar_path, extract_dir, logger):
    """
    Extract .tar file
    """
    logger.info(f"Extracting {tar_path.name}...")
    try:
        with tarfile.open(tar_path, 'r') as tar:
            tar.extractall(extract_dir)
        logger.info(f"  ✓ Extracted to {extract_dir}")
        return True
    except Exception as e:
        logger.error(f"  Extraction failed: {e}")
        return False

def process_gse165341_data(data_dir, project_root_path, logger):
    """
    Process GSE165341 data
    This dataset has normalized and non-normalized text files
    """
    logger.info("Processing GSE165341 data...")
    
    # Look for normalized or non-normalized files
    normalized_file = data_dir / 'GSE165341_normalized.txt.gz'
    non_normalized_file = data_dir / 'GSE165341_non-normalized.txt.gz'
    raw_tar = data_dir / 'GSE165341_RAW.tar'
    
    # Extract RAW.tar first to get individual sample files
    if raw_tar.exists():
        extract_dir = data_dir / 'extracted'
        extract_dir.mkdir(exist_ok=True)
        extract_tar_file(raw_tar, extract_dir, logger)
        
        # Look for matrix files in extracted directory
        matrix_files = list(extract_dir.glob('**/*matrix.mtx*'))
        barcode_files = list(extract_dir.glob('**/*barcodes.tsv*'))
        feature_files = list(extract_dir.glob('**/*features.tsv*'))
        gene_files = list(extract_dir.glob('**/*genes.tsv*'))
        
        if matrix_files:
            logger.info(f"  Found {len(matrix_files)} matrix files")
            # Process 10x format files
            # Would need to aggregate samples similar to GSE183655
            return True
    
    # Try normalized/non-normalized text files
    if normalized_file.exists() or non_normalized_file.exists():
        logger.info("  Found normalized/non-normalized text files")
        # These are typically gene x cell matrices
        # Would need to load and convert to AnnData
        return True
    
    logger.warning("  Could not find processable data files")
    return False

def process_gse136661_data(data_dir, project_root_path, logger):
    """
    Process GSE136661 data
    """
    logger.info("Processing GSE136661 data...")
    
    raw_tar = data_dir / 'GSE136661_RAW.tar'
    
    if raw_tar.exists():
        extract_dir = data_dir / 'extracted'
        extract_dir.mkdir(exist_ok=True)
        extract_tar_file(raw_tar, extract_dir, logger)
        
        # Look for matrix files
        matrix_files = list(extract_dir.glob('**/*matrix.mtx*'))
        if matrix_files:
            logger.info(f"  Found {len(matrix_files)} matrix files")
            return True
    
    logger.warning("  Could not find processable data files")
    return False

def create_processed_ann_data(accession, data_dir, project_root_path, logger):
    """
    Create AnnData object from downloaded data
    This is a simplified version - full processing would use the complete pipeline
    """
    logger.info(f"Creating AnnData object for {accession}...")
    
    # For now, create a placeholder that indicates data is available
    # Full processing would require running the complete pipeline
    
    output_file = project_root_path / 'data' / 'processed' / f'{accession}_processed.h5ad'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Check if we can actually process the data
    extract_dir = data_dir / 'extracted'
    matrix_files = list(extract_dir.glob('**/*matrix.mtx*')) if extract_dir.exists() else []
    
    if not matrix_files:
        logger.warning(f"  No matrix files found. Data may need manual processing.")
        logger.info(f"  Data available in: {data_dir}")
        return False
    
    logger.info(f"  Found data files. Full processing requires pipeline execution.")
    logger.info(f"  Would create: {output_file}")
    
    return False  # Indicate that full processing is needed

def main():
    """
    Extract and prepare datasets for processing
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("EXTRACTING AND PREPARING DATASETS")
    logger.info("="*80)
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    
    datasets_to_process = {
        'GSE165341': {
            'data_dir': project_root_path / 'data' / 'raw' / 'GSE165341',
            'processor': process_gse165341_data
        },
        'GSE136661': {
            'data_dir': project_root_path / 'data' / 'raw' / 'GSE136661',
            'processor': process_gse136661_data
        },
    }
    
    results = {}
    
    for accession, info in datasets_to_process.items():
        data_dir = info['data_dir']
        processor = info['processor']
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing: {accession}")
        logger.info(f"{'='*80}")
        
        if not data_dir.exists():
            logger.warning(f"  Data directory not found: {data_dir}")
            results[accession] = False
            continue
        
        # Extract .tar files
        tar_files = list(data_dir.glob('*.tar'))
        for tar_file in tar_files:
            extract_dir = data_dir / 'extracted'
            extract_tar_file(tar_file, extract_dir, logger)
        
        # Process data
        success = processor(data_dir, project_root_path, logger)
        results[accession] = success
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("EXTRACTION SUMMARY")
    logger.info(f"{'='*80}")
    
    for accession, success in results.items():
        status = "✓" if success else "✗"
        logger.info(f"  {accession}: {status}")
    
    successful = sum(1 for s in results.values() if s)
    logger.info(f"\nExtracted and prepared: {successful}/{len(results)} datasets")
    
    if successful > 0:
        logger.info(f"\nNext: Process through full pipeline")
        logger.info(f"  This requires running the complete pipeline on each dataset")
        logger.info(f"  See: scripts/validation_09_process_all_datasets.py")
    
    return results

if __name__ == "__main__":
    main()















