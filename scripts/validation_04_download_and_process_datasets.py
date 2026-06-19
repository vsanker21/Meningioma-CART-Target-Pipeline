"""
Download and Process Additional Meningioma Datasets
Downloads datasets and processes them through the pipeline
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import subprocess
import requests
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# Additional datasets to download
ADDITIONAL_DATASETS = {
    'GSE165341': {
        'accession': 'GSE165341',
        'geo_url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165341',
        'download_url': 'https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE165341&format=file',
        'data_dir': 'data/raw/GSE165341'
    },
    'GSE136661': {
        'accession': 'GSE136661',
        'geo_url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE136661',
        'download_url': 'https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE136661&format=file',
        'data_dir': 'data/raw/GSE136661'
    },
    'GSE16581': {
        'accession': 'GSE16581',
        'geo_url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16581',
        'download_url': 'https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE16581&format=file',
        'data_dir': 'data/raw/GSE16581'
    },
    # PRJCA017724 is from GSA, not GEO - would need different download method
}

def download_geo_dataset(dataset_info, project_root_path):
    """
    Download a GEO dataset
    
    Note: This is a placeholder - actual download requires:
    1. GEO file browser or wget/curl
    2. Handling of large files
    3. Proper authentication if needed
    """
    logger = setup_logger()
    accession = dataset_info['accession']
    data_dir = project_root_path / dataset_info['data_dir']
    data_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Downloading {accession}...")
    logger.info(f"  URL: {dataset_info['geo_url']}")
    logger.info(f"  Target directory: {data_dir}")
    
    # In practice, would use:
    # - GEOquery R package
    # - wget/curl for direct download
    # - GEO file browser API
    
    logger.warning(f"  Manual download required for {accession}")
    logger.info(f"  Please download from: {dataset_info['geo_url']}")
    logger.info(f"  Save to: {data_dir}")
    
    return data_dir.exists() and len(list(data_dir.glob('*'))) > 0

def process_dataset_through_pipeline(dataset_accession, config_path="config/config.yaml"):
    """
    Process a dataset through the full pipeline
    """
    logger = setup_logger()
    logger.info(f"Processing {dataset_accession} through pipeline...")
    
    # Create dataset-specific config
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    
    # Create output directory for this dataset
    dataset_output_dir = project_root_path / 'results' / dataset_accession
    dataset_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run pipeline (would need to modify main_pipeline.py to accept dataset parameter)
    # For now, create a wrapper script
    logger.info(f"  Would run: python scripts/main_pipeline.py --dataset {dataset_accession}")
    logger.warning(f"  Pipeline execution requires dataset-specific configuration")
    
    # Expected output
    expected_output = project_root_path / 'results' / 'tables' / f'ranked_car_t_targets_{dataset_accession}.csv'
    
    return expected_output.exists()

def check_dataset_availability():
    """
    Check which datasets are already downloaded/processed
    """
    logger = setup_logger()
    logger.info("Checking dataset availability...")
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    
    status = {}
    
    # Check current dataset
    current_output = project_root_path / 'results' / 'tables' / 'ranked_car_t_targets.csv'
    status['GSE183655'] = {
        'downloaded': True,
        'processed': current_output.exists(),
        'output_file': str(current_output) if current_output.exists() else None
    }
    
    # Check additional datasets
    for accession, info in ADDITIONAL_DATASETS.items():
        data_dir = project_root_path / info['data_dir']
        output_file = project_root_path / 'results' / 'tables' / f'ranked_car_t_targets_{accession}.csv'
        
        status[accession] = {
            'downloaded': data_dir.exists() and len(list(data_dir.glob('*'))) > 0,
            'processed': output_file.exists(),
            'output_file': str(output_file) if output_file.exists() else None,
            'data_dir': str(data_dir)
        }
    
    return status

def create_download_instructions():
    """
    Create detailed download instructions
    """
    logger = setup_logger()
    logger.info("Creating download instructions...")
    
    instructions = """# Download Instructions for Additional Meningioma Datasets

## Method 1: Using GEOquery (R)

```r
library(GEOquery)
library(Biobase)

# Download GSE165341
gse165341 <- getGEO("GSE165341", GSEMatrix = TRUE)
# Extract expression data and save

# Download GSE136661
gse136661 <- getGEO("GSE136661", GSEMatrix = TRUE)

# Download GSE16581
gse16581 <- getGEO("GSE16581", GSEMatrix = TRUE)
```

## Method 2: Using wget/curl

```bash
# GSE165341
wget -r -nH --cut-dirs=3 "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165341/"

# GSE136661
wget -r -nH --cut-dirs=3 "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE136nnn/GSE136661/"

# GSE16581
wget -r -nH --cut-dirs=3 "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE16581/"
```

## Method 3: Manual Download

1. Visit the GEO accession page
2. Click "Download" → "Series Matrix File(s)" or "Supplementary Files"
3. Download and extract to the appropriate data directory

## Target Directories

- GSE165341: `data/raw/GSE165341/`
- GSE136661: `data/raw/GSE136661/`
- GSE16581: `data/raw/GSE16581/`

## Processing

After download, run:
```bash
python scripts/validation_04_download_and_process_datasets.py --process GSE165341
```

Or process all:
```bash
python scripts/validation_04_download_and_process_datasets.py --process-all
```
"""
    
    instructions_file = project_root / 'DATASET_DOWNLOAD_INSTRUCTIONS.md'
    instructions_file.write_text(instructions, encoding='utf-8')
    logger.info(f"Saved instructions to {instructions_file}")
    
    return instructions_file

def main():
    """
    Main function to download and process datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("MULTI-DATASET DOWNLOAD AND PROCESSING")
    logger.info("="*80)
    
    # Check current status
    status = check_dataset_availability()
    
    logger.info("\nDataset Status:")
    for accession, info in status.items():
        downloaded = "✓" if info['downloaded'] else "✗"
        processed = "✓" if info['processed'] else "✗"
        logger.info(f"  {accession}: Downloaded {downloaded}, Processed {processed}")
        if info.get('output_file'):
            logger.info(f"    Output: {info['output_file']}")
    
    # Create download instructions
    create_download_instructions()
    
    # Summary
    downloaded_count = sum(1 for info in status.values() if info['downloaded'])
    processed_count = sum(1 for info in status.values() if info['processed'])
    
    logger.info(f"\nSummary:")
    logger.info(f"  Datasets downloaded: {downloaded_count}/{len(status)}")
    logger.info(f"  Datasets processed: {processed_count}/{len(status)}")
    
    if processed_count < len(status):
        logger.info("\nNext steps:")
        logger.info("1. Download additional datasets (see DATASET_DOWNLOAD_INSTRUCTIONS.md)")
        logger.info("2. Process each dataset through the pipeline")
        logger.info("3. Run cross-dataset analysis")
    
    return status

if __name__ == "__main__":
    main()

