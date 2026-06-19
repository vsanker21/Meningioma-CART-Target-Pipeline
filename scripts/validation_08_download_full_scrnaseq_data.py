"""
Download Full scRNA-seq Data from GEO Datasets
Downloads complete count matrices and metadata for processing
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import requests
import gzip
import shutil
import subprocess
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# GEO datasets to download
GEO_DATASETS = {
    'GSE165341': {
        'accession': 'GSE165341',
        'geo_url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165341',
        'ftp_base': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165341/',
    },
    'GSE136661': {
        'accession': 'GSE136661',
        'geo_url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE136661',
        'ftp_base': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE136nnn/GSE136661/',
    },
    'GSE16581': {
        'accession': 'GSE16581',
        'geo_url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16581',
        'ftp_base': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE16581/',
    },
}

def download_geo_supplementary_files(accession, data_dir, logger):
    """
    Download supplementary files from GEO
    These typically contain the actual scRNA-seq count matrices
    """
    logger.info(f"Downloading supplementary files for {accession}...")
    
    # GEO supplementary files are typically in:
    # https://ftp.ncbi.nlm.nih.gov/geo/series/GSEXXXnnn/GSEXXX/suppl/
    
    suppl_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{accession[:len(accession)-3]}nnn/{accession}/suppl/"
    
    try:
        # Try to get file listing
        response = requests.get(suppl_url, timeout=30)
        if response.status_code == 200:
            logger.info(f"  Found supplementary files directory")
            # Parse HTML to find files (simplified - would need proper parsing)
            # For now, try common file patterns
            common_files = [
                f"{accession}_raw.tar.gz",
                f"{accession}_filtered.tar.gz",
                "matrix.mtx.gz",
                "barcodes.tsv.gz",
                "features.tsv.gz",
            ]
            
            downloaded = False
            for filename in common_files:
                file_url = suppl_url + filename
                try:
                    file_response = requests.get(file_url, timeout=60, stream=True)
                    if file_response.status_code == 200:
                        output_file = data_dir / filename
                        logger.info(f"  Downloading {filename}...")
                        with open(output_file, 'wb') as f:
                            for chunk in file_response.iter_content(chunk_size=8192):
                                f.write(chunk)
                        logger.info(f"  ✓ Downloaded: {output_file} ({output_file.stat().st_size / 1024 / 1024:.2f} MB)")
                        downloaded = True
                except Exception as e:
                    continue
            
            if not downloaded:
                logger.warning(f"  Could not auto-download files. Manual download required.")
                logger.info(f"  Visit: {suppl_url}")
                logger.info(f"  Or use: wget -r -nH --cut-dirs=3 {suppl_url}")
                return False
            
            return downloaded
        else:
            logger.warning(f"  Supplementary files directory not accessible (HTTP {response.status_code})")
            return False
    except Exception as e:
        logger.warning(f"  Error accessing supplementary files: {e}")
        return False

def download_using_geoquery_r(accession, data_dir, logger):
    """
    Use R GEOquery to download data (if R is available)
    """
    logger.info(f"Attempting to download {accession} using R GEOquery...")
    
    # Create R script
    r_script = f"""
library(GEOquery)
library(Biobase)

# Download dataset
gse <- getGEO("{accession}", GSEMatrix = FALSE, getGPL = FALSE)

# Get supplementary files
supp_files <- getGEOSuppFiles("{accession}", baseDir = "{data_dir}", makeDirectory = TRUE)

print(paste("Downloaded files:", paste(supp_files$fname, collapse=", ")))
"""
    
    r_script_file = data_dir / f"download_{accession}.R"
    r_script_file.write_text(r_script)
    
    # Try to run R script
    try:
        result = subprocess.run(
            ['Rscript', str(r_script_file)],
            capture_output=True,
            text=True,
            timeout=300
        )
        if result.returncode == 0:
            logger.info(f"  ✓ Successfully downloaded using R GEOquery")
            logger.info(f"  Output: {result.stdout}")
            return True
        else:
            logger.warning(f"  R script failed: {result.stderr}")
            logger.info(f"  R may not be installed, or GEOquery not available")
            return False
    except FileNotFoundError:
        logger.warning(f"  R not found. Install R and GEOquery package to use this method.")
        return False
    except Exception as e:
        logger.warning(f"  Error running R script: {e}")
        return False

def download_geo_dataset_full(accession, info):
    """
    Download full scRNA-seq data for a GEO dataset
    """
    logger = setup_logger()
    logger.info(f"\n{'='*80}")
    logger.info(f"Downloading Full scRNA-seq Data: {accession}")
    logger.info(f"{'='*80}")
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    data_dir = project_root_path / 'data' / 'raw' / accession
    data_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Target directory: {data_dir}")
    logger.info(f"GEO URL: {info['geo_url']}")
    
    # Method 1: Try R GEOquery (most reliable)
    if download_using_geoquery_r(accession, data_dir, logger):
        return True
    
    # Method 2: Try direct FTP download of supplementary files
    if download_geo_supplementary_files(accession, data_dir, logger):
        return True
    
    # Method 3: Provide manual download instructions
    logger.warning(f"\nAutomatic download failed for {accession}")
    logger.info(f"Manual download required:")
    logger.info(f"  1. Visit: {info['geo_url']}")
    logger.info(f"  2. Click 'Download' → 'Supplementary Files'")
    logger.info(f"  3. Download all files (typically .tar.gz or individual matrix files)")
    logger.info(f"  4. Extract to: {data_dir}")
    logger.info(f"\nOr use wget:")
    logger.info(f"  wget -r -nH --cut-dirs=3 '{info['ftp_base']}suppl/' -P {data_dir}")
    
    return False

def check_downloaded_data(accession, data_dir):
    """
    Check if downloaded data is complete
    """
    logger = setup_logger()
    logger.info(f"Checking downloaded data for {accession}...")
    
    # Look for common scRNA-seq file patterns
    required_patterns = [
        '*.mtx*',  # Matrix files
        '*.tsv*',  # Barcodes/features
        '*.tar.gz',  # Archive files
        '*.h5',  # H5 files
        '*.h5ad',  # AnnData files
    ]
    
    found_files = []
    for pattern in required_patterns:
        files = list(data_dir.glob(pattern))
        found_files.extend(files)
    
    if found_files:
        logger.info(f"  Found {len(found_files)} data files:")
        for f in found_files[:10]:  # Show first 10
            logger.info(f"    - {f.name} ({f.stat().st_size / 1024 / 1024:.2f} MB)")
        if len(found_files) > 10:
            logger.info(f"    ... and {len(found_files) - 10} more files")
        return True
    else:
        logger.warning(f"  No data files found in {data_dir}")
        return False

def main():
    """
    Download all datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("DOWNLOADING FULL scRNA-seq DATA FROM GEO")
    logger.info("="*80)
    
    results = {}
    
    for accession, info in GEO_DATASETS.items():
        logger.info(f"\nProcessing: {accession}")
        
        config = load_config()
        project_root_path = Path(config.get('project_root', project_root))
        data_dir = project_root_path / 'data' / 'raw' / accession
        
        # Download
        downloaded = download_geo_dataset_full(accession, info)
        
        # Check
        has_data = check_downloaded_data(accession, data_dir)
        
        results[accession] = {
            'downloaded': downloaded,
            'has_data': has_data,
            'data_dir': str(data_dir)
        }
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("DOWNLOAD SUMMARY")
    logger.info(f"{'='*80}")
    
    for accession, result in results.items():
        status = "✓" if result['has_data'] else "✗"
        logger.info(f"  {accession}: {status} Data available: {result['has_data']}")
        if result['has_data']:
            logger.info(f"    Location: {result['data_dir']}")
    
    successful = sum(1 for r in results.values() if r['has_data'])
    logger.info(f"\nSuccessfully downloaded: {successful}/{len(results)} datasets")
    
    if successful > 0:
        logger.info(f"\nNext step: Process datasets through pipeline")
        logger.info(f"  Run: python scripts/validation_09_process_all_datasets.py")
    
    return results

if __name__ == "__main__":
    main()















