"""
Download GEO scRNA-seq Data Using wget/curl
Downloads supplementary files directly from GEO FTP
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import subprocess
import requests
from bs4 import BeautifulSoup
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

GEO_DATASETS = {
    'GSE165341': {
        'accession': 'GSE165341',
        'suppl_url': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165341/suppl/',
    },
    'GSE136661': {
        'accession': 'GSE136661',
        'suppl_url': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE136nnn/GSE136661/suppl/',
    },
    'GSE16581': {
        'accession': 'GSE16581',
        'suppl_url': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE16581/suppl/',
    },
}

def list_ftp_directory(url):
    """
    List files in FTP directory by parsing HTML
    """
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            files = []
            for link in soup.find_all('a'):
                href = link.get('href')
                if href and not href.startswith('../') and not href.endswith('/'):
                    files.append(href)
            return files
    except Exception as e:
        return []
    return []

def download_file_with_requests(url, output_path, logger):
    """
    Download a file using requests
    """
    try:
        logger.info(f"  Downloading: {url}")
        response = requests.get(url, stream=True, timeout=300)
        if response.status_code == 200:
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(output_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            percent = (downloaded / total_size) * 100
                            if downloaded % (10 * 1024 * 1024) == 0:  # Print every 10MB
                                logger.info(f"    Progress: {percent:.1f}% ({downloaded / 1024 / 1024:.1f} MB)")
            
            file_size = output_path.stat().st_size / 1024 / 1024
            logger.info(f"  ✓ Downloaded: {output_path.name} ({file_size:.2f} MB)")
            return True
        else:
            logger.warning(f"  HTTP {response.status_code}: {url}")
            return False
    except Exception as e:
        logger.error(f"  Download failed: {e}")
        return False

def download_with_wget(url, output_dir, logger):
    """
    Download using wget if available
    """
    try:
        cmd = ['wget', '-r', '-nH', '--cut-dirs=3', '--no-parent', url, '-P', str(output_dir)]
        logger.info(f"  Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            logger.info(f"  ✓ wget download successful")
            return True
        else:
            logger.warning(f"  wget failed: {result.stderr}")
            return False
    except FileNotFoundError:
        logger.warning(f"  wget not found. Install wget or use manual download.")
        return False
    except Exception as e:
        logger.error(f"  wget error: {e}")
        return False

def download_dataset_files(accession, info, project_root_path):
    """
    Download all files for a dataset
    """
    logger = setup_logger()
    logger.info(f"\n{'='*80}")
    logger.info(f"Downloading: {accession}")
    logger.info(f"{'='*80}")
    
    data_dir = project_root_path / 'data' / 'raw' / accession
    data_dir.mkdir(parents=True, exist_ok=True)
    
    suppl_url = info['suppl_url']
    logger.info(f"Supplementary files URL: {suppl_url}")
    
    # Method 1: Try wget (most reliable for FTP)
    logger.info("\nAttempting download with wget...")
    if download_with_wget(suppl_url, data_dir, logger):
        # Check if files were downloaded
        files = list(data_dir.glob('**/*'))
        if len(files) > 0:
            logger.info(f"  Found {len(files)} downloaded files")
            return True
    
    # Method 2: List and download individual files
    logger.info("\nListing files in directory...")
    files = list_ftp_directory(suppl_url)
    
    if not files:
        logger.warning("  Could not list files. Trying direct download of common file patterns...")
        # Try common file patterns
        common_patterns = [
            f"{accession}_raw.tar.gz",
            f"{accession}_filtered.tar.gz",
            "matrix.mtx.gz",
            "barcodes.tsv.gz",
            "features.tsv.gz",
        ]
        
        downloaded = False
        for filename in common_patterns:
            file_url = suppl_url + filename
            output_file = data_dir / filename
            if download_file_with_requests(file_url, output_file, logger):
                downloaded = True
        
        return downloaded
    
    logger.info(f"  Found {len(files)} files in directory")
    
    # Download each file
    downloaded_count = 0
    for filename in files:
        if filename and not filename.startswith('?'):
            file_url = suppl_url + filename
            output_file = data_dir / filename
            
            # Skip if already downloaded
            if output_file.exists():
                logger.info(f"  Skipping (exists): {filename}")
                downloaded_count += 1
                continue
            
            if download_file_with_requests(file_url, output_file, logger):
                downloaded_count += 1
    
    logger.info(f"\nDownloaded {downloaded_count}/{len(files)} files")
    
    return downloaded_count > 0

def main():
    """
    Download all datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("DOWNLOADING FULL scRNA-seq DATA FROM GEO (wget method)")
    logger.info("="*80)
    
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    
    results = {}
    
    for accession, info in GEO_DATASETS.items():
        success = download_dataset_files(accession, info, project_root_path)
        results[accession] = success
    
    # Summary
    logger.info(f"\n{'='*80}")
    logger.info("DOWNLOAD SUMMARY")
    logger.info(f"{'='*80}")
    
    successful = sum(1 for success in results.values() if success)
    for accession, success in results.items():
        status = "✓" if success else "✗"
        data_dir = project_root_path / 'data' / 'raw' / accession
        file_count = len(list(data_dir.glob('*'))) if data_dir.exists() else 0
        logger.info(f"  {accession}: {status} ({file_count} files)")
    
    logger.info(f"\nSuccessfully downloaded: {successful}/{len(results)} datasets")
    
    if successful > 0:
        logger.info(f"\nNext step: Process datasets through pipeline")
        logger.info(f"  Run: python scripts/validation_09_process_all_datasets.py")
    else:
        logger.info(f"\nManual download may be required:")
        logger.info(f"  Visit GEO pages and download supplementary files manually")
        logger.info(f"  Or install wget and run this script again")
    
    return results

if __name__ == "__main__":
    main()















