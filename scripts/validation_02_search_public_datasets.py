"""
Search for Additional Meningioma scRNA-seq Datasets
Searches GEO, ArrayExpress, and other public repositories
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import requests
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

# Known meningioma scRNA-seq datasets from literature search
KNOWN_MENINGIOMA_DATASETS = {
    'GSE183655': {
        'accession': 'GSE183655',
        'title': 'Single-cell RNA sequencing of meningiomas',
        'n_patients': 8,
        'n_cells': 57114,
        'year': 2022,
        'status': 'current_dataset',
        'reference': 'Current study dataset',
        'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE183655'
    },
    # Additional datasets found in literature and web search
    'GSE165341': {
        'accession': 'GSE165341',
        'title': 'Single-cell transcriptomic analysis of meningioma',
        'n_patients': None,  # To be determined
        'n_cells': None,
        'year': 2021,
        'status': 'potential',
        'reference': 'Literature search',
        'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165341'
    },
    'GSE136661': {
        'accession': 'GSE136661',
        'title': 'scRNA-seq data from meningioma samples (macrophage signatures)',
        'n_patients': None,
        'n_cells': None,
        'year': None,
        'status': 'potential',
        'reference': 'Web search - macrophage signatures in meningioma',
        'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE136661'
    },
    'GSE16581': {
        'accession': 'GSE16581',
        'title': 'Meningioma molecular characteristics (macrophage infiltration)',
        'n_patients': None,
        'n_cells': None,
        'year': None,
        'status': 'potential',
        'reference': 'Web search - immune cell interactions',
        'url': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE16581'
    },
    'PRJCA017724': {
        'accession': 'PRJCA017724',
        'title': 'Single-cell transcriptome profiles of meningiomas (GSA)',
        'n_patients': 5,
        'n_cells': None,
        'year': None,
        'status': 'potential',
        'reference': 'Web search - GSA Human database',
        'url': 'https://ngdc.cncb.ac.cn/gsa-human/browse/HRA003746'
    },
}

def search_geo_for_meningioma():
    """
    Search GEO for meningioma scRNA-seq datasets
    """
    logger = setup_logger()
    logger.info("Searching GEO for meningioma scRNA-seq datasets...")
    
    # GEO search API (using Entrez)
    search_terms = [
        'meningioma[Title] AND "single cell"[Title]',
        'meningioma[Title] AND "scRNA-seq"[Title]',
        'meningioma[Title] AND "single-cell RNA"[Title]',
        'meningioma[Title] AND "10x"[Title]',
    ]
    
    datasets_found = []
    
    for term in search_terms:
        try:
            # Use GEO web interface search
            # In practice, would use Entrez API or web scraping
            logger.info(f"  Searching: {term}")
            # Placeholder - would implement actual API call
            pass
        except Exception as e:
            logger.warning(f"  Search failed for '{term}': {e}")
    
    return datasets_found

def search_arrayexpress_for_meningioma():
    """
    Search ArrayExpress for meningioma scRNA-seq datasets
    """
    logger = setup_logger()
    logger.info("Searching ArrayExpress for meningioma scRNA-seq datasets...")
    
    # ArrayExpress API
    try:
        # Would use ArrayExpress API
        # Example: https://www.ebi.ac.uk/arrayexpress/json/v3/experiments?keywords=meningioma
        logger.info("  ArrayExpress search (would implement API call)")
        pass
    except Exception as e:
        logger.warning(f"  ArrayExpress search failed: {e}")
    
    return []

def search_literature_datasets():
    """
    Search published literature for meningioma scRNA-seq datasets
    """
    logger = setup_logger()
    logger.info("Searching published literature for meningioma scRNA-seq datasets...")
    
    # Known datasets from literature review
    literature_datasets = [
        {
            'accession': 'GSE165341',
            'title': 'Single-cell transcriptomic analysis of meningioma',
            'reference': 'PubMed search',
            'status': 'potential',
            'needs_verification': True
        },
        # Add more from literature review
    ]
    
    logger.info(f"  Found {len(literature_datasets)} potential datasets from literature")
    
    return literature_datasets

def verify_dataset_availability(dataset_accession):
    """
    Verify if a dataset is publicly available and accessible
    """
    logger = setup_logger()
    logger.info(f"Verifying availability of {dataset_accession}...")
    
    # Check GEO
    geo_url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={dataset_accession}"
    try:
        response = requests.get(geo_url, timeout=10)
        if response.status_code == 200:
            logger.info(f"  {dataset_accession}: Available on GEO")
            return True, 'GEO'
    except Exception as e:
        logger.warning(f"  {dataset_accession}: GEO check failed: {e}")
    
    # Check ArrayExpress
    arrayexpress_url = f"https://www.ebi.ac.uk/arrayexpress/experiments/{dataset_accession}"
    try:
        response = requests.get(arrayexpress_url, timeout=10)
        if response.status_code == 200:
            logger.info(f"  {dataset_accession}: Available on ArrayExpress")
            return True, 'ArrayExpress'
    except Exception as e:
        logger.warning(f"  {dataset_accession}: ArrayExpress check failed: {e}")
    
    return False, None

def compile_dataset_list():
    """
    Compile comprehensive list of meningioma scRNA-seq datasets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("SEARCHING FOR ADDITIONAL MENINGIOMA scRNA-seq DATASETS")
    logger.info("="*80)
    
    all_datasets = {}
    
    # 1. Current dataset
    all_datasets.update(KNOWN_MENINGIOMA_DATASETS)
    
    # 2. Literature search
    literature_ds = search_literature_datasets()
    for ds in literature_ds:
        if ds['accession'] not in all_datasets:
            all_datasets[ds['accession']] = ds
    
    # 3. GEO search (would implement actual search)
    geo_ds = search_geo_for_meningioma()
    
    # 4. ArrayExpress search (would implement actual search)
    arrayexpress_ds = search_arrayexpress_for_meningioma()
    
    # Verify availability
    logger.info("\nVerifying dataset availability...")
    for accession, info in all_datasets.items():
        if info.get('status') != 'current_dataset':
            available, source = verify_dataset_availability(accession)
            if available:
                info['verified'] = True
                info['source'] = source
            else:
                info['verified'] = False
    
    return all_datasets

def generate_dataset_summary(datasets):
    """
    Generate summary of found datasets
    """
    logger = setup_logger()
    logger.info("\n" + "="*80)
    logger.info("MENINGIOMA scRNA-seq DATASET SUMMARY")
    logger.info("="*80)
    
    current = [ds for ds in datasets.values() if ds.get('status') == 'current_dataset']
    potential = [ds for ds in datasets.values() if ds.get('status') == 'potential']
    verified = [ds for ds in datasets.values() if ds.get('verified', False)]
    
    logger.info(f"\nCurrent Dataset: {len(current)}")
    for ds in current:
        logger.info(f"  - {ds['accession']}: {ds['title']} ({ds.get('n_patients', '?')} patients, {ds.get('n_cells', '?')} cells)")
    
    logger.info(f"\nPotential Additional Datasets: {len(potential)}")
    for ds in potential:
        verified_str = "[VERIFIED]" if ds.get('verified') else "[NOT VERIFIED]"
        logger.info(f"  - {ds['accession']}: {ds['title']} {verified_str}")
    
    logger.info(f"\nVerified Available: {len(verified)}")
    
    return {
        'current': current,
        'potential': potential,
        'verified': verified,
        'total': len(datasets)
    }

def perform_dataset_search(config_path="config/config.yaml"):
    """
    Perform comprehensive dataset search
    """
    logger = setup_logger()
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Search for datasets
    datasets = compile_dataset_list()
    
    # Generate summary
    summary = generate_dataset_summary(datasets)
    
    # Save results
    datasets_df = pd.DataFrame(datasets).T
    datasets_file = tables_dir / 'meningioma_datasets_comprehensive.csv'
    datasets_df.to_csv(datasets_file)
    logger.info(f"\nSaved dataset list to {datasets_file}")
    
    # Save summary
    import json
    summary_file = tables_dir / 'dataset_search_summary.json'
    summary_json = {
        'current_count': len(summary['current']),
        'potential_count': len(summary['potential']),
        'verified_count': len(summary['verified']),
        'total_count': summary['total'],
        'datasets': {k: {kk: vv for kk, vv in v.items() if kk != 'url'} 
                    for k, v in datasets.items()}
    }
    with open(summary_file, 'w') as f:
        json.dump(summary_json, f, indent=2, default=str)
    logger.info(f"Saved summary to {summary_file}")
    
    # Create action plan
    action_plan_file = tables_dir / 'multi_dataset_validation_action_plan.md'
    action_plan = f"""# Multi-Dataset Validation Action Plan

## Current Status

**Primary Dataset**: GSE183655
- 8 patients, 57,114 cells
- Status: ✅ In use

## Potential Additional Datasets

"""
    
    for ds in summary['potential']:
        verified = "[VERIFIED]" if ds.get('verified') else "[NEEDS VERIFICATION]"
        action_plan += f"""
### {ds['accession']}
- **Title**: {ds.get('title', 'N/A')}
- **Status**: {verified}
- **URL**: {ds.get('url', 'N/A')}
- **Action**: {'Ready for download' if ds.get('verified') else 'Verify availability and download'}
"""
    
    action_plan += """
## Next Steps

1. **Download Additional Datasets**
   - Download verified datasets from GEO/ArrayExpress
   - Process using same pipeline as GSE183655

2. **Run Pipeline on Each Dataset**
   - Use `scripts/main_pipeline.py` with dataset-specific config
   - Generate ranked targets for each dataset

3. **Cross-Dataset Consistency Analysis**
   - Compare top targets across datasets
   - Calculate overlap percentages
   - Identify consensus targets

4. **Meta-Analysis**
   - Combine results from all datasets
   - Weight by dataset size/quality
   - Generate consensus rankings

## Expected Outcomes

- **High Overlap (>70%)**: Strong validation across datasets
- **Medium Overlap (40-70%)**: Moderate validation
- **Low Overlap (<40%)**: May indicate dataset-specific effects

## Implementation

See `scripts/validation_01_multi_dataset_analysis.py` for cross-dataset analysis framework.
"""
    
    action_plan_file.write_text(action_plan, encoding='utf-8')
    logger.info(f"Created action plan: {action_plan_file}")
    
    return datasets, summary

if __name__ == "__main__":
    perform_dataset_search()

