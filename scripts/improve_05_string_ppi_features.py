"""
Add STRING PPI Network Features
Queries STRING database for protein-protein interaction network features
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
import time
from tqdm import tqdm
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

def get_string_id_from_gene_symbol(gene_symbol):
    """
    Get STRING ID from gene symbol
    STRING uses Ensembl protein IDs or gene symbols
    """
    # STRING API endpoint
    url = f"https://string-db.org/api/json/get_string_ids"
    params = {
        'identifiers': gene_symbol,
        'species': 9606,  # Human
        'limit': 1
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data and len(data) > 0:
            return data[0].get('stringId')
    except Exception as e:
        pass
    
    return None

def get_string_interactions(string_id, min_score=400):
    """
    Get protein-protein interactions from STRING
    min_score: minimum interaction score (0-1000)
    """
    url = f"https://string-db.org/api/json/network"
    params = {
        'identifiers': string_id,
        'species': 9606,
        'required_score': min_score,
        'limit': 1000
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data:
            return data
    except Exception as e:
        pass
    
    return []

def calculate_network_features(string_id, interactions):
    """
    Calculate network centrality features
    """
    if not interactions or len(interactions) == 0:
        return {
            'ppi_degree': 0,
            'ppi_avg_score': 0,
            'ppi_max_score': 0,
            'ppi_min_score': 0,
        }
    
    # Extract interaction scores
    scores = []
    for interaction in interactions:
        score = interaction.get('score', 0)
        scores.append(score)
    
    features = {
        'ppi_degree': len(interactions),
        'ppi_avg_score': np.mean(scores) if scores else 0,
        'ppi_max_score': np.max(scores) if scores else 0,
        'ppi_min_score': np.min(scores) if scores else 0,
    }
    
    return features

def add_string_ppi_features(ranked_targets, config):
    """
    Add STRING PPI network features to ranked targets
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("ADDING STRING PPI NETWORK FEATURES")
    logger.info("="*80)
    
    if 'gene_symbol' not in ranked_targets.columns:
        logger.error("gene_symbol column not found")
        return ranked_targets
    
    # Create cache file
    project_root_path = Path(config.get('project_root', project_root))
    string_cache_file = project_root_path / 'data' / 'external' / 'string_ppi_cache.csv'
    string_cache_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Load cache
    cache = {}
    if string_cache_file.exists():
        try:
            cache_df = pd.read_csv(string_cache_file)
            cache = dict(zip(cache_df['gene_symbol'], cache_df.to_dict('records')))
            logger.info(f"Loaded {len(cache)} cached STRING features")
        except:
            pass
    
    # Get unique gene symbols
    gene_symbols = ranked_targets['gene_symbol'].unique()
    logger.info(f"Processing {len(gene_symbols)} unique gene symbols")
    
    # Query STRING for each gene
    new_features = []
    failed = []
    
    for gene_symbol in tqdm(gene_symbols, desc="Querying STRING"):
        # Check cache
        if gene_symbol in cache:
            new_features.append(cache[gene_symbol])
            continue
        
        # Get STRING ID
        string_id = get_string_id_from_gene_symbol(gene_symbol)
        time.sleep(0.2)  # Rate limiting
        
        if not string_id:
            failed.append(gene_symbol)
            new_features.append({
                'gene_symbol': gene_symbol,
                'ppi_degree': 0,
                'ppi_avg_score': 0,
                'ppi_max_score': 0,
                'ppi_min_score': 0,
            })
            continue
        
        # Get interactions
        interactions = get_string_interactions(string_id)
        time.sleep(0.2)  # Rate limiting
        
        # Calculate features
        features = calculate_network_features(string_id, interactions)
        features['gene_symbol'] = gene_symbol
        features['string_id'] = string_id
        
        new_features.append(features)
        cache[gene_symbol] = features
    
    # Save cache
    if new_features:
        cache_df = pd.DataFrame(new_features)
        cache_df.to_csv(string_cache_file, index=False)
        logger.info(f"Saved STRING features cache: {string_cache_file}")
    
    if failed:
        logger.warning(f"Failed to get STRING data for {len(failed)} genes: {failed[:10]}")
    
    # Merge features
    features_df = pd.DataFrame(new_features)
    feature_cols = ['gene_symbol', 'ppi_degree', 'ppi_avg_score', 'ppi_max_score', 'ppi_min_score']
    available_cols = [col for col in feature_cols if col in features_df.columns]
    
    ranked_targets = ranked_targets.merge(
        features_df[available_cols],
        on='gene_symbol',
        how='left'
    )
    
    # Fill NaN
    for col in available_cols:
        if col != 'gene_symbol':
            ranked_targets[col] = ranked_targets[col].fillna(0)
    
    logger.info(f"Added STRING PPI features: {available_cols}")
    logger.info(f"  Mean PPI degree: {ranked_targets['ppi_degree'].mean():.1f}")
    logger.info(f"  Targets with interactions: {(ranked_targets['ppi_degree'] > 0).sum()}")
    
    return ranked_targets

if __name__ == "__main__":
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    ranked_file = project_root_path / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    
    if ranked_file.exists():
        ranked_targets = pd.read_csv(ranked_file)
        ranked_targets = add_string_ppi_features(ranked_targets, config)
        ranked_targets.to_csv(ranked_file, index=False)
        print("\n[OK] Updated ranked targets with STRING PPI features")
    else:
        print(f"Ranked targets file not found: {ranked_file}")















