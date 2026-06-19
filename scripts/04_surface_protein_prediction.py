"""
Module 4: Surface Protein Prediction
Identifies transmembrane and surface-accessible proteins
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


def query_hpa_api(gene_name, config):
    """
    Query Human Protein Atlas API for subcellular location
    
    Parameters
    ----------
    gene_name : str
        Gene symbol
    config : dict
        Configuration dictionary
        
    Returns
    -------
    dict
        Location information
    """
    hpa_url = config['surface_protein']['hpa_api_url']
    
    try:
        response = requests.get(f"{hpa_url}/{gene_name}.json", timeout=10)
        if response.status_code == 200:
            data = response.json()
            
            # Extract subcellular location (note: correct spelling is 'subcellular_location')
            location = data.get('subcellular_location', None)
            if location is None:
                # Try alternative spelling (typo in some API responses)
                location = data.get('subcellualar_location', None)
            
            # Convert to string for storage
            location_str = str(location) if location is not None else None
            
            # Check if plasma membrane
            is_membrane = False
            if location:
                if isinstance(location, str):
                    is_membrane = 'Plasma membrane' in location
                elif isinstance(location, dict):
                    main_location = location.get('main_location', [])
                    if isinstance(main_location, list):
                        is_membrane = any('Plasma membrane' in str(loc) for loc in main_location)
                    elif isinstance(main_location, str):
                        is_membrane = 'Plasma membrane' in main_location
            
            return {
                'hpa_location': location_str,
                'hpa_transmembrane_score': 1.0 if is_membrane else 0.0
            }
    except Exception as e:
        pass
    
    return {'hpa_location': None, 'hpa_transmembrane_score': None}


def get_uniprot_sequences(gene_names):
    """
    Retrieve protein sequences from UniProt API (batch retrieval)
    
    Parameters
    ----------
    gene_names : list
        List of gene symbols
        
    Returns
    -------
    dict
        Dictionary mapping gene names to sequences
    """
    sequences = {}
    
    for gene in gene_names:
        url = f"https://rest.uniprot.org/uniprotkb/search?query={gene}+AND+organism_name:%22Homo+sapiens%22&format=json&size=1"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get('results') and len(data['results']) > 0:
                    seq = data['results'][0].get('sequence', {}).get('value')
                    if seq:
                        sequences[gene] = seq
            time.sleep(0.1)  # Rate limiting
        except Exception as e:
            continue
    
    return sequences


def get_uniprot_sequence(gene_name):
    """
    Retrieve protein sequence from UniProt (single gene)
    
    Parameters
    ----------
    gene_name : str
        Gene symbol
        
    Returns
    -------
    str or None
        Protein sequence
    """
    sequences = get_uniprot_sequences([gene_name])
    return sequences.get(gene_name, None)


def predict_transmembrane_domains(sequence):
    """
    Predict transmembrane domains using DeepTMHMM (via tmhmm.py)
    Falls back to simple heuristic if tmhmm not available
    
    Parameters
    ----------
    sequence : str
        Protein sequence
        
    Returns
    -------
    tuple
        (tm_count, topology_string)
    """
    if sequence is None or len(sequence) < 20:
        return (0, '')
    
    # Try to use tmhmm.py (DeepTMHMM) if available
    try:
        from tmhmm import TMHMM
        tmhmm_result = TMHMM.predict(sequence, version=2)
        
        # Count transmembrane domains
        tm_count = len([x for x in tmhmm_result if x == 'TMhelix'])
        topology = ''.join(tmhmm_result)
        
        return (tm_count, topology)
    except ImportError:
        # Fallback to simple heuristic if tmhmm not installed
        # (Logger will be set up by caller if needed)
        
        hydrophobic_aa = 'AILMFWYV'
        tm_count = 0
        window_size = 20
        threshold = 0.5
        topology_chars = []
        
        i = 0
        while i < len(sequence) - window_size:
            window = sequence[i:i+window_size]
            hydrophobic_ratio = sum(1 for aa in window if aa in hydrophobic_aa) / window_size
            
            if hydrophobic_ratio > threshold:
                tm_count += 1
                topology_chars.extend(['M'] * window_size)  # Mark as membrane
                i += window_size  # Skip ahead to avoid double counting
            else:
                topology_chars.append('O')  # Outside
                i += 1
        
        # Fill remaining positions
        while len(topology_chars) < len(sequence):
            topology_chars.append('O')
        
        topology = ''.join(topology_chars[:len(sequence)])
        return (min(tm_count, 7), topology)  # Cap at reasonable number
    except Exception as e:
        # If tmhmm fails, use fallback
        # (Logger will be set up by caller if needed)
        return (0, '')


def predict_surface_proteins(consistent_genes, config):
    """
    Predict surface-accessible proteins from gene list
    
    Parameters
    ----------
    consistent_genes : list
        List of consistently upregulated genes
    config : dict
        Configuration dictionary
        
    Returns
    -------
    pd.DataFrame
        DataFrame with surface protein predictions
    """
    logger = setup_logger()
    logger.info(f"Predicting surface proteins for {len(consistent_genes)} genes...")
    
    # Check for checkpoint file
    checkpoint_file = Path(config['project_root']) / config['output']['tables_dir'] / 'surface_proteins_checkpoint.csv'
    
    if checkpoint_file.exists():
        logger.info("Found checkpoint file, resuming from checkpoint...")
        surface_genes = pd.read_csv(checkpoint_file)
        # Find genes that still need processing
        remaining_genes = surface_genes[
            (surface_genes['hpa_location'].isna()) | 
            (surface_genes['hpa_transmembrane_score'].isna())
        ]['gene_name'].tolist()
        logger.info(f"Resuming: {len(remaining_genes)} genes remaining out of {len(surface_genes)}")
    else:
        surface_genes = pd.DataFrame({'gene_name': consistent_genes})
        surface_genes['hpa_location'] = None
        surface_genes['hpa_transmembrane_score'] = None
        surface_genes['tm_count'] = 0
        surface_genes['tm_topology'] = ''
        remaining_genes = consistent_genes
    
    # Query HPA API (with rate limiting and checkpointing)
    logger.info("Querying Human Protein Atlas API...")
    processed = 0
    for idx, row in tqdm(surface_genes.iterrows(), total=len(surface_genes), desc="HPA queries"):
        # Skip if already processed
        if pd.notna(row['hpa_location']) and pd.notna(row['hpa_transmembrane_score']):
            continue
            
        hpa_info = query_hpa_api(row['gene_name'], config)
        surface_genes.loc[idx, 'hpa_location'] = hpa_info['hpa_location']
        surface_genes.loc[idx, 'hpa_transmembrane_score'] = hpa_info['hpa_transmembrane_score']
        processed += 1
        
        # Save checkpoint every 50 genes
        if processed % 50 == 0:
            checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            surface_genes.to_csv(checkpoint_file, index=False)
        
        time.sleep(0.1)  # Rate limiting
    
    # Save final checkpoint after HPA queries
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    surface_genes.to_csv(checkpoint_file, index=False)
    
    # Get UniProt sequences and predict TM domains
    logger.info("Retrieving UniProt sequences...")
    # Get sequences for all genes that need processing
    genes_to_process = surface_genes[
        (surface_genes['tm_count'] == 0) | 
        (surface_genes['tm_topology'] == '') |
        (surface_genes['tm_topology'].isna())
    ]['gene_name'].tolist()
    
    logger.info(f"Fetching sequences for {len(genes_to_process)} genes...")
    sequences = get_uniprot_sequences(genes_to_process)
    logger.info(f"Retrieved {len(sequences)} sequences")
    
    # Predict TM domains
    logger.info("Predicting transmembrane domains...")
    processed = 0
    tm_predictions = {}
    
    for gene, seq in tqdm(sequences.items(), total=len(sequences), desc="TM prediction"):
        tm_count, topology = predict_transmembrane_domains(seq)
        tm_predictions[gene] = {
            'tm_count': tm_count,
            'topology': topology
        }
        processed += 1
        
        # Save checkpoint every 50 genes
        if processed % 50 == 0:
            # Update DataFrame with predictions so far
            for g, pred in tm_predictions.items():
                idx = surface_genes[surface_genes['gene_name'] == g].index
                if len(idx) > 0:
                    surface_genes.loc[idx[0], 'tm_count'] = pred['tm_count']
                    surface_genes.loc[idx[0], 'tm_topology'] = pred['topology']
            surface_genes.to_csv(checkpoint_file, index=False)
    
    # Update DataFrame with all predictions
    for gene, pred in tm_predictions.items():
        idx = surface_genes[surface_genes['gene_name'] == gene].index
        if len(idx) > 0:
            surface_genes.loc[idx[0], 'tm_count'] = pred['tm_count']
            surface_genes.loc[idx[0], 'tm_topology'] = pred['topology']
    
    # For genes without sequences, set to 0
    for idx, row in surface_genes.iterrows():
        if row['gene_name'] not in sequences and (row['tm_count'] == 0 or pd.isna(row['tm_count'])):
            surface_genes.loc[idx, 'tm_count'] = 0
            surface_genes.loc[idx, 'tm_topology'] = ''
    
    # Remove checkpoint file after completion
    if checkpoint_file.exists():
        checkpoint_file.unlink()
    
    # Filter for surface proteins
    # Criteria: At least 1 transmembrane domain OR contains "Plasma membrane" in HPA
    min_tm = config['surface_protein']['min_transmembrane_domains']
    surface_genes['is_surface'] = (
        ((surface_genes['tm_count'] >= min_tm) | 
         (surface_genes['hpa_transmembrane_score'] == 1.0)) &
        (surface_genes['gene_name'].notna())
    )
    
    surface_only = surface_genes[surface_genes['is_surface']].copy()
    
    logger.info(f"Surface proteins identified: {len(surface_only)}")
    logger.info(f"Transmembrane topology distribution:")
    logger.info(surface_only['tm_count'].value_counts().to_dict())
    
    return surface_only


def analyze_surface_proteins(config_path="config/config.yaml", consistent_genes_file=None):
    """
    Main surface protein prediction function
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    consistent_genes_file : str, optional
        Path to CSV file with consistent genes. If None, uses default path.
        
    Returns
    -------
    pd.DataFrame
        Surface protein predictions
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 4: SURFACE PROTEIN PREDICTION")
    logger.info("="*80)
    
    # Load consistent genes
    if consistent_genes_file is None:
        consistent_genes_file = Path(config['project_root']) / config['output']['tables_dir'] / 'consistent_upregulated_genes.csv'
    else:
        consistent_genes_file = Path(consistent_genes_file)
    
    if not consistent_genes_file.exists():
        raise FileNotFoundError(f"Consistent genes file not found: {consistent_genes_file}")
    
    consistent_genes_df = pd.read_csv(consistent_genes_file)
    consistent_genes = consistent_genes_df['gene_name'].tolist()
    
    # Predict surface proteins
    surface_proteins = predict_surface_proteins(consistent_genes, config)
    
    # Save results
    output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'surface_proteins.csv'
    surface_proteins.to_csv(output_path, index=False)
    logger.info(f"Saved surface proteins to {output_path}")
    
    return surface_proteins


if __name__ == "__main__":
    surface_proteins = analyze_surface_proteins()


