"""
Module 14: Cell-Cell Communication Analysis
Identifies signaling pathways, ligand-receptor interactions, and cell type communication networks
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from scipy import stats
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import scanpy as sc
    SCANPY_AVAILABLE = True
except ImportError:
    SCANPY_AVAILABLE = False
    print("Warning: scanpy not available")

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


def load_ensembl_mapping(mapping_path=None):
    """
    Load Ensembl ID to gene symbol mapping
    
    Parameters
    ----------
    mapping_path : Path, optional
        Path to mapping file. If None, uses default location.
        
    Returns
    -------
    dict, dict
        Two dictionaries: ensembl_to_symbol, symbol_to_ensembl
    """
    if mapping_path is None:
        mapping_path = Path(__file__).parent.parent / 'data' / 'external' / 'ensembl_to_symbol_mapping.csv'
    
    ensembl_to_symbol = {}
    symbol_to_ensembl = {}
    
    if mapping_path.exists():
        try:
            mapping_df = pd.read_csv(mapping_path)
            ensembl_to_symbol = dict(zip(mapping_df['ensembl_id'], mapping_df['gene_symbol']))
            symbol_to_ensembl = dict(zip(mapping_df['gene_symbol'], mapping_df['ensembl_id']))
        except Exception as e:
            logger = setup_logger()
            logger.warning(f"Could not load Ensembl mapping: {e}")
    
    return ensembl_to_symbol, symbol_to_ensembl


# Ligand-receptor database (curated from literature + expanded)
LIGAND_RECEPTOR_DB = {
    # Growth factors
    'VEGFA': ['FLT1', 'KDR', 'NRP1', 'NRP2'],
    'PDGFA': ['PDGFRA', 'PDGFRB'],
    'PDGFB': ['PDGFRA', 'PDGFRB'],
    'FGF1': ['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4'],
    'FGF2': ['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4'],
    'EGF': ['EGFR', 'ERBB2', 'ERBB3', 'ERBB4'],
    'TGFB1': ['TGFBR1', 'TGFBR2', 'TGFBR3'],
    'TGFB2': ['TGFBR1', 'TGFBR2', 'TGFBR3'],
    'TGFB3': ['TGFBR1', 'TGFBR2', 'TGFBR3'],
    
    # Chemokines
    'CCL2': ['CCR2', 'CCR4'],
    'CCL3': ['CCR1', 'CCR5'],
    'CCL4': ['CCR5'],
    'CCL5': ['CCR1', 'CCR3', 'CCR5'],
    'CXCL8': ['CXCR1', 'CXCR2'],
    'CXCL10': ['CXCR3'],
    'CXCL12': ['CXCR4', 'CXCR7'],
    
    # Interleukins
    'IL1A': ['IL1R1', 'IL1R2'],
    'IL1B': ['IL1R1', 'IL1R2'],
    'IL6': ['IL6R', 'IL6ST'],
    'IL10': ['IL10RA', 'IL10RB'],
    'IL17A': ['IL17RA', 'IL17RC'],
    
    # TNF family
    'TNF': ['TNFRSF1A', 'TNFRSF1B'],
    'FASLG': ['FAS'],
    'TNFRSF11B': ['TNFRSF11B'],
    
    # Notch signaling
    'DLL1': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    'DLL4': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    'JAG1': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    'JAG2': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    
    # Wnt signaling
    'WNT1': ['FZD1', 'FZD2', 'FZD3', 'FZD4', 'FZD5', 'FZD6', 'FZD7', 'FZD8', 'FZD9', 'FZD10'],
    'WNT3A': ['FZD1', 'FZD2', 'FZD3', 'FZD4', 'FZD5', 'FZD6', 'FZD7', 'FZD8', 'FZD9', 'FZD10'],
    'WNT5A': ['FZD1', 'FZD2', 'FZD3', 'FZD4', 'FZD5', 'FZD6', 'FZD7', 'FZD8', 'FZD9', 'FZD10'],
    
    # Adhesion molecules
    'CDH1': ['CDH1', 'CTNNB1'],
    'CDH2': ['CDH2', 'CTNNB1'],
    'CDH5': ['CDH5', 'CTNNB1'],
    'ITGAV': ['ITGB1', 'ITGB3', 'ITGB5', 'ITGB6', 'ITGB8'],
    'ITGA4': ['ITGB1', 'ITGB7'],
    'ITGA5': ['ITGB1'],
    
    # Immune checkpoints
    'CD274': ['PDCD1'],
    'PDCD1LG2': ['PDCD1'],
    'CD80': ['CD28', 'CTLA4'],
    'CD86': ['CD28', 'CTLA4'],
    'HAVCR2': ['LGALS9'],
    'LGALS9': ['HAVCR2'],
    
    # Other important
    'CSF1': ['CSF1R'],
    'CSF2': ['CSF2RA', 'CSF2RB'],
    'KITLG': ['KIT'],
    'FLT3LG': ['FLT3'],
    'ANGPT1': ['TEK'],
    'ANGPT2': ['TEK'],
    'HGF': ['MET'],
    'NGF': ['NTRK1'],
    'BDNF': ['NTRK2'],
    'NTF3': ['NTRK3'],
    
    # Expanded: Additional receptors and ligands
    'CCR1': ['CCL3', 'CCL5', 'CCL7', 'CCL8', 'CCL14', 'CCL15', 'CCL16', 'CCL23'],
    'CCR2': ['CCL2', 'CCL7', 'CCL8', 'CCL13'],
    'CCR3': ['CCL5', 'CCL7', 'CCL8', 'CCL11', 'CCL13', 'CCL15', 'CCL24', 'CCL26', 'CCL28'],
    'CCR4': ['CCL2', 'CCL17', 'CCL22'],
    'CCR5': ['CCL3', 'CCL4', 'CCL5', 'CCL8', 'CCL11', 'CCL14', 'CCL16'],
    'CD28': ['CD80', 'CD86', 'CD48'],
    'CDH1': ['CDH1'],
    'CDH2': ['CDH2'],
    'CDH5': ['CDH5'],
    'CSF1R': ['CSF1'],
    'CSF2RA': ['CSF2'],
    'CSF2RB': ['CSF2'],
    'CTLA4': ['CD80', 'CD86'],
    'CXCR1': ['CXCL6', 'CXCL8'],
    'CXCR2': ['CXCL1', 'CXCL2', 'CXCL3', 'CXCL5', 'CXCL6', 'CXCL7', 'CXCL8'],
    'CXCR3': ['CXCL9', 'CXCL10', 'CXCL11'],
    'CXCR4': ['CXCL12'],
    'CXCR7': ['CXCL11', 'CXCL12'],
    'EGFR': ['EGF', 'TGFA', 'AREG', 'BTC', 'EPGN'],
    'ERBB2': ['EGF', 'NRG1', 'NRG2', 'NRG3', 'NRG4'],
    'ERBB3': ['NRG1', 'NRG2'],
    'ERBB4': ['NRG1', 'NRG2', 'NRG3', 'NRG4'],
    'FAS': ['FASLG'],
    'FGFR1': ['FGF1', 'FGF2', 'FGF3', 'FGF4', 'FGF5', 'FGF6', 'FGF7', 'FGF8', 'FGF9', 'FGF10'],
    'FGFR2': ['FGF1', 'FGF2', 'FGF3', 'FGF4', 'FGF5', 'FGF6', 'FGF7', 'FGF8', 'FGF9', 'FGF10'],
    'FGFR3': ['FGF1', 'FGF2', 'FGF3', 'FGF4', 'FGF9'],
    'FGFR4': ['FGF1', 'FGF2', 'FGF4', 'FGF6', 'FGF19', 'FGF21', 'FGF23'],
    'FLT1': ['VEGFA', 'VEGFB', 'PLGF'],
    'FLT3': ['FLT3LG'],
    'FLT4': ['VEGFC', 'VEGFD'],
    'FZD1': ['WNT1', 'WNT2', 'WNT3', 'WNT3A', 'WNT5A', 'WNT7A', 'WNT7B', 'WNT8A', 'WNT8B', 'WNT10A', 'WNT10B'],
    'FZD10': ['WNT1', 'WNT2', 'WNT3', 'WNT3A', 'WNT5A', 'WNT7A', 'WNT7B', 'WNT8A', 'WNT8B'],
    'FZD2': ['WNT1', 'WNT3', 'WNT3A', 'WNT5A', 'WNT7A', 'WNT7B', 'WNT11'],
    'FZD3': ['WNT2', 'WNT5A'],
    'FZD4': ['WNT1', 'WNT2', 'WNT3', 'WNT3A', 'WNT5A', 'WNT5B', 'WNT7A', 'WNT7B', 'WNT8A', 'WNT10B'],
    'FZD5': ['WNT2', 'WNT3', 'WNT5A', 'WNT7A', 'WNT7B', 'WNT10A'],
    'FZD6': ['WNT5A', 'WNT5B'],
    'FZD7': ['WNT2', 'WNT3', 'WNT3A', 'WNT5A', 'WNT7A', 'WNT7B', 'WNT8A', 'WNT10A', 'WNT11'],
    'FZD8': ['WNT1', 'WNT2', 'WNT3', 'WNT3A', 'WNT8A', 'WNT8B'],
    'FZD9': ['WNT2', 'WNT3', 'WNT3A'],
    'HAVCR2': ['LGALS9'],
    'IL10RA': ['IL10'],
    'IL10RB': ['IL10', 'IL22', 'IL26', 'IL28A', 'IL28B', 'IL29'],
    'IL17RA': ['IL17A', 'IL17F'],
    'IL17RC': ['IL17A', 'IL17F'],
    'IL1R1': ['IL1A', 'IL1B'],
    'IL1R2': ['IL1A', 'IL1B'],
    'IL6R': ['IL6'],
    'IL6ST': ['IL6', 'IL11', 'CNTF', 'CTF1', 'LIF', 'OSM'],
    'ITGB1': ['ITGA1', 'ITGA2', 'ITGA3', 'ITGA4', 'ITGA5', 'ITGA6', 'ITGA7', 'ITGA8', 'ITGA9', 'ITGAV', 'ITGA11'],
    'ITGB3': ['ITGAV', 'ITGA2B'],
    'ITGB5': ['ITGAV'],
    'ITGB6': ['ITGAV'],
    'ITGB7': ['ITGA4'],
    'ITGB8': ['ITGAV'],
    'KDR': ['VEGFA', 'VEGFB', 'VEGFC', 'VEGFD', 'PLGF'],
    'KIT': ['KITLG'],
    'LGALS9': ['HAVCR2'],
    'MET': ['HGF'],
    'NOTCH1': ['DLL1', 'DLL4', 'JAG1', 'JAG2'],
    'NOTCH2': ['DLL1', 'DLL4', 'JAG1', 'JAG2'],
    'NOTCH3': ['DLL1', 'DLL4', 'JAG1', 'JAG2'],
    'NOTCH4': ['DLL1', 'DLL4', 'JAG1', 'JAG2'],
    'NRP1': ['VEGFA', 'VEGFB', 'SEMA3A', 'SEMA3B', 'SEMA3C', 'SEMA3D', 'SEMA3E', 'SEMA3F', 'SEMA3G'],
    'NRP2': ['VEGFA', 'VEGFC', 'VEGFD', 'SEMA3C', 'SEMA3F', 'SEMA3G'],
    'NTRK1': ['NGF', 'BDNF', 'NTF3', 'NTF4'],
    'NTRK2': ['BDNF', 'NTF4', 'NTF3'],
    'NTRK3': ['NTF3'],
    'PDCD1': ['CD274', 'PDCD1LG2'],
    'PDGFRA': ['PDGFA', 'PDGFB', 'PDGFC', 'PDGFD'],
    'PDGFRB': ['PDGFB', 'PDGFD'],
    'TEK': ['ANGPT1', 'ANGPT2'],
    'TGFBR1': ['TGFB1', 'TGFB2', 'TGFB3', 'INHBA', 'INHBB', 'NODAL'],
    'TGFBR2': ['TGFB1', 'TGFB2', 'TGFB3'],
    'TGFBR3': ['TGFB1', 'TGFB2', 'TGFB3'],
    'TNFRSF1A': ['TNF'],
    'TNFRSF1B': ['TNF'],
    'EGF': ['EGFR', 'ERBB2'],
    'TGFA': ['EGFR'],
    'AREG': ['EGFR'],
    'BTC': ['EGFR'],
    'EPGN': ['EGFR'],
    'NRG1': ['ERBB2', 'ERBB3', 'ERBB4'],
    'NRG2': ['ERBB2', 'ERBB3', 'ERBB4'],
    'NRG3': ['ERBB2', 'ERBB4'],
    'NRG4': ['ERBB2', 'ERBB4'],
    'HGF': ['MET'],
    'PDGFA': ['PDGFRA'],
    'PDGFB': ['PDGFRA', 'PDGFRB'],
    'PDGFC': ['PDGFRA'],
    'PDGFD': ['PDGFRA', 'PDGFRB'],
    'KITLG': ['KIT'],
    'FLT3LG': ['FLT3'],
    'ANGPT1': ['TEK'],
    'ANGPT2': ['TEK'],
    'FGF1': ['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4'],
    'FGF2': ['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4'],
    'FGF3': ['FGFR1', 'FGFR2', 'FGFR3'],
    'FGF4': ['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4'],
    'FGF5': ['FGFR1', 'FGFR2'],
    'FGF6': ['FGFR1', 'FGFR2', 'FGFR4'],
    'FGF7': ['FGFR1', 'FGFR2'],
    'FGF8': ['FGFR1', 'FGFR2'],
    'FGF9': ['FGFR1', 'FGFR2', 'FGFR3'],
    'FGF10': ['FGFR1', 'FGFR2'],
    'FGF19': ['FGFR4'],
    'FGF21': ['FGFR4'],
    'FGF23': ['FGFR4'],
    'WNT1': ['FZD1', 'FZD2', 'FZD4', 'FZD8', 'FZD10'],
    'WNT2': ['FZD1', 'FZD3', 'FZD4', 'FZD5', 'FZD7', 'FZD8', 'FZD9', 'FZD10'],
    'WNT3': ['FZD1', 'FZD2', 'FZD4', 'FZD5', 'FZD7', 'FZD8', 'FZD9', 'FZD10'],
    'WNT3A': ['FZD1', 'FZD2', 'FZD4', 'FZD7', 'FZD8', 'FZD9', 'FZD10'],
    'WNT5A': ['FZD1', 'FZD2', 'FZD3', 'FZD4', 'FZD5', 'FZD6', 'FZD7', 'FZD10'],
    'WNT7A': ['FZD1', 'FZD2', 'FZD4', 'FZD5', 'FZD7', 'FZD10'],
    'WNT7B': ['FZD1', 'FZD2', 'FZD4', 'FZD5', 'FZD7', 'FZD10'],
    'WNT8A': ['FZD1', 'FZD4', 'FZD7', 'FZD8', 'FZD10'],
    'WNT8B': ['FZD1', 'FZD8', 'FZD10'],
    'WNT10A': ['FZD1', 'FZD5', 'FZD7'],
    'WNT10B': ['FZD1', 'FZD4'],
    'WNT11': ['FZD2', 'FZD7'],
    'WNT5B': ['FZD4', 'FZD6'],
    'VEGFA': ['KDR', 'FLT1', 'NRP1', 'NRP2'],
    'VEGFB': ['KDR', 'FLT1', 'NRP1'],
    'VEGFC': ['KDR', 'FLT4', 'NRP2'],
    'VEGFD': ['KDR', 'FLT4', 'NRP2'],
    'PLGF': ['KDR', 'FLT1'],
    'SEMA3A': ['NRP1'],
    'SEMA3B': ['NRP1'],
    'SEMA3C': ['NRP1', 'NRP2'],
    'SEMA3D': ['NRP1'],
    'SEMA3E': ['NRP1'],
    'SEMA3F': ['NRP1', 'NRP2'],
    'SEMA3G': ['NRP1', 'NRP2'],
    'TGFB1': ['TGFBR1', 'TGFBR2', 'TGFBR3'],
    'TGFB2': ['TGFBR1', 'TGFBR2', 'TGFBR3'],
    'TGFB3': ['TGFBR1', 'TGFBR2', 'TGFBR3'],
    'INHBA': ['TGFBR1'],
    'INHBB': ['TGFBR1'],
    'NODAL': ['TGFBR1'],
    'DLL1': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    'DLL4': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    'JAG1': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    'JAG2': ['NOTCH1', 'NOTCH2', 'NOTCH3', 'NOTCH4'],
    'CCL3': ['CCR1', 'CCR5'],
    'CCL5': ['CCR1', 'CCR3', 'CCR5'],
    'CCL7': ['CCR1', 'CCR2', 'CCR3'],
    'CCL8': ['CCR1', 'CCR2', 'CCR3', 'CCR5'],
    'CCL14': ['CCR1', 'CCR5'],
    'CCL15': ['CCR1', 'CCR3'],
    'CCL16': ['CCR1', 'CCR5'],
    'CCL23': ['CCR1'],
    'CCL2': ['CCR2', 'CCR4'],
    'CCL13': ['CCR2', 'CCR3'],
    'CCL11': ['CCR3', 'CCR5'],
    'CCL24': ['CCR3'],
    'CCL26': ['CCR3'],
    'CCL28': ['CCR3'],
    'CCL17': ['CCR4'],
    'CCL22': ['CCR4'],
    'CCL4': ['CCR5'],
    'CXCL6': ['CXCR1', 'CXCR2'],
    'CXCL8': ['CXCR1', 'CXCR2'],
    'CXCL1': ['CXCR2'],
    'CXCL2': ['CXCR2'],
    'CXCL3': ['CXCR2'],
    'CXCL5': ['CXCR2'],
    'CXCL7': ['CXCR2'],
    'CXCL9': ['CXCR3'],
    'CXCL10': ['CXCR3'],
    'CXCL11': ['CXCR3', 'CXCR7'],
    'CXCL12': ['CXCR4', 'CXCR7'],
    'IL1A': ['IL1R1', 'IL1R2'],
    'IL1B': ['IL1R1', 'IL1R2'],
    'IL6': ['IL6R', 'IL6ST'],
    'IL11': ['IL6ST'],
    'CNTF': ['IL6ST'],
    'CTF1': ['IL6ST'],
    'LIF': ['IL6ST'],
    'OSM': ['IL6ST'],
    'IL10': ['IL10RA', 'IL10RB'],
    'IL22': ['IL10RB'],
    'IL26': ['IL10RB'],
    'IL28A': ['IL10RB'],
    'IL28B': ['IL10RB'],
    'IL29': ['IL10RB'],
    'IL17A': ['IL17RA', 'IL17RC'],
    'IL17F': ['IL17RA', 'IL17RC'],
    'TNF': ['TNFRSF1A', 'TNFRSF1B'],
    'FASLG': ['FAS'],
    'ITGA1': ['ITGB1'],
    'ITGA2': ['ITGB1'],
    'ITGA3': ['ITGB1'],
    'ITGA4': ['ITGB1', 'ITGB7'],
    'ITGA5': ['ITGB1'],
    'ITGA6': ['ITGB1'],
    'ITGA7': ['ITGB1'],
    'ITGA8': ['ITGB1'],
    'ITGA9': ['ITGB1'],
    'ITGAV': ['ITGB1', 'ITGB3', 'ITGB5', 'ITGB6', 'ITGB8'],
    'ITGA11': ['ITGB1'],
    'ITGA2B': ['ITGB3'],
    'CD274': ['PDCD1'],
    'PDCD1LG2': ['PDCD1'],
    'CD80': ['CD28', 'CTLA4'],
    'CD86': ['CD28', 'CTLA4'],
    'CD48': ['CD28'],
    'CSF1': ['CSF1R'],
    'CSF2': ['CSF2RA', 'CSF2RB'],
    'NGF': ['NTRK1'],
    'BDNF': ['NTRK1', 'NTRK2'],
    'NTF3': ['NTRK1', 'NTRK2', 'NTRK3'],
    'NTF4': ['NTRK1', 'NTRK2'],
}



def get_expression_matrix(adata, gene_name, layer='log_norm', symbol_to_ensembl=None):
    """
    Get expression matrix for a gene
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    gene_name : str
        Gene symbol or Ensembl ID
    layer : str
        Expression layer to use
    symbol_to_ensembl : dict, optional
        Mapping from gene symbols to Ensembl IDs
        
    Returns
    -------
    np.ndarray
        Expression values per cell
    """
    # Try to find gene in var_names or var['gene_name']
    gene_idx = None
    
    # First, try direct match with var_names (likely Ensembl IDs)
    if gene_name in adata.var_names:
        gene_idx = adata.var_names.get_loc(gene_name)
    # If gene_name is a symbol, try to convert to Ensembl ID
    elif symbol_to_ensembl and gene_name in symbol_to_ensembl:
        ensembl_id = symbol_to_ensembl[gene_name]
        if ensembl_id in adata.var_names:
            gene_idx = adata.var_names.get_loc(ensembl_id)
    # Check if gene_name is in var['gene_name'] (exact match)
    elif 'gene_name' in adata.var.columns:
        matches = adata.var['gene_name'] == gene_name
        if matches.any():
            gene_idx = matches.idxmax()
    # Try case-insensitive match in gene_name
    elif 'gene_name' in adata.var.columns:
        matches = adata.var['gene_name'].str.upper() == gene_name.upper()
        if matches.any():
            gene_idx = matches.idxmax()
    
    if gene_idx is None:
        return np.zeros(adata.n_obs)
    
    # Get expression from layer or X
    if layer in adata.layers:
        expr = adata.layers[layer][:, gene_idx]
    else:
        expr = adata.X[:, gene_idx]
    
    # Convert sparse to dense if needed
    if hasattr(expr, 'toarray'):
        expr = expr.toarray().flatten()
    elif hasattr(expr, 'A'):
        expr = expr.A.flatten()
    
    return expr


def calculate_communication_strength(adata, ligand, receptor, cell_type_sender, 
                                     cell_type_receiver, layer='log_norm', cell_type_col=None,
                                     symbol_to_ensembl=None):
    """
    Calculate communication strength between cell types
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    ligand : str
        Ligand gene symbol
    receptor : str
        Receptor gene symbol
    cell_type_sender : str
        Sender cell type
    cell_type_receiver : str
        Receiver cell type
    layer : str
        Expression layer to use
    cell_type_col : str, optional
        Column name for cell type annotation
        
    Returns
    -------
    dict
        Communication metrics
    """
    # Get cell type masks
    if cell_type_col and cell_type_col in adata.obs.columns:
        sender_mask = adata.obs[cell_type_col] == cell_type_sender
        receiver_mask = adata.obs[cell_type_col] == cell_type_receiver
    elif cell_type_sender == 'All_cells' and cell_type_receiver == 'All_cells':
        # Autocrine signaling - same cells express both
        sender_mask = np.ones(adata.n_obs, dtype=bool)
        receiver_mask = np.ones(adata.n_obs, dtype=bool)
    else:
        # Fallback
        sender_mask = np.ones(adata.n_obs, dtype=bool)
        receiver_mask = np.ones(adata.n_obs, dtype=bool)
    
    # Get expression (with mapping support)
    ligand_expr = get_expression_matrix(adata, ligand, layer, symbol_to_ensembl)
    receptor_expr = get_expression_matrix(adata, receptor, layer, symbol_to_ensembl)
    
    # Calculate communication score
    sender_ligand = ligand_expr[sender_mask]
    receiver_receptor = receptor_expr[receiver_mask]
    
    if len(sender_ligand) == 0 or len(receiver_receptor) == 0:
        return {
            'ligand': ligand,
            'receptor': receptor,
            'sender': cell_type_sender,
            'receiver': cell_type_receiver,
            'communication_score': 0.0,
            'ligand_mean_sender': 0.0,
            'receptor_mean_receiver': 0.0,
            'ligand_pct_sender': 0.0,
            'receptor_pct_receiver': 0.0,
        }
    
    # Communication score = mean(ligand in sender) * mean(receptor in receiver)
    ligand_mean = np.mean(sender_ligand)
    receptor_mean = np.mean(receiver_receptor)
    communication_score = ligand_mean * receptor_mean
    
    # Percentage of cells expressing
    ligand_pct = np.mean(sender_ligand > 0) * 100
    receptor_pct = np.mean(receiver_receptor > 0) * 100
    
    return {
        'ligand': ligand,
        'receptor': receptor,
        'sender': cell_type_sender,
        'receiver': cell_type_receiver,
        'communication_score': communication_score,
        'ligand_mean_sender': ligand_mean,
        'receptor_mean_receiver': receptor_mean,
        'ligand_pct_sender': ligand_pct,
        'receptor_pct_receiver': receptor_pct,
    }


def analyze_cell_communication(adata, config, layer='log_norm', min_score=0.0, symbol_to_ensembl=None):
    """
    Analyze cell-cell communication
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    config : dict
        Configuration dictionary
    layer : str
        Expression layer to use
        
    Returns
    -------
    pd.DataFrame
        Communication analysis results
    """
    logger = setup_logger()
    logger.info("Analyzing cell-cell communication...")
    
    metadata_cfg = (config or {}).get('metadata', {})

    # Get cell types - try multiple column names and strategies
    cell_types = None
    cell_type_col = None
    
    # Strategy 1: Try cell type annotation columns
    candidate_cols = metadata_cfg.get('cell_type_columns', []) or []
    default_cols = ['cell_type_annotation', 'predicted_cell_type', 'cell_type', 'annotation', 'celltype']
    for col in default_cols:
        if col not in candidate_cols:
            candidate_cols.append(col)

    for col_name in candidate_cols:
        if col_name in adata.obs.columns:
            cell_types_raw = adata.obs[col_name].unique()
            cell_types = [ct for ct in cell_types_raw if pd.notna(ct) and str(ct).strip() != '' and str(ct).strip() != 'b']
            # Filter out single-character values that might be errors
            cell_types = [ct for ct in cell_types if len(str(ct).strip()) > 1]
            if len(cell_types) > 1:  # Need at least 2 cell types for communication
                cell_type_col = col_name
                logger.info(f"Using {col_name} for cell grouping")
                break
    
    # Strategy 2: Use sample_type (tumor vs normal)
    if cell_types is None or len(cell_types) < 2:
        sample_type_candidates = []
        if metadata_cfg.get('sample_type_column'):
            sample_type_candidates.append(metadata_cfg['sample_type_column'])
        sample_type_candidates.extend(['sample_type', 'SampleType'])

        for candidate in sample_type_candidates:
            if candidate in adata.obs.columns:
                cell_types_raw = adata.obs[candidate].unique()
                cell_types = [ct for ct in cell_types_raw if pd.notna(ct) and str(ct).strip() != '']
                if len(cell_types) > 1:
                    cell_type_col = candidate
                    logger.info(f"Using {candidate} for cell grouping: {cell_types}")
                    break

    # Strategy 3: Use patient_id (different patients as groups)
    if cell_types is None or len(cell_types) < 2:
        patient_col = metadata_cfg.get('patient_id_column') or 'patient_id'
        if patient_col in adata.obs.columns:
            cell_types_raw = adata.obs[patient_col].unique()
            cell_types = [ct for ct in cell_types_raw if pd.notna(ct) and str(ct).strip() != '']
            if len(cell_types) > 1:
                cell_type_col = patient_col
                logger.info(f"Using {patient_col} for cell grouping: {cell_types}")
    
    # Strategy 4: Use clustering if available
    if cell_types is None or len(cell_types) < 2:
        # Check for leiden or louvain clustering
        for col_name in ['leiden', 'louvain', 'cluster']:
            if col_name in adata.obs.columns:
                cell_types_raw = adata.obs[col_name].unique()
                cell_types = [ct for ct in cell_types_raw if pd.notna(ct) and str(ct).strip() != '']
                if len(cell_types) > 1:
                    cell_type_col = col_name
                    logger.info(f"Using {col_name} clustering for cell grouping: {len(cell_types)} clusters")
                    break
    
    # Last resort: analyze autocrine signaling (same cell type)
    if cell_types is None or len(cell_types) < 2:
        logger.warning("No suitable cell type column found with multiple groups.")
        logger.warning("Analyzing autocrine signaling (same cell type) only.")
        cell_types = ['All_cells']
        cell_type_col = None
    
    logger.info(f"Found {len(cell_types)} cell types/groups: {cell_types[:10]}{'...' if len(cell_types) > 10 else ''}")
    
    # Analyze all ligand-receptor pairs
    results = []
    
    for ligand, receptors in tqdm(LIGAND_RECEPTOR_DB.items(), desc="Analyzing LR pairs"):
        for receptor in receptors:
            # Analyze all cell type pairs
            for sender in cell_types:
                for receiver in cell_types:
                    comm_result = calculate_communication_strength(
                        adata, ligand, receptor, sender, receiver, layer, cell_type_col, symbol_to_ensembl
                    )
                    results.append(comm_result)
    
    results_df = pd.DataFrame(results)
    
    # Filter by minimum score (lower threshold to catch more interactions)
    # Also include interactions where at least one component is expressed
    results_df = results_df[
        (results_df['communication_score'] > min_score) |
        (results_df['ligand_mean_sender'] > 0) |
        (results_df['receptor_mean_receiver'] > 0)
    ]
    
    # Sort by communication score
    results_df = results_df.sort_values('communication_score', ascending=False)
    
    logger.info(f"Found {len(results_df)} communication interactions")
    
    # Log some statistics
    if len(results_df) > 0:
        logger.info(f"  - Top communication score: {results_df['communication_score'].max():.4f}")
        logger.info(f"  - Mean communication score: {results_df['communication_score'].mean():.4f}")
        logger.info(f"  - Interactions with score > 0.1: {(results_df['communication_score'] > 0.1).sum()}")
        logger.info(f"  - Interactions with score > 1.0: {(results_df['communication_score'] > 1.0).sum()}")
    else:
        logger.warning("No communication interactions found. This may indicate:")
        logger.warning("  1. Ligand/receptor genes not found in data")
        logger.warning("  2. Very low expression levels")
        logger.warning("  3. Gene name mismatches")
    
    return results_df


def identify_target_communication_context(targets_df, communication_df, adata=None, top_n=20, ensembl_to_symbol=None, symbol_to_ensembl=None):
    """
    Identify communication context for CAR-T targets
    
    Parameters
    ----------
    targets_df : pd.DataFrame
        Target genes dataframe (with Ensembl IDs in gene_name column)
    communication_df : pd.DataFrame
        Communication analysis results (with gene symbols in ligand/receptor columns)
    adata : ad.AnnData, optional
        AnnData object with gene symbols in var['gene_name']
    top_n : int
        Number of top targets to analyze
    ensembl_to_symbol : dict, optional
        Mapping from Ensembl IDs to gene symbols
    symbol_to_ensembl : dict, optional
        Mapping from gene symbols to Ensembl IDs
        
    Returns
    -------
    pd.DataFrame
        Targets with communication context
    """
    logger = setup_logger()
    logger.info("Identifying communication context for targets...")
    
    # Get gene symbols from AnnData if available (preferred method)
    if adata is not None and 'gene_name' in adata.var.columns:
        logger.info("Extracting gene symbols from AnnData...")
        adata_ensembl_to_symbol = {}
        for var_name in adata.var_names:
            gene_name = adata.var.loc[var_name, 'gene_name']
            if pd.notna(gene_name) and str(gene_name).strip():
                # Use gene_name from AnnData (usually gene symbol)
                adata_ensembl_to_symbol[var_name] = str(gene_name).strip()
        
        if adata_ensembl_to_symbol:
            logger.info(f"Extracted {len(adata_ensembl_to_symbol)} gene symbols from AnnData")
            # Update mapping with AnnData symbols (preferred)
            if ensembl_to_symbol is None:
                ensembl_to_symbol = adata_ensembl_to_symbol
            else:
                ensembl_to_symbol.update(adata_ensembl_to_symbol)
    
    # Load mapping from file if not available from AnnData
    if not ensembl_to_symbol or len([s for s in ensembl_to_symbol.values() if not s.startswith('ENSG')]) == 0:
        logger.info("Loading Ensembl ID to gene symbol mapping from file...")
        project_root = Path(__file__).parent.parent
        comprehensive_path = project_root / 'data' / 'external' / 'ensembl_to_symbol_mapping_comprehensive.csv'
        if comprehensive_path.exists():
            mapping_path = comprehensive_path
        else:
            mapping_path = project_root / 'data' / 'external' / 'ensembl_to_symbol_mapping.csv'
        
        ensembl_to_symbol_load, symbol_to_ensembl_load = load_ensembl_mapping(mapping_path)
        if ensembl_to_symbol is None:
            ensembl_to_symbol = ensembl_to_symbol_load
        elif ensembl_to_symbol_load:
            # Merge with existing mapping (file mapping as fallback)
            for k, v in ensembl_to_symbol_load.items():
                if k not in ensembl_to_symbol or ensembl_to_symbol[k].startswith('ENSG'):
                    ensembl_to_symbol[k] = v
        if symbol_to_ensembl is None:
            symbol_to_ensembl = symbol_to_ensembl_load
        
        if ensembl_to_symbol:
            mapped_count = sum(1 for s in ensembl_to_symbol.values() if not s.startswith('ENSG'))
            logger.info(f"Loaded mapping for {len(ensembl_to_symbol)} genes ({mapped_count} with symbols)")
        else:
            logger.warning("No Ensembl mapping found - communication context matching may fail")
    
    # Get top targets
    if 'final_ensemble_score' in targets_df.columns:
        top_targets = targets_df.nlargest(top_n, 'final_ensemble_score').copy()
        target_col = 'final_ensemble_score'
    elif 'combined_car_t_score' in targets_df.columns:
        top_targets = targets_df.nlargest(top_n, 'combined_car_t_score').copy()
        target_col = 'combined_car_t_score'
    else:
        top_targets = targets_df.head(top_n).copy()
        target_col = None
    
    # Get gene names (these are Ensembl IDs)
    if 'gene_name' in top_targets.columns:
        target_ensembl_ids = top_targets['gene_name'].tolist()
    elif 'gene_id' in top_targets.columns:
        target_ensembl_ids = top_targets['gene_id'].tolist()
    else:
        target_ensembl_ids = top_targets.index.tolist()
    
    # Convert Ensembl IDs to gene symbols
    target_symbols = {}
    for ensembl_id in target_ensembl_ids:
        symbol = None
        # Try direct mapping
        if ensembl_to_symbol and ensembl_id in ensembl_to_symbol:
            symbol = ensembl_to_symbol[ensembl_id]
        else:
            # Try without version suffix
            base_id = ensembl_id.split('.')[0] if '.' in ensembl_id else ensembl_id
            if ensembl_to_symbol and base_id in ensembl_to_symbol:
                symbol = ensembl_to_symbol[base_id]
        
        if symbol and not symbol.startswith('ENSG'):
            target_symbols[ensembl_id] = symbol
        else:
            # Keep Ensembl ID as fallback but log warning
            target_symbols[ensembl_id] = ensembl_id
            logger.debug(f"Could not map {ensembl_id} to gene symbol")
    
    mapped_with_symbols = sum(1 for s in target_symbols.values() if not s.startswith('ENSG'))
    logger.info(f"Mapping {len(target_ensembl_ids)} targets to gene symbols...")
    logger.info(f"Successfully mapped {mapped_with_symbols} targets to symbols")
    
    # Load pathway mapping as fallback
    try:
        from scripts.utils.pathway_mapping import GENE_TO_PATHWAYS
        pathway_mapping_available = True
    except ImportError:
        logger.warning("Pathway mapping not available - will only use LR database")
        GENE_TO_PATHWAYS = {}
        pathway_mapping_available = False
    
    # Find communication involving targets
    target_comm = []
    targets_with_lr_context = set()
    targets_with_pathway_only = []
    
    for ensembl_id, target_symbol in target_symbols.items():
        # Normalize symbol for matching (uppercase, strip)
        target_symbol_upper = target_symbol.upper().strip() if not target_symbol.startswith('ENSG') else None
        
        if target_symbol_upper:
            found_in_lr = False
            
            # Get pathway information for this target
            target_pathways = GENE_TO_PATHWAYS.get(target_symbol_upper, []) if pathway_mapping_available else []
            primary_pathway = target_pathways[0] if target_pathways else None
            
            # Check if target is a ligand
            ligand_comm = communication_df[communication_df['ligand'].str.upper().str.strip() == target_symbol_upper]
            if len(ligand_comm) > 0:
                found_in_lr = True
                targets_with_lr_context.add(ensembl_id)
                for _, row in ligand_comm.head(10).iterrows():  # Get more interactions per target
                    # Also check if receptor is in pathway mapping
                    receptor_pathways = GENE_TO_PATHWAYS.get(row['receptor'].upper().strip(), []) if pathway_mapping_available else []
                    pathway = primary_pathway or (receptor_pathways[0] if receptor_pathways else None)
                    
                    target_comm.append({
                        'target_ensembl_id': ensembl_id,
                        'target_symbol': target_symbol,
                        'role': 'ligand',
                        'partner_symbol': row['receptor'],
                        'partner_type': 'receptor',
                        'sender': row['sender'],
                        'receiver': row['receiver'],
                        'communication_score': row['communication_score'],
                        'ligand_mean_sender': row.get('ligand_mean_sender', 0.0),
                        'receptor_mean_receiver': row.get('receptor_mean_receiver', 0.0),
                        'ligand_pct_sender': row.get('ligand_pct_sender', 0.0),
                        'receptor_pct_receiver': row.get('receptor_pct_receiver', 0.0),
                        'signaling_pathway': pathway,
                    })
            
            # Check if target is a receptor
            receptor_comm = communication_df[communication_df['receptor'].str.upper().str.strip() == target_symbol_upper]
            if len(receptor_comm) > 0:
                found_in_lr = True
                targets_with_lr_context.add(ensembl_id)
                for _, row in receptor_comm.head(10).iterrows():  # Get more interactions per target
                    # Also check if ligand is in pathway mapping
                    ligand_pathways = GENE_TO_PATHWAYS.get(row['ligand'].upper().strip(), []) if pathway_mapping_available else []
                    pathway = primary_pathway or (ligand_pathways[0] if ligand_pathways else None)
                    
                    target_comm.append({
                        'target_ensembl_id': ensembl_id,
                        'target_symbol': target_symbol,
                        'role': 'receptor',
                        'partner_symbol': row['ligand'],
                        'partner_type': 'ligand',
                        'sender': row['sender'],
                        'receiver': row['receiver'],
                        'communication_score': row['communication_score'],
                        'ligand_mean_sender': row.get('ligand_mean_sender', 0.0),
                        'receptor_mean_receiver': row.get('receptor_mean_receiver', 0.0),
                        'ligand_pct_sender': row.get('ligand_pct_sender', 0.0),
                        'receptor_pct_receiver': row.get('receptor_pct_receiver', 0.0),
                        'signaling_pathway': pathway,
                    })
            
            # If not found in LR database, check pathway mapping
            if not found_in_lr:
                if pathway_mapping_available and target_symbol_upper in GENE_TO_PATHWAYS:
                    pathways = GENE_TO_PATHWAYS[target_symbol_upper]
                    for pathway in pathways:
                        targets_with_pathway_only.append({
                            'target_ensembl_id': ensembl_id,
                            'target_symbol': target_symbol,
                            'role': 'pathway_component',
                            'partner_symbol': None,
                            'partner_type': None,
                            'sender': 'All_cells',
                            'receiver': 'All_cells',
                            'communication_score': 0.0,  # No direct communication score
                            'ligand_mean_sender': 0.0,
                            'receptor_mean_receiver': 0.0,
                            'ligand_pct_sender': 0.0,
                            'receptor_pct_receiver': 0.0,
                            'signaling_pathway': pathway,
                        })
                        logger.info(f"Target {target_symbol} ({ensembl_id}) mapped to pathway: {pathway}")
                else:
                    # Even if not in pathway mapping, create an entry indicating it's a surface protein
                    # This helps document which targets were analyzed
                    logger.debug(f"Target {target_symbol} ({ensembl_id}) not found in LR database or pathway mapping")
                    # Don't add empty entries - only add if we have pathway info
    
    # Combine LR interactions and pathway associations
    if targets_with_pathway_only:
        target_comm.extend(targets_with_pathway_only)
        logger.info(f"Added pathway context for {len(set(t['target_ensembl_id'] for t in targets_with_pathway_only))} targets")
    
    target_comm_df = pd.DataFrame(target_comm)
    
    if len(target_comm_df) > 0:
        target_comm_df = target_comm_df.sort_values(['communication_score', 'signaling_pathway'], 
                                                     ascending=[False, True], na_position='last')
        unique_targets = target_comm_df['target_ensembl_id'].nunique()
        logger.info(f"Found communication context for {unique_targets} targets")
        logger.info(f"Total entries (LR interactions + pathway associations): {len(target_comm_df)}")
        
        # Log statistics
        if 'role' in target_comm_df.columns:
            ligands_count = (target_comm_df['role'] == 'ligand').sum()
            receptors_count = (target_comm_df['role'] == 'receptor').sum()
            pathway_count = (target_comm_df['role'] == 'pathway_component').sum()
            logger.info(f"  - Targets as ligands: {ligands_count} interactions")
            logger.info(f"  - Targets as receptors: {receptors_count} interactions")
            logger.info(f"  - Targets with pathway associations: {pathway_count}")
            if ligands_count > 0 or receptors_count > 0:
                lr_scores = target_comm_df[target_comm_df['communication_score'] > 0]['communication_score']
                if len(lr_scores) > 0:
                    logger.info(f"  - Top communication score: {lr_scores.max():.4f}")
    else:
        logger.warning("No communication context found for targets")
        logger.warning("This may indicate:")
        logger.warning("  1. Targets are not in the ligand-receptor database")
        logger.warning("  2. Gene symbol mapping failed")
        logger.warning("  3. Targets are not part of known signaling pathways")
        logger.warning("  4. Targets may be novel surface proteins without known signaling roles")
    
    return target_comm_df


def visualize_communication_network(communication_df, output_path, top_n=50):
    """
    Visualize cell-cell communication network
    
    Parameters
    ----------
    communication_df : pd.DataFrame
        Communication analysis results
    output_path : Path
        Output path for figure
    top_n : int
        Number of top interactions to visualize
    """
    logger = setup_logger()
    logger.info("Creating communication network visualization...")
    
    # Get top interactions
    top_comm = communication_df.nlargest(top_n, 'communication_score')
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: Communication heatmap (cell type pairs)
    if len(top_comm) > 0:
        comm_matrix = top_comm.pivot_table(
            index='sender',
            columns='receiver',
            values='communication_score',
            aggfunc='sum',
            fill_value=0
        )
        
        sns.heatmap(comm_matrix, ax=axes[0], cmap='viridis', cbar_kws={'label': 'Communication Score'})
        axes[0].set_title('Cell-Cell Communication Heatmap\n(Sender → Receiver)')
        axes[0].set_xlabel('Receiver Cell Type')
        axes[0].set_ylabel('Sender Cell Type')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].tick_params(axis='y', rotation=0)
    
    # Plot 2: Top ligand-receptor pairs
    if len(top_comm) > 0:
        lr_pairs = top_comm.groupby(['ligand', 'receptor'])['communication_score'].sum().reset_index()
        lr_pairs = lr_pairs.sort_values('communication_score', ascending=False).head(20)
        
        axes[1].barh(range(len(lr_pairs)), lr_pairs['communication_score'])
        axes[1].set_yticks(range(len(lr_pairs)))
        axes[1].set_yticklabels([f"{row['ligand']} → {row['receptor']}" 
                                 for _, row in lr_pairs.iterrows()])
        axes[1].set_xlabel('Total Communication Score')
        axes[1].set_title('Top 20 Ligand-Receptor Pairs')
        axes[1].invert_yaxis()
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved communication visualization to {output_path}")
    plt.close()


def run_cell_communication_analysis(config_path="config/config.yaml"):
    """
    Main function to run cell-cell communication analysis
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
        
    Returns
    -------
    pd.DataFrame
        Communication analysis results
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("MODULE 14: CELL-CELL COMMUNICATION ANALYSIS")
    logger.info("="*80)
    
    # Load config
    config = load_config(config_path)
    project_root = Path(config.get('project_root', Path(__file__).parent.parent))
    
    # Load data
    logger.info("Loading annotated data...")
    adata_path = project_root / 'data' / 'processed' / 'meningioma_scrnaseq_annotated.h5ad'
    adata = safe_read_h5ad(str(adata_path))
    
    logger.info(f"Loaded data: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # Determine expression layer (prefer positive, normalized data)
    preferred_layers = [
        config.get('analysis', {}).get('communication_layer'),
        'log_norm',
        'log1p_norm',
        'normalized',
        'counts'
    ]
    layer = None
    for candidate in preferred_layers:
        if candidate and candidate in adata.layers:
            layer = candidate
            logger.info(f"Using '{layer}' layer for communication analysis")
            break
    
    if layer is None and adata.raw is not None:
        # Promote raw counts to a layer for consistent access
        raw_layer_name = 'raw_counts'
        logger.info("No normalized layer found; using raw expression matrix")
        adata.layers[raw_layer_name] = adata.raw.X.copy()
        layer = raw_layer_name
    
    if layer is None:
        logger.warning("Falling back to adata.X for expression (may contain centered values)")
    
    # Load Ensembl ID mapping (try comprehensive first, then fallback)
    logger.info("Loading Ensembl ID to gene symbol mapping...")
    comprehensive_path = project_root / 'data' / 'external' / 'ensembl_to_symbol_mapping_comprehensive.csv'
    if comprehensive_path.exists():
        logger.info(f"Loading comprehensive mapping from {comprehensive_path}")
        ensembl_to_symbol, symbol_to_ensembl = load_ensembl_mapping(comprehensive_path)
    else:
        ensembl_to_symbol, symbol_to_ensembl = load_ensembl_mapping()
    
    if ensembl_to_symbol:
        logger.info(f"Loaded mapping for {len(ensembl_to_symbol)} genes")
    else:
        logger.warning("No Ensembl mapping found - gene matching may fail")
        logger.warning("Run create_comprehensive_ensembl_mapping.py to create mapping")
    
    # Analyze communication (lower threshold to find more interactions)
    communication_df = analyze_cell_communication(adata, config, layer=layer, min_score=0.0, symbol_to_ensembl=symbol_to_ensembl)
    
    # Load targets for context analysis
    targets_path = project_root / config['output']['tables_dir'] / 'final_ensemble_ranked_targets.csv'
    if targets_path.exists():
        targets_df = pd.read_csv(targets_path)
        # Pass the mapping and AnnData to the function
        target_comm_df = identify_target_communication_context(
            targets_df, 
            communication_df,
            adata=adata,  # Pass AnnData for gene symbol extraction
            top_n=config.get('communication', {}).get('top_n_targets', 20),
            ensembl_to_symbol=ensembl_to_symbol,
            symbol_to_ensembl=symbol_to_ensembl
        )
        
        # Save target communication context
        target_comm_path = project_root / config['output']['tables_dir'] / 'target_communication_context.csv'
        target_comm_df.to_csv(target_comm_path, index=False)
        logger.info(f"Saved target communication context to {target_comm_path}")
        
        if len(target_comm_df) > 0:
            logger.info(f"Found communication context for {target_comm_df['target_ensembl_id'].nunique()} targets")
            logger.info(f"Total interactions: {len(target_comm_df)}")
        else:
            logger.warning("No communication context found - targets may not be in ligand-receptor database")
    else:
        logger.warning(f"Targets file not found: {targets_path}")
        logger.warning("Trying ranked_car_t_targets.csv as fallback...")
        # Try fallback to ranked targets
        ranked_targets_path = project_root / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
        if ranked_targets_path.exists():
            targets_df = pd.read_csv(ranked_targets_path)
            target_comm_df = identify_target_communication_context(
                targets_df,
                communication_df,
                adata=adata,  # Pass AnnData for gene symbol extraction
                top_n=config.get('communication', {}).get('top_n_targets', 20),
                ensembl_to_symbol=ensembl_to_symbol,
                symbol_to_ensembl=symbol_to_ensembl
            )
            target_comm_path = project_root / config['output']['tables_dir'] / 'target_communication_context.csv'
            target_comm_df.to_csv(target_comm_path, index=False)
            logger.info(f"Saved target communication context to {target_comm_path}")
            
            if len(target_comm_df) > 0:
                logger.info(f"Found communication context for {target_comm_df['target_ensembl_id'].nunique()} targets")
                logger.info(f"Total interactions: {len(target_comm_df)}")
        else:
            logger.warning(f"Ranked targets file also not found: {ranked_targets_path}")
            target_comm_df = pd.DataFrame()
    
    # Save communication results
    comm_path = project_root / config['output']['tables_dir'] / 'cell_communication_results.csv'
    communication_df.to_csv(comm_path, index=False)
    logger.info(f"Saved communication results to {comm_path}")
    
    # Visualize
    vis_path = project_root / config['output']['figures_dir'] / 'cell_communication_network.png'
    visualize_communication_network(communication_df, vis_path)
    
    # Summary statistics
    logger.info("\n" + "="*80)
    logger.info("COMMUNICATION ANALYSIS SUMMARY")
    logger.info("="*80)
    logger.info(f"Total interactions analyzed: {len(communication_df)}")
    logger.info(f"Unique ligand-receptor pairs: {communication_df.groupby(['ligand', 'receptor']).ngroups}")
    logger.info(f"Cell type pairs: {communication_df.groupby(['sender', 'receiver']).ngroups}")
    logger.info(f"Top communication score: {communication_df['communication_score'].max():.2f}")
    
    if len(target_comm_df) > 0:
        logger.info(f"Targets with communication context: {target_comm_df['target'].nunique()}")
        logger.info(f"Top target communication: {target_comm_df['communication_score'].max():.2f}")
    
    return communication_df


if __name__ == "__main__":
    run_cell_communication_analysis()

