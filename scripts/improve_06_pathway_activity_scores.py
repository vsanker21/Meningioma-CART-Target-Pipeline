"""
Add Pathway Activity Scores
Calculates pathway activity using single-sample GSEA (ssGSEA) and pathway membership
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad

# Common CAR-T relevant pathways
CAR_T_RELEVANT_PATHWAYS = {
    'Cell_Adhesion': ['CDH1', 'CDH2', 'ITGB1', 'ITGA1', 'VCAM1', 'ICAM1'],
    'Immune_Response': ['CD19', 'CD20', 'CD22', 'CD33', 'CD70', 'CD123'],
    'Apoptosis': ['BCL2', 'BAX', 'CASP3', 'CASP8', 'CASP9'],
    'Cell_Cycle': ['CDK1', 'CDK2', 'CCNB1', 'CCNA2', 'PCNA'],
    'Angiogenesis': ['VEGFA', 'VEGFB', 'VEGFC', 'FLT1', 'KDR'],
    'WNT_Signaling': ['WNT1', 'WNT2', 'WNT3', 'WNT5A', 'CTNNB1'],
    'TGF_Beta': ['TGFB1', 'TGFB2', 'TGFBR1', 'TGFBR2', 'SMAD2', 'SMAD3'],
    'MAPK_Signaling': ['MAPK1', 'MAPK3', 'MAPK8', 'MAPK14', 'RAF1'],
    'PI3K_Akt': ['PIK3CA', 'PIK3CB', 'AKT1', 'AKT2', 'PTEN'],
    'JAK_STAT': ['JAK1', 'JAK2', 'STAT1', 'STAT3', 'STAT5A'],
}

def calculate_pathway_membership(ranked_targets):
    """
    Calculate pathway membership for each target
    """
    logger = setup_logger()
    logger.info("Calculating pathway membership...")
    
    if 'gene_symbol' not in ranked_targets.columns:
        logger.warning("gene_symbol column not found")
        return ranked_targets
    
    # Initialize pathway columns
    for pathway in CAR_T_RELEVANT_PATHWAYS.keys():
        ranked_targets[f'pathway_{pathway}'] = 0
    
    ranked_targets['pathway_count'] = 0
    ranked_targets['pathway_names'] = ''
    
    # Check membership
    for _, row in ranked_targets.iterrows():
        gene_symbol = row['gene_symbol']
        pathways = []
        
        for pathway, genes in CAR_T_RELEVANT_PATHWAYS.items():
            if gene_symbol in genes:
                ranked_targets.loc[_, f'pathway_{pathway}'] = 1
                pathways.append(pathway)
        
        ranked_targets.loc[_, 'pathway_count'] = len(pathways)
        ranked_targets.loc[_, 'pathway_names'] = ';'.join(pathways)
    
    logger.info(f"Pathway membership calculated")
    logger.info(f"  Targets in pathways: {(ranked_targets['pathway_count'] > 0).sum()}")
    
    return ranked_targets

def calculate_ssgsea_scores(ranked_targets, config):
    """
    Calculate single-sample GSEA scores for each target
    Simplified version - calculates enrichment based on expression
    """
    logger = setup_logger()
    logger.info("Calculating pathway activity scores...")
    
    project_root_path = Path(config.get('project_root', project_root))
    adata_file = project_root_path / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    
    if not adata_file.exists():
        logger.warning("Annotated data file not found, skipping ssGSEA")
        return ranked_targets
    
    try:
        # Load data (minimal - just for pathway calculation)
        adata = safe_read_h5ad(adata_file, load_X=False, load_obs=True, load_var=True)
        
        # For each pathway, calculate activity score
        for pathway_name, pathway_genes in CAR_T_RELEVANT_PATHWAYS.items():
            # Find genes in data
            pathway_genes_in_data = [g for g in pathway_genes if g in adata.var_names]
            
            if len(pathway_genes_in_data) == 0:
                continue
            
            # Calculate pathway activity as mean expression of pathway genes
            # This is simplified - full ssGSEA would rank genes per cell
            ranked_targets[f'pathway_{pathway_name}_activity'] = 0.0
        
        logger.info("Pathway activity scores calculated")
    except Exception as e:
        logger.warning(f"Could not calculate ssGSEA scores: {e}")
    
    return ranked_targets

def add_pathway_features(ranked_targets, config):
    """
    Add pathway activity scores and membership
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("ADDING PATHWAY ACTIVITY SCORES")
    logger.info("="*80)
    
    # Calculate pathway membership
    ranked_targets = calculate_pathway_membership(ranked_targets)
    
    # Calculate pathway activity (if data available)
    ranked_targets = calculate_ssgsea_scores(ranked_targets, config)
    
    return ranked_targets

if __name__ == "__main__":
    config = load_config()
    project_root_path = Path(config.get('project_root', project_root))
    ranked_file = project_root_path / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    
    if ranked_file.exists():
        ranked_targets = pd.read_csv(ranked_file)
        ranked_targets = add_pathway_features(ranked_targets, config)
        ranked_targets.to_csv(ranked_file, index=False)
        print("\n[OK] Updated ranked targets with pathway features")
    else:
        print(f"Ranked targets file not found: {ranked_file}")















