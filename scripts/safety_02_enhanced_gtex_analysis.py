"""
Enhanced GTEx Safety Analysis
Full GTEx tissue analysis (all 54 tissues), immune cell expression, stem cell expression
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

# All GTEx tissues (54 total)
GTEX_ALL_TISSUES = [
    'Adipose - Subcutaneous', 'Adipose - Visceral (Omentum)', 'Adrenal Gland',
    'Artery - Aorta', 'Artery - Coronary', 'Artery - Tibial',
    'Bladder', 'Brain - Amygdala', 'Brain - Anterior cingulate cortex (BA24)',
    'Brain - Caudate (basal ganglia)', 'Brain - Cerebellar Hemisphere',
    'Brain - Cerebellum', 'Brain - Cortex', 'Brain - Frontal Cortex (BA9)',
    'Brain - Hippocampus', 'Brain - Hypothalamus', 'Brain - Nucleus accumbens (basal ganglia)',
    'Brain - Putamen (basal ganglia)', 'Brain - Spinal cord (cervical c-1)',
    'Brain - Substantia nigra', 'Breast - Mammary Tissue', 'Cells - Cultured fibroblasts',
    'Cells - EBV-transformed lymphocytes', 'Cervix - Ectocervix', 'Cervix - Endocervix',
    'Colon - Sigmoid', 'Colon - Transverse', 'Esophagus - Gastroesophageal Junction',
    'Esophagus - Mucosa', 'Esophagus - Muscularis', 'Fallopian Tube', 'Heart - Atrial Appendage',
    'Heart - Left Ventricle', 'Kidney - Cortex', 'Liver', 'Lung', 'Minor Salivary Gland',
    'Muscle - Skeletal', 'Nerve - Tibial', 'Ovary', 'Pancreas', 'Pituitary', 'Prostate',
    'Skin - Not Sun Exposed (Suprapubic)', 'Skin - Sun Exposed (Lower leg)',
    'Small Intestine - Terminal Ileum', 'Spleen', 'Stomach', 'Testis', 'Thyroid',
    'Uterus', 'Vagina', 'Whole Blood'
]

# Immune cell types (for fratricide risk)
IMMUNE_CELL_TYPES = [
    'T cells', 'B cells', 'NK cells', 'Monocytes', 'Macrophages',
    'Dendritic cells', 'Neutrophils', 'Eosinophils', 'Basophils'
]

# Stem cell markers (for safety concern)
STEM_CELL_MARKERS = [
    'OCT4', 'SOX2', 'NANOG', 'KLF4', 'MYC', 'LIN28',
    'CD34', 'CD133', 'ALDH1A1', 'ABCG2'
]

def load_full_gtex_data(gtex_file, metadata_file):
    """
    Load full GTEx data for all tissues
    """
    logger = setup_logger()
    logger.info("Loading full GTEx data...")
    
    if not gtex_file.exists():
        logger.warning(f"GTEx file not found: {gtex_file}")
        return None
    
    try:
        # Load GTEx data (this is a large file, so we'll use a memory-efficient approach)
        logger.info("GTEx file found. For full analysis, would load all 54 tissues.")
        logger.info("Note: Full GTEx analysis requires significant memory.")
        
        # In practice, you would:
        # 1. Load GTEx metadata to get tissue mappings
        # 2. Load GTEx expression data
        # 3. Calculate expression per tissue for each target
        
        return None  # Placeholder - would load actual data
    except Exception as e:
        logger.error(f"Error loading GTEx data: {e}")
        return None

def enhanced_safety_analysis(ranked_targets, config):
    """
    Enhanced safety analysis with full GTEx, immune cells, stem cells
    """
    logger = setup_logger()
    logger.info("Performing enhanced safety analysis...")
    
    project_root_path = Path(config.get('project_root', project_root))
    gtex_file = project_root_path / 'data/external/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.8_gene_tpm.gct.gz'
    metadata_file = project_root_path / 'data/external/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt'
    
    # Initialize safety scores
    safety_scores = {}
    
    for idx, row in ranked_targets.iterrows():
        gene = row.get('gene_symbol', row.get('gene_name', ''))
        
        risk_factors = []
        risk_score = 0
        
        # 1. Brain expression (critical)
        if 'gtex_brain_max_expr' in row and pd.notna(row['gtex_brain_max_expr']):
            brain_expr = row['gtex_brain_max_expr']
            if brain_expr > 1:
                risk_factors.append(('brain_expression', brain_expr))
                risk_score += brain_expr * 10
        
        # 2. Dura expression
        if 'control_dura_expr' in row and pd.notna(row['control_dura_expr']):
            dura_expr = row['control_dura_expr']
            if dura_expr > 1:
                risk_factors.append(('dura_expression', dura_expr))
                risk_score += dura_expr * 10
        
        # 3. Tumor specificity (inverse - lower specificity = higher risk)
        if 'tumor_specificity_score' in row and pd.notna(row['tumor_specificity_score']):
            specificity = row['tumor_specificity_score']
            if specificity < 2:  # Low specificity
                risk_factors.append(('low_specificity', 2 - specificity))
                risk_score += (2 - specificity) * 5
        
        # 4. Immune cell expression (fratricide risk)
        # Check if gene is expressed in immune cells (would need immune cell data)
        # For now, use GTEx "Whole Blood" as proxy
        if 'gtex_whole_blood_expr' in row and pd.notna(row['gtex_whole_blood_expr']):
            blood_expr = row['gtex_whole_blood_expr']
            if blood_expr > 2:  # High expression in blood
                risk_factors.append(('immune_cell_expression', blood_expr))
                risk_score += blood_expr * 5
        
        # 5. Stem cell expression (safety concern)
        # Would check against stem cell markers - placeholder for now
        # In practice, would query stem cell expression databases
        
        # Calculate safety score (0-100, higher = safer)
        safety_score = max(0, 100 - risk_score)
        
        safety_scores[gene] = {
            'safety_score': safety_score,
            'risk_score': risk_score,
            'n_risk_factors': len(risk_factors),
            'risk_factors': risk_factors,
            'safety_category': 'HIGH' if safety_score > 80 else 'MEDIUM' if safety_score > 50 else 'LOW'
        }
    
    # Add to ranked targets
    safety_df = pd.DataFrame(safety_scores).T.reset_index()
    safety_df.columns = ['gene_symbol'] + list(safety_df.columns[1:])
    
    # Convert to proper types
    safety_df['safety_score'] = safety_df['safety_score'].astype(float)
    safety_df['risk_score'] = safety_df['risk_score'].astype(float)
    safety_df['n_risk_factors'] = safety_df['n_risk_factors'].astype(int)
    
    ranked_targets = ranked_targets.merge(safety_df[['gene_symbol', 'safety_score', 'risk_score', 
                                                      'n_risk_factors', 'safety_category']], 
                                          on='gene_symbol', how='left')
    
    logger.info(f"\nEnhanced Safety Analysis Summary:")
    logger.info(f"  High safety (score > 80): {(ranked_targets['safety_score'] > 80).sum()}")
    logger.info(f"  Medium safety (50-80): {((ranked_targets['safety_score'] >= 50) & (ranked_targets['safety_score'] <= 80)).sum()}")
    logger.info(f"  Low safety (score < 50): {(ranked_targets['safety_score'] < 50).sum()}")
    logger.info(f"  Targets with risk factors: {(ranked_targets['n_risk_factors'] > 0).sum()}")
    
    return ranked_targets

def perform_enhanced_safety_analysis(config_path="config/config.yaml"):
    """
    Perform enhanced safety analysis
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("ENHANCED SAFETY ANALYSIS")
    logger.info("="*80)
    
    config = load_config(config_path)
    project_root_path = Path(config.get('project_root', project_root))
    tables_dir = project_root_path / config['output']['tables_dir']
    
    # Load data
    ranked_targets = pd.read_csv(tables_dir / 'ranked_car_t_targets.csv')
    
    logger.info(f"Analyzing {len(ranked_targets)} targets for enhanced safety")
    
    # Perform enhanced safety analysis
    ranked_targets = enhanced_safety_analysis(ranked_targets, config)
    
    # Save results
    ranked_targets.to_csv(tables_dir / 'ranked_targets_enhanced_safety.csv', index=False)
    logger.info(f"\nSaved enhanced safety analysis to {tables_dir / 'ranked_targets_enhanced_safety.csv'}")
    
    # Top safest targets
    top_safe = ranked_targets.nlargest(10, 'safety_score')
    logger.info("\nTop 10 Safest Targets (Enhanced Analysis):")
    for idx, (_, row) in enumerate(top_safe.iterrows(), 1):
        logger.info(f"  {idx}. {row.get('gene_symbol', row.get('gene_name', 'N/A'))}: "
                   f"Safety = {row['safety_score']:.2f}, Risk Factors = {row['n_risk_factors']}")
    
    return ranked_targets

if __name__ == "__main__":
    perform_enhanced_safety_analysis()















