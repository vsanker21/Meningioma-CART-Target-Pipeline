"""
Module 12: Advanced Feature Engineering
Pathway activity scores, gene set enrichment, cell state scores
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

try:
    import gseapy as gp
    GSEAPY_AVAILABLE = True
except ImportError:
    GSEAPY_AVAILABLE = False
    print("Warning: gseapy not available. Install with: pip install gseapy")

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


def calculate_ssgsea_scores(adata, gene_sets, layer='log_norm'):
    """
    Calculate single-sample GSEA scores
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    gene_sets : dict
        Dictionary of gene sets (pathway name -> list of genes)
    layer : str
        Expression layer to use
        
    Returns
    -------
    pd.DataFrame
        ssGSEA scores per cell
    """
    logger = setup_logger()
    logger.info("Calculating single-sample GSEA scores...")
    
    # Get expression matrix
    if layer in adata.layers:
        expr = adata.layers[layer]
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    else:
        expr = adata.X
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    
    # Convert to DataFrame
    expr_df = pd.DataFrame(
        expr,
        index=adata.obs_names,
        columns=adata.var_names
    )
    
    ssgsea_scores = {}
    
    for pathway_name, genes in tqdm(gene_sets.items(), desc="ssGSEA"):
        # Filter to genes present in data
        genes_present = [g for g in genes if g in expr_df.columns]
        
        if len(genes_present) < 5:  # Need minimum genes
            continue
        
        # Calculate enrichment score for each cell
        scores = []
        for cell_idx in expr_df.index:
            cell_expr = expr_df.loc[cell_idx, genes_present]
            # Simple enrichment: mean expression of pathway genes
            # More sophisticated: actual GSEA algorithm
            score = cell_expr.mean()
            scores.append(score)
        
        ssgsea_scores[pathway_name] = scores
    
    ssgsea_df = pd.DataFrame(ssgsea_scores, index=expr_df.index)
    
    logger.info(f"Calculated ssGSEA scores for {len(ssgsea_scores)} pathways")
    
    return ssgsea_df


def calculate_pathway_activity_scores(adata, targets_df, layer='log_norm'):
    """
    Calculate pathway activity scores using PROGENy-like approach
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    targets_df : pd.DataFrame
        Target genes
    layer : str
        Expression layer
        
    Returns
    -------
    pd.DataFrame
        Pathway activity scores per target
    """
    logger = setup_logger()
    logger.info("Calculating pathway activity scores...")
    
    # Define key pathways relevant to CAR-T targets
    pathways = {
        'Immune_Response': ['CD3E', 'CD3D', 'CD8A', 'CD4', 'IFNG', 'TNF', 'IL2'],
        'Cell_Adhesion': ['CDH1', 'CDH2', 'ITGA1', 'ITGB1', 'VCAM1', 'ICAM1'],
        'Cell_Cycle': ['CCNB1', 'CCND1', 'CDK1', 'CDK2', 'PCNA', 'MKI67'],
        'Apoptosis': ['BAX', 'BCL2', 'CASP3', 'CASP8', 'TP53', 'FAS'],
        'Angiogenesis': ['VEGFA', 'VEGFB', 'FLT1', 'KDR', 'PECAM1', 'ANGPT1'],
        'EMT': ['SNAI1', 'SNAI2', 'TWIST1', 'VIM', 'FN1', 'CDH2'],
        'WNT_Signaling': ['CTNNB1', 'WNT1', 'WNT3A', 'FZD1', 'TCF7', 'LEF1'],
        'Notch_Signaling': ['NOTCH1', 'NOTCH2', 'DLL1', 'JAG1', 'HES1'],
        'Hedgehog_Signaling': ['SHH', 'PTCH1', 'SMO', 'GLI1', 'GLI2'],
        'TGF_Beta': ['TGFB1', 'TGFBR1', 'TGFBR2', 'SMAD2', 'SMAD3', 'SMAD4']
    }
    
    # Get expression
    if layer in adata.layers:
        expr = adata.layers[layer]
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    else:
        expr = adata.X
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    
    expr_df = pd.DataFrame(expr, index=adata.obs_names, columns=adata.var_names)
    
    # Calculate pathway activity for each target gene
    pathway_scores = {}
    
    for _, target_row in tqdm(targets_df.iterrows(), total=len(targets_df), desc="Pathway scores"):
        gene = target_row['gene_name']
        
        if gene not in expr_df.columns:
            pathway_scores[gene] = {pathway: 0.0 for pathway in pathways.keys()}
            continue
        
        gene_expr = expr_df[gene]
        
        # For each pathway, calculate correlation with pathway genes
        gene_pathway_scores = {}
        for pathway_name, pathway_genes in pathways.items():
            pathway_genes_present = [g for g in pathway_genes if g in expr_df.columns]
            
            if len(pathway_genes_present) < 3:
                gene_pathway_scores[pathway_name] = 0.0
                continue
            
            # Calculate mean correlation with pathway genes
            correlations = []
            for pathway_gene in pathway_genes_present:
                if pathway_gene != gene:
                    corr = np.corrcoef(gene_expr, expr_df[pathway_gene])[0, 1]
                    if not np.isnan(corr):
                        correlations.append(corr)
            
            if len(correlations) > 0:
                gene_pathway_scores[pathway_name] = np.mean(correlations)
            else:
                gene_pathway_scores[pathway_name] = 0.0
        
        pathway_scores[gene] = gene_pathway_scores
    
    pathway_df = pd.DataFrame(pathway_scores).T
    pathway_df.index.name = 'gene_name'
    
    logger.info(f"Calculated pathway activity for {len(pathway_df)} targets")
    
    return pathway_df


def calculate_cell_state_scores(adata, layer='log_norm'):
    """
    Calculate cell state scores (cell cycle, stress, differentiation)
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    layer : str
        Expression layer
        
    Returns
    -------
    pd.DataFrame
        Cell state scores
    """
    logger = setup_logger()
    logger.info("Calculating cell state scores...")
    
    # Cell cycle markers
    cell_cycle_genes = {
        'G1_S': ['MCM5', 'PCNA', 'TYMS', 'FEN1', 'MCM2', 'MCM4', 'RRM1', 'UNG', 'GINS2', 'MCM6', 'CDCA7', 'DTL', 'PRIM1', 'UHRF1', 'MLF1IP', 'HELLS', 'RFC2', 'RPA2', 'NASP', 'RAD51AP1', 'GMNN', 'WDR76', 'SLBP', 'CCNE2', 'UBR7', 'POLD3', 'MSH2', 'ATAD2', 'RAD51', 'RRM2', 'CDC45', 'CDC6', 'EXO1', 'TIPIN', 'DSCC1', 'BLM', 'CASP8AP2', 'USP1', 'CLSPN', 'POLA1', 'CHAF1B', 'MRPL36', 'FEN1', 'MCM2', 'MCM4', 'RRM1', 'UNG', 'GINS2', 'MCM6', 'CDCA7', 'DTL', 'PRIM1', 'UHRF1', 'MLF1IP', 'HELLS', 'RFC2', 'RPA2', 'NASP', 'RAD51AP1', 'GMNN', 'WDR76', 'SLBP', 'CCNE2', 'UBR7', 'POLD3', 'MSH2', 'ATAD2', 'RAD51', 'RRM2', 'CDC45', 'CDC6', 'EXO1', 'TIPIN', 'DSCC1', 'BLM', 'CASP8AP2', 'USP1', 'CLSPN', 'POLA1', 'CHAF1B', 'MRPL36'],
        'G2_M': ['HMGB2', 'CDK1', 'NUSAP1', 'UBE2C', 'BIRC5', 'TPX2', 'TOP2A', 'NDC80', 'CKS2', 'NUF2', 'CKS1B', 'MKI67', 'TMPO', 'CENPF', 'TACC3', 'FAM64A', 'SMC4', 'CCNB2', 'CKAP2L', 'CKAP2', 'AURKB', 'BUB1', 'KIF11', 'ANP32E', 'TUBB4B', 'GTSE1', 'KIF20B', 'HJURP', 'CDCA3', 'HN1', 'CDC20', 'TTK', 'CDC25C', 'KIF2C', 'RANGAP1', 'NCAPD2', 'DLGAP5', 'CDCA2', 'CDCA8', 'ECT2', 'KIF23', 'HMMR', 'AURKA', 'PSRC1', 'ANLN', 'LBR', 'CKAP5', 'CENPE', 'CTCF', 'NEK2', 'G2E3', 'GAS2L3', 'CBX5', 'CENPA']
    }
    
    # Stress response markers
    stress_genes = ['HSP90AA1', 'HSPA1A', 'HSPA1B', 'DNAJB1', 'HSPB1', 'HSPD1', 'HSPE1', 'HSPH1', 'HSPA5', 'HSPA8']
    
    # Differentiation markers (general)
    differentiation_genes = ['SOX2', 'NANOG', 'OCT4', 'KLF4', 'MYC', 'LIN28A']
    
    # Get expression
    if layer in adata.layers:
        expr = adata.layers[layer]
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    else:
        expr = adata.X
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    
    expr_df = pd.DataFrame(expr, index=adata.obs_names, columns=adata.var_names)
    
    # Calculate scores
    scores = {}
    
    # Cell cycle scores
    for phase, genes in cell_cycle_genes.items():
        genes_present = [g for g in genes if g in expr_df.columns]
        if len(genes_present) > 0:
            scores[f'cell_cycle_{phase}'] = expr_df[genes_present].mean(axis=1)
        else:
            scores[f'cell_cycle_{phase}'] = pd.Series(0, index=expr_df.index)
    
    # Stress score
    stress_genes_present = [g for g in stress_genes if g in expr_df.columns]
    if len(stress_genes_present) > 0:
        scores['stress_response'] = expr_df[stress_genes_present].mean(axis=1)
    else:
        scores['stress_response'] = pd.Series(0, index=expr_df.index)
    
    # Differentiation score
    diff_genes_present = [g for g in differentiation_genes if g in expr_df.columns]
    if len(diff_genes_present) > 0:
        scores['differentiation'] = expr_df[diff_genes_present].mean(axis=1)
    else:
        scores['differentiation'] = pd.Series(0, index=expr_df.index)
    
    scores_df = pd.DataFrame(scores, index=expr_df.index)
    
    logger.info(f"Calculated cell state scores for {len(scores_df)} cells")
    
    return scores_df


def calculate_protein_complex_scores(targets_df, adata):
    """
    Calculate protein complex membership scores
    
    Parameters
    ----------
    targets_df : pd.DataFrame
        Target genes
    adata : ad.AnnData
        Annotated data
        
    Returns
    -------
    pd.DataFrame
        Protein complex scores
    """
    logger = setup_logger()
    logger.info("Calculating protein complex scores...")
    
    # Define known protein complexes relevant to surface proteins
    complexes = {
        'Integrin_Complex': ['ITGA1', 'ITGA2', 'ITGA3', 'ITGB1', 'ITGB3', 'ITGB4'],
        'Cadherin_Complex': ['CDH1', 'CDH2', 'CDH5', 'CTNNB1', 'CTNNA1'],
        'Immunoglobulin_Superfamily': ['CD3E', 'CD3D', 'CD3G', 'CD4', 'CD8A', 'CD19', 'CD28'],
        'Receptor_Tyrosine_Kinase': ['EGFR', 'ERBB2', 'ERBB3', 'PDGFRA', 'PDGFRB', 'KIT', 'FLT1', 'KDR'],
        'G_Protein_Coupled_Receptor': ['ADRB1', 'ADRB2', 'GPR1', 'GPR2']
    }
    
    # Get expression
    if 'log_norm' in adata.layers:
        expr = adata.layers['log_norm']
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    else:
        expr = adata.X
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
    
    expr_df = pd.DataFrame(expr, index=adata.obs_names, columns=adata.var_names)
    
    complex_scores = {}
    
    for _, target_row in tqdm(targets_df.iterrows(), total=len(targets_df), desc="Complex scores"):
        gene = target_row['gene_name']
        
        gene_complex_scores = {}
        for complex_name, complex_genes in complexes.items():
            # Check if target gene is in complex
            if gene in complex_genes:
                gene_complex_scores[f'in_{complex_name}'] = 1.0
                
                # Calculate co-expression with other complex members
                other_members = [g for g in complex_genes if g != gene and g in expr_df.columns]
                if len(other_members) > 0:
                    if gene in expr_df.columns:
                        correlations = []
                        for member in other_members:
                            corr = np.corrcoef(expr_df[gene], expr_df[member])[0, 1]
                            if not np.isnan(corr):
                                correlations.append(corr)
                        gene_complex_scores[f'{complex_name}_coexpr'] = np.mean(correlations) if correlations else 0.0
                    else:
                        gene_complex_scores[f'{complex_name}_coexpr'] = 0.0
                else:
                    gene_complex_scores[f'{complex_name}_coexpr'] = 0.0
            else:
                gene_complex_scores[f'in_{complex_name}'] = 0.0
                gene_complex_scores[f'{complex_name}_coexpr'] = 0.0
        
        complex_scores[gene] = gene_complex_scores
    
    complex_df = pd.DataFrame(complex_scores).T
    complex_df.index.name = 'gene_name'
    
    logger.info(f"Calculated complex scores for {len(complex_df)} targets")
    
    return complex_df


def advanced_feature_engineering(config_path="config/config.yaml"):
    """
    Main function for advanced feature engineering
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 12: ADVANCED FEATURE ENGINEERING")
    logger.info("="*80)
    
    # Get project root
    project_root = config.get('project_root', Path(__file__).parent.parent)
    if isinstance(project_root, str):
        project_root = Path(project_root)
    
    # Load targets
    ranked_file = project_root / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    if not ranked_file.exists():
        raise FileNotFoundError(f"Ranked targets file not found: {ranked_file}")
    
    targets_df = pd.read_csv(ranked_file)
    logger.info(f"Loaded {len(targets_df)} targets")
    
    # Load annotated data
    adata_file = project_root / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    adata = safe_read_h5ad(adata_file)
    logger.info(f"Loaded annotated data: {adata.shape[0]} cells, {adata.shape[1]} genes")
    
    # Calculate pathway activity scores
    pathway_scores = calculate_pathway_activity_scores(adata, targets_df)
    
    # Calculate protein complex scores
    complex_scores = calculate_protein_complex_scores(targets_df, adata)
    
    # Calculate cell state scores (per cell, then aggregate)
    cell_state_scores = calculate_cell_state_scores(adata)
    
    # Aggregate cell state scores per target gene
    target_cell_states = {}
    for _, target_row in targets_df.iterrows():
        gene = target_row['gene_name']
        if gene in adata.var_names:
            # Get cells expressing this gene
            gene_expr = adata[:, gene].X
            if hasattr(gene_expr, 'toarray'):
                gene_expr = gene_expr.toarray().ravel()
            else:
                gene_expr = gene_expr.ravel()
            
            expressing_cells = gene_expr > 0
            if expressing_cells.sum() > 0:
                target_cell_states[gene] = {
                    'mean_cell_cycle_G1_S': cell_state_scores.loc[expressing_cells, 'cell_cycle_G1_S'].mean(),
                    'mean_cell_cycle_G2_M': cell_state_scores.loc[expressing_cells, 'cell_cycle_G2_M'].mean(),
                    'mean_stress_response': cell_state_scores.loc[expressing_cells, 'stress_response'].mean(),
                    'mean_differentiation': cell_state_scores.loc[expressing_cells, 'differentiation'].mean()
                }
            else:
                target_cell_states[gene] = {
                    'mean_cell_cycle_G1_S': 0.0,
                    'mean_cell_cycle_G2_M': 0.0,
                    'mean_stress_response': 0.0,
                    'mean_differentiation': 0.0
                }
        else:
            target_cell_states[gene] = {
                'mean_cell_cycle_G1_S': 0.0,
                'mean_cell_cycle_G2_M': 0.0,
                'mean_stress_response': 0.0,
                'mean_differentiation': 0.0
            }
    
    cell_state_df = pd.DataFrame(target_cell_states).T
    cell_state_df.index.name = 'gene_name'
    
    # Merge all features
    enhanced_targets = targets_df.merge(
        pathway_scores, left_on='gene_name', right_index=True, how='left'
    ).merge(
        complex_scores, left_on='gene_name', right_index=True, how='left'
    ).merge(
        cell_state_df, left_on='gene_name', right_index=True, how='left'
    )
    
    # Fill NaN with 0
    enhanced_targets = enhanced_targets.fillna(0)
    
    logger.info(f"Enhanced targets with {len(enhanced_targets.columns)} total features")
    logger.info(f"Added {len(enhanced_targets.columns) - len(targets_df.columns)} new features")
    
    # Save results
    output_file = project_root / config['output']['tables_dir'] / 'enhanced_targets_with_features.csv'
    enhanced_targets.to_csv(output_file, index=False)
    logger.info(f"Enhanced targets saved to {output_file}")
    
    # Display summary
    logger.info("\n=== FEATURE ENGINEERING SUMMARY ===")
    logger.info(f"Pathway features: {len([c for c in enhanced_targets.columns if any(p in c for p in ['Immune', 'Cell_', 'Angiogenesis', 'EMT', 'WNT', 'Notch', 'Hedgehog', 'TGF'])])}")
    logger.info(f"Complex features: {len([c for c in enhanced_targets.columns if 'Complex' in c or 'coexpr' in c])}")
    logger.info(f"Cell state features: {len([c for c in enhanced_targets.columns if 'cell_cycle' in c or 'stress' in c or 'differentiation' in c])}")
    
    return enhanced_targets


if __name__ == "__main__":
    results = advanced_feature_engineering()

