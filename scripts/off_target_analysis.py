"""
Off-Target Expression Analysis using GTEx Data
Analyzes expression of CAR-T targets across all GTEx tissues to assess off-target toxicity risk
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import gzip
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad

# Import GTEx download function (avoiding numeric module name issue)
import importlib.util
gtex_module_path = Path(__file__).parent / '05_gtex_comparison.py'
spec = importlib.util.spec_from_file_location("gtex_comparison", gtex_module_path)
gtex_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gtex_module)
download_gtex_data = gtex_module.download_gtex_data


def load_all_gtex_tissues(gtex_file, metadata_file, logger):
    """
    Load GTEx expression data for ALL tissues (not just brain)
    
    Parameters
    ----------
    gtex_file : Path
        Path to GTEx expression GCT file
    metadata_file : Path
        Path to GTEx metadata file
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    tuple
        (all_tissues_expr_df, tissue_names) or (None, None) if loading fails
    """
    if gtex_file is None or not gtex_file.exists():
        return None, None
    
    try:
        logger.info("Loading GTEx expression data for all tissues...")
        
        # Load metadata to map samples to tissues
        metadata = pd.read_csv(metadata_file, sep='\t', low_memory=False)
        
        # Get all unique tissues
        all_tissues = metadata['SMTSD'].dropna().unique().tolist()
        logger.info(f"Found {len(all_tissues)} unique tissue types in GTEx")
        
        # Critical tissues for CAR-T safety assessment
        critical_tissues = {
            'Brain': ['Brain - '],
            'Heart': ['Heart - '],
            'Lung': ['Lung'],
            'Liver': ['Liver'],
            'Kidney': ['Kidney'],
            'Muscle': ['Muscle - '],
            'Pancreas': ['Pancreas'],
            'Spleen': ['Spleen'],
            'Stomach': ['Stomach'],
            'Small Intestine': ['Small Intestine'],
            'Colon': ['Colon'],
            'Esophagus': ['Esophagus'],
            'Skin': ['Skin - '],
            'Blood': ['Whole Blood'],
            'Adipose': ['Adipose Tissue'],
            'Artery': ['Artery - '],
            'Nerve': ['Nerve - ']
        }
        
        # Load GTEx expression data
        file_size_mb = gtex_file.stat().st_size / (1024 * 1024)
        
        if file_size_mb > 500:
            logger.info(f"Large GTEx file ({file_size_mb:.1f} MB), using memory-efficient loading...")
            
            with gzip.open(gtex_file, 'rt') as f:
                # Skip header lines
                version_line = f.readline().strip()
                dims_line = f.readline().strip()
                header = f.readline().strip().split('\t')
                
                # Sample columns start after Name and Description
                sample_cols = [col for col in header[2:] if col.strip()]
                
                # Map samples to tissues
                sample_to_tissue = {}
                for _, row in metadata.iterrows():
                    samp_id = row.get('SAMPID', '')
                    tissue = row.get('SMTSD', '')
                    if samp_id and tissue:
                        sample_to_tissue[samp_id] = tissue
                
                # Group samples by tissue
                tissue_samples = {}
                for tissue in all_tissues:
                    tissue_samples[tissue] = []
                    for samp_id, samp_tissue in sample_to_tissue.items():
                        if samp_tissue == tissue:
                            # Find matching column
                            for col in sample_cols:
                                if samp_id in col or col in samp_id:
                                    tissue_samples[tissue].append(col)
                                    break
                
                # Read gene expression data
                gene_ids = []
                expression_data = {}
                
                for line in tqdm(f, desc="Reading GTEx", total=None):
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        gene_id = parts[0].strip()
                        if gene_id:
                            gene_ids.append(gene_id)
                            
                            # Calculate mean expression per tissue
                            for tissue, cols in tissue_samples.items():
                                if not cols:
                                    continue
                                
                                expr_values = []
                                for col in cols:
                                    try:
                                        idx = sample_cols.index(col) + 2  # Skip Name, Description
                                        if idx < len(parts):
                                            expr_values.append(float(parts[idx]))
                                    except (ValueError, IndexError):
                                        continue
                                
                                if expr_values:
                                    if tissue not in expression_data:
                                        expression_data[tissue] = []
                                    expression_data[tissue].append(np.mean(expr_values))
                                else:
                                    if tissue not in expression_data:
                                        expression_data[tissue] = []
                                    expression_data[tissue].append(0.0)
                            
                            # Limit for memory efficiency
                            if len(gene_ids) >= 60000:
                                break
            
            # Create DataFrame
            all_tissues_expr_df = pd.DataFrame(expression_data, index=gene_ids[:len(list(expression_data.values())[0])])
            
        else:
            # Smaller file, use simpler approach
            logger.info("Using pandas to load GTEx file...")
            with gzip.open(gtex_file, 'rt') as f:
                for _ in range(3):
                    f.readline()
                
                gtex_expr = pd.read_csv(f, sep='\t', index_col=0, nrows=60000)
                if 'Description' in gtex_expr.columns:
                    gtex_expr = gtex_expr.drop('Description', axis=1)
                
                # Group by tissue
                sample_to_tissue = {}
                for _, row in metadata.iterrows():
                    samp_id = row.get('SAMPID', '')
                    tissue = row.get('SMTSD', '')
                    if samp_id and tissue:
                        sample_to_tissue[samp_id] = tissue
                
                # Aggregate by tissue
                tissue_expr = {}
                for tissue in all_tissues:
                    tissue_cols = []
                    for col in gtex_expr.columns:
                        for samp_id, samp_tissue in sample_to_tissue.items():
                            if samp_tissue == tissue and (samp_id in str(col) or str(col) in samp_id):
                                tissue_cols.append(col)
                                break
                    
                    if tissue_cols:
                        tissue_expr[tissue] = gtex_expr[tissue_cols].mean(axis=1)
                
                all_tissues_expr_df = pd.DataFrame(tissue_expr)
        
        logger.info(f"GTEx data loaded: {all_tissues_expr_df.shape[0]} genes, {all_tissues_expr_df.shape[1]} tissues")
        return all_tissues_expr_df, list(all_tissues_expr_df.columns)
        
    except Exception as e:
        logger.warning(f"Failed to load all GTEx tissues: {e}")
        return None, None


def analyze_off_target_expression(ranked_targets, config):
    """
    Analyze off-target expression of CAR-T targets across all GTEx tissues
    
    Parameters
    ----------
    ranked_targets : pd.DataFrame
        Ranked CAR-T targets with gene_name column
    config : dict
        Configuration dictionary
        
    Returns
    -------
    pd.DataFrame
        Targets with off-target expression analysis across all tissues
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("OFF-TARGET EXPRESSION ANALYSIS USING GTEx")
    logger.info("="*80)
    
    # Download GTEx data if needed
    gtex_file, metadata_file = download_gtex_data(config)
    
    if gtex_file is None or metadata_file is None:
        logger.error("GTEx data not available for off-target analysis")
        return ranked_targets
    
    # Load all GTEx tissues
    all_tissues_expr_df, tissue_names = load_all_gtex_tissues(gtex_file, metadata_file, logger)
    
    if all_tissues_expr_df is None:
        logger.error("Failed to load GTEx tissue data")
        return ranked_targets
    
    # Analyze expression for each target
    results = ranked_targets.copy()
    
    # Critical tissues for safety assessment
    critical_tissue_groups = {
        'brain_all': [t for t in tissue_names if 'Brain' in t],
        'heart': [t for t in tissue_names if 'Heart' in t],
        'lung': [t for t in tissue_names if 'Lung' in t],
        'liver': [t for t in tissue_names if 'Liver' in t],
        'kidney': [t for t in tissue_names if 'Kidney' in t],
        'pancreas': [t for t in tissue_names if 'Pancreas' in t],
        'muscle': [t for t in tissue_names if 'Muscle' in t],
        'blood': [t for t in tissue_names if 'Blood' in t or 'Whole Blood' in t],
    }
    
    def get_gtex_expr(gene_id, tissue_group):
        """Get expression for a gene in a tissue group"""
        try:
            if gene_id in all_tissues_expr_df.index:
                relevant_tissues = [t for t in tissue_group if t in all_tissues_expr_df.columns]
                if relevant_tissues:
                    expr_values = all_tissues_expr_df.loc[gene_id, relevant_tissues]
                    return float(expr_values.max()), float(expr_values.mean())
            else:
                # Try base ID
                gene_base = gene_id.split('.')[0]
                matching_ids = [idx for idx in all_tissues_expr_df.index if idx.startswith(gene_base)]
                if matching_ids:
                    relevant_tissues = [t for t in tissue_group if t in all_tissues_expr_df.columns]
                    if relevant_tissues:
                        expr_values = all_tissues_expr_df.loc[matching_ids[0], relevant_tissues]
                        return float(expr_values.max()), float(expr_values.mean())
            return 0.0, 0.0
        except Exception:
            return 0.0, 0.0
    
    # Calculate off-target expression for critical tissues
    logger.info("Calculating off-target expression across critical tissues...")
    
    for group_name, tissue_group in critical_tissue_groups.items():
        max_expr = []
        mean_expr = []
        
        for gene in tqdm(results['gene_name'], desc=f"Analyzing {group_name}"):
            max_val, mean_val = get_gtex_expr(gene, tissue_group)
            max_expr.append(max_val)
            mean_expr.append(mean_val)
        
        results[f'gtex_{group_name}_max_expr'] = max_expr
        results[f'gtex_{group_name}_mean_expr'] = mean_expr
    
    # Calculate overall max expression across all tissues
    logger.info("Calculating maximum expression across all tissues...")
    all_tissues_max = []
    all_tissues_mean = []
    
    for gene in tqdm(results['gene_name'], desc="Analyzing all tissues"):
        try:
            if gene in all_tissues_expr_df.index:
                max_val = float(all_tissues_expr_df.loc[gene].max())
                mean_val = float(all_tissues_expr_df.loc[gene].mean())
            else:
                gene_base = gene.split('.')[0]
                matching_ids = [idx for idx in all_tissues_expr_df.index if idx.startswith(gene_base)]
                if matching_ids:
                    max_val = float(all_tissues_expr_df.loc[matching_ids[0]].max())
                    mean_val = float(all_tissues_expr_df.loc[matching_ids[0]].mean())
                else:
                    max_val, mean_val = 0.0, 0.0
        except Exception:
            max_val, mean_val = 0.0, 0.0
        
        all_tissues_max.append(max_val)
        all_tissues_mean.append(mean_val)
    
    results['gtex_all_tissues_max_expr'] = all_tissues_max
    results['gtex_all_tissues_mean_expr'] = all_tissues_mean
    
    # Calculate safety score (lower expression in normal tissues = safer)
    # Safety score = 100 * (1 - min(1, max_normal_expr / tumor_expr))
    if 'meningioma_mean_expr' in results.columns:
        tumor_expr = results['meningioma_mean_expr'].values
        max_normal_expr = results['gtex_all_tissues_max_expr'].values
        
        safety_score = 100 * (1 - np.clip(max_normal_expr / (tumor_expr + 0.1), 0, 1))
        results['off_target_safety_score'] = safety_score
    else:
        results['off_target_safety_score'] = np.nan
    
    # Save results
    output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'off_target_expression_analysis.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"Saved off-target analysis to {output_path}")
    
    # Create visualization
    try:
        logger.info("Creating off-target expression visualization...")
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        # Plot 1: Heatmap of expression across critical tissues
        top_targets = results.head(20)
        tissue_cols = [col for col in results.columns if col.startswith('gtex_') and col.endswith('_max_expr') 
                      and col != 'gtex_all_tissues_max_expr']
        
        if tissue_cols and len(top_targets) > 0:
            heatmap_data = top_targets[['gene_name'] + tissue_cols].set_index('gene_name')
            heatmap_data.columns = [col.replace('gtex_', '').replace('_max_expr', '') for col in heatmap_data.columns]
            
            sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlOrRd', 
                       cbar_kws={'label': 'Max TPM'}, ax=axes[0, 0])
            axes[0, 0].set_title('Off-Target Expression: Top 20 Targets Across Critical Tissues', 
                               fontweight='bold', fontsize=12)
            axes[0, 0].set_xlabel('Tissue Type', fontweight='bold')
            axes[0, 0].set_ylabel('Target Gene', fontweight='bold')
        
        # Plot 2: Safety score distribution
        if 'off_target_safety_score' in results.columns:
            axes[0, 1].hist(results['off_target_safety_score'].dropna(), bins=30, 
                          edgecolor='black', alpha=0.7, color='steelblue')
            axes[0, 1].axvline(results['off_target_safety_score'].quantile(0.75), 
                             color='red', linestyle='--', label='75th percentile')
            axes[0, 1].set_xlabel('Off-Target Safety Score', fontweight='bold')
            axes[0, 1].set_ylabel('Number of Targets', fontweight='bold')
            axes[0, 1].set_title('Distribution of Off-Target Safety Scores', fontweight='bold')
            axes[0, 1].legend()
            axes[0, 1].grid(alpha=0.3)
        
        # Plot 3: Tumor vs Max Normal Expression
        if 'meningioma_mean_expr' in results.columns and 'gtex_all_tissues_max_expr' in results.columns:
            axes[1, 0].scatter(results['gtex_all_tissues_max_expr'], 
                             results['meningioma_mean_expr'],
                             s=50, alpha=0.5, label='All targets')
            if len(top_targets) > 0:
                axes[1, 0].scatter(top_targets['gtex_all_tissues_max_expr'],
                                 top_targets['meningioma_mean_expr'],
                                 s=100, c='red', marker='*', label='Top 20', zorder=5)
            axes[1, 0].plot([0, results['gtex_all_tissues_max_expr'].max()], 
                          [0, results['gtex_all_tissues_max_expr'].max()],
                          'r--', alpha=0.5, label='Equal expression line')
            axes[1, 0].set_xlabel('Max Normal Tissue Expression (TPM)', fontweight='bold')
            axes[1, 0].set_ylabel('Tumor Expression (TPM)', fontweight='bold')
            axes[1, 0].set_title('Tumor vs Normal Expression', fontweight='bold')
            axes[1, 0].legend()
            axes[1, 0].grid(alpha=0.3)
        
        # Plot 4: Safety score vs Combined CAR-T score
        if 'off_target_safety_score' in results.columns and 'combined_car_t_score' in results.columns:
            axes[1, 1].scatter(results['off_target_safety_score'],
                             results['combined_car_t_score'],
                             s=50, alpha=0.5)
            if len(top_targets) > 0:
                axes[1, 1].scatter(top_targets['off_target_safety_score'],
                                 top_targets['combined_car_t_score'],
                                 s=100, c='red', marker='*', zorder=5)
            axes[1, 1].set_xlabel('Off-Target Safety Score', fontweight='bold')
            axes[1, 1].set_ylabel('Combined CAR-T Score', fontweight='bold')
            axes[1, 1].set_title('Safety vs Efficacy Trade-off', fontweight='bold')
            axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        figure_path = Path(config['project_root']) / config['output']['figures_dir'] / 'off_target_expression_analysis.png'
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved figure to {figure_path}")
    except Exception as e:
        logger.warning(f"Could not create visualization: {e}")
    
    return results


if __name__ == "__main__":
    config = load_config()
    
    # Load ranked targets
    ranked_file = Path(config['project_root']) / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    if not ranked_file.exists():
        logger.error(f"Ranked targets file not found: {ranked_file}")
        sys.exit(1)
    
    ranked_targets = pd.read_csv(ranked_file)
    
    # Perform off-target analysis
    results = analyze_off_target_expression(ranked_targets, config)
    
    print(f"\nOff-target analysis complete. Results saved to:")
    print(f"  {Path(config['project_root']) / config['output']['tables_dir'] / 'off_target_expression_analysis.csv'}")

