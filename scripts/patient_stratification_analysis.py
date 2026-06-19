"""
Patient Stratification Analysis
Analyzes target consistency across patients, grades, and subtypes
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

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


def analyze_patient_stratification(adata, ranked_targets, config):
    """
    Analyze target expression consistency across patients and subgroups
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated AnnData object
    ranked_targets : pd.DataFrame
        Ranked CAR-T targets
    config : dict
        Configuration dictionary
        
    Returns
    -------
    pd.DataFrame
        Targets with patient stratification metrics
    """
    logger = setup_logger()
    logger.info("="*80)
    logger.info("PATIENT STRATIFICATION ANALYSIS")
    logger.info("="*80)
    
    # Get patient metadata
    patient_col = config.get('metadata', {}).get('patient_id_column', 'patient_id')
    sample_type_col = config.get('metadata', {}).get('sample_type_column', 'sample_type')
    
    if patient_col not in adata.obs.columns:
        logger.warning(f"Patient ID column '{patient_col}' not found. Cannot perform patient stratification.")
        return ranked_targets
    
    # Identify tumor cells
    tumor_labels = set(
        label.lower() for label in config.get('metadata', {}).get('tumor_sample_labels', ['tumor', 'meningioma', 'bti'])
    )
    
    if sample_type_col in adata.obs.columns:
        tumor_mask = adata.obs[sample_type_col].astype(str).str.lower().isin(tumor_labels)
    else:
        logger.warning(f"Sample type column '{sample_type_col}' not found. Using all cells as tumor cells.")
        tumor_mask = pd.Series(True, index=adata.obs.index)
    
    # Check if we have tumor cells
    if tumor_mask.sum() == 0:
        logger.error("No tumor cells found for patient stratification analysis")
        return ranked_targets
    
    # Get var names (for gene matching)
    var_names_list = adata.var_names.tolist() if hasattr(adata, 'var_names') else []
    
    # Get top targets
    top_n = 50  # Analyze top 50 targets
    top_targets = ranked_targets.head(top_n)['gene_name'].tolist()
    
    # Filter to genes present in data (already have var_names_list from above)
    top_targets = [g for g in top_targets if g in var_names_list]
    
    if len(top_targets) == 0:
        logger.warning("No target genes found in data for patient stratification")
        return ranked_targets
    
    logger.info(f"Analyzing {len(top_targets)} targets across patients...")
    
    # Get patient IDs for tumor cells
    if patient_col in adata.obs.columns:
        patient_ids = adata.obs[patient_col].astype(str).unique()
    else:
        logger.error(f"Patient ID column '{patient_col}' not found in data")
        return ranked_targets
    
    logger.info(f"Found {len(patient_ids)} patients: {patient_ids}")
    
    # Calculate expression per patient
    patient_expression = {}
    patient_pct_expressed = {}
    
    for gene in tqdm(top_targets, desc="Calculating patient expression"):
        if gene not in var_names_list:
            continue
        
        var_idx = var_names_list.index(gene)
        
        # Get expression per patient using on-demand loading
        expr_by_patient = {}
        pct_by_patient = {}
        
        # Load expression for this gene on-demand if needed
        if '_filepath' in adata.uns:
                # Use h5py to read just this gene's expression
                import h5py
                filepath = adata.uns['_filepath']
                with h5py.File(filepath, 'r') as f:
                    if 'X' in f:
                        X_dataset = f['X']
                        
                        for patient_id in patient_ids:
                            patient_mask = tumor_mask & (adata.obs[patient_col].astype(str) == str(patient_id))
                            if not patient_mask.any():
                                expr_by_patient[patient_id] = 0.0
                                pct_by_patient[patient_id] = 0.0
                                continue
                            
                            patient_indices = np.where(patient_mask)[0]
                            if len(patient_indices) == 0:
                                expr_by_patient[patient_id] = 0.0
                                pct_by_patient[patient_id] = 0.0
                                continue
                            
                            # Read expression for this gene in these cells
                            try:
                                expr = np.asarray(X_dataset[np.array(patient_indices), var_idx], dtype=np.float32)
                                mean_expr = float(np.mean(expr))
                                pct_expr = float((expr > 0).sum() / len(expr) * 100)
                                
                                expr_by_patient[patient_id] = mean_expr
                                pct_by_patient[patient_id] = pct_expr
                            except Exception as exc:
                                logger.warning(f"Could not read expression for {gene} in patient {patient_id}: {exc}")
                                expr_by_patient[patient_id] = 0.0
                                pct_by_patient[patient_id] = 0.0
        else:
            # Fallback: should not reach here, but handle gracefully
            logger.warning("No filepath stored, cannot load expression data")
            for patient_id in patient_ids:
                expr_by_patient[patient_id] = 0.0
                pct_by_patient[patient_id] = 0.0
        
        patient_expression[gene] = expr_by_patient
        patient_pct_expressed[gene] = pct_by_patient
    
    # Calculate consistency metrics
    results_list = []
    
    for gene in top_targets:
        if gene not in patient_expression:
            continue
        
        expr_values = list(patient_expression[gene].values())
        pct_values = list(patient_pct_expressed[gene].values())
        
        # Consistency metrics
        mean_expr = np.mean(expr_values)
        std_expr = np.std(expr_values)
        cv_expr = std_expr / (mean_expr + 1e-6)  # Coefficient of variation
        
        mean_pct = np.mean(pct_values)
        std_pct = np.std(pct_values)
        
        # Number of patients expressing the target
        n_patients_expressing = sum(1 for v in expr_values if v > 0)
        pct_patients_expressing = n_patients_expressing / len(expr_values) * 100
        
        # Expression consistency (lower CV = more consistent)
        consistency_score = 100 * (1 - min(1, cv_expr))
        
        # Minimum and maximum expression across patients
        min_expr = np.min(expr_values)
        max_expr = np.max(expr_values)
        
        results_list.append({
            'gene_name': gene,
            'mean_expression_across_patients': mean_expr,
            'std_expression_across_patients': std_expr,
            'cv_expression': cv_expr,
            'consistency_score': consistency_score,
            'mean_pct_expressed': mean_pct,
            'std_pct_expressed': std_pct,
            'n_patients_expressing': n_patients_expressing,
            'pct_patients_expressing': pct_patients_expressing,
            'min_expression_across_patients': min_expr,
            'max_expression_across_patients': max_expr,
            **{f'patient_{pid}_expression': expr for pid, expr in patient_expression[gene].items()},
            **{f'patient_{pid}_pct_expressed': pct for pid, pct in patient_pct_expressed[gene].items()}
        })
    
    # Create results DataFrame
    stratification_results = pd.DataFrame(results_list)
    
    # Merge with ranked targets
    results = ranked_targets.copy()
    results = results.merge(stratification_results, on='gene_name', how='left')
    
    # Save results
    output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'patient_stratification_analysis.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info(f"Saved patient stratification analysis to {output_path}")
    
    # Create visualization
    try:
        logger.info("Creating patient stratification visualizations...")
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        # Plot 1: Expression heatmap across patients
        top_20 = stratification_results.head(20)
        patient_expr_cols = [col for col in stratification_results.columns if col.startswith('patient_') and col.endswith('_expression')]
        
        if patient_expr_cols and len(top_20) > 0:
            heatmap_data = top_20[['gene_name'] + patient_expr_cols].set_index('gene_name')
            heatmap_data.columns = [col.replace('patient_', 'P').replace('_expression', '') for col in heatmap_data.columns]
            
            sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='viridis',
                       cbar_kws={'label': 'Mean Expression'}, ax=axes[0, 0])
            axes[0, 0].set_title('Target Expression Across Patients (Top 20)', fontweight='bold', fontsize=12)
            axes[0, 0].set_xlabel('Patient ID', fontweight='bold')
            axes[0, 0].set_ylabel('Target Gene', fontweight='bold')
        
        # Plot 2: Consistency score distribution
        if 'consistency_score' in stratification_results.columns:
            axes[0, 1].hist(stratification_results['consistency_score'].dropna(), bins=30,
                          edgecolor='black', alpha=0.7, color='steelblue')
            if len(top_20) > 0:
                axes[0, 1].axvline(top_20['consistency_score'].mean(),
                                 color='red', linestyle='--', label=f'Top 20 mean: {top_20["consistency_score"].mean():.1f}')
            axes[0, 1].set_xlabel('Consistency Score', fontweight='bold')
            axes[0, 1].set_ylabel('Number of Targets', fontweight='bold')
            axes[0, 1].set_title('Distribution of Expression Consistency Scores', fontweight='bold')
            axes[0, 1].legend()
            axes[0, 1].grid(alpha=0.3)
        
        # Plot 3: Percent of patients expressing each target
        if 'pct_patients_expressing' in stratification_results.columns:
            top_20_sorted = stratification_results.nlargest(20, 'pct_patients_expressing')
            axes[1, 0].barh(range(len(top_20_sorted)), top_20_sorted['pct_patients_expressing'],
                          color='steelblue', edgecolor='black')
            axes[1, 0].set_yticks(range(len(top_20_sorted)))
            axes[1, 0].set_yticklabels(top_20_sorted['gene_name'], fontsize=9)
            axes[1, 0].set_xlabel('% of Patients Expressing Target', fontweight='bold')
            axes[1, 0].set_title('Target Expression Prevalence Across Patients', fontweight='bold')
            axes[1, 0].grid(axis='x', alpha=0.3)
        
        # Plot 4: Consistency vs Combined CAR-T Score
        if 'consistency_score' in results.columns and 'combined_car_t_score' in results.columns:
            axes[1, 1].scatter(results['consistency_score'], results['combined_car_t_score'],
                             s=50, alpha=0.5, label='All targets')
            if len(top_20) > 0:
                top_20_merged = results[results['gene_name'].isin(top_20['gene_name'])]
                axes[1, 1].scatter(top_20_merged['consistency_score'],
                                 top_20_merged['combined_car_t_score'],
                                 s=100, c='red', marker='*', label='Top 20', zorder=5)
            axes[1, 1].set_xlabel('Consistency Score', fontweight='bold')
            axes[1, 1].set_ylabel('Combined CAR-T Score', fontweight='bold')
            axes[1, 1].set_title('Expression Consistency vs CAR-T Score', fontweight='bold')
            axes[1, 1].legend()
            axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        figure_path = Path(config['project_root']) / config['output']['figures_dir'] / 'patient_stratification_analysis.png'
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved figure to {figure_path}")
    except Exception as e:
        logger.warning(f"Could not create visualization: {e}")
    
    logger.info(f"\nPatient Stratification Summary:")
    if 'consistency_score' in results.columns:
        logger.info(f"  Mean consistency score: {results['consistency_score'].mean():.2f}")
        logger.info(f"  Targets with >80% consistency: {(results['consistency_score'] > 80).sum()}")
    if 'pct_patients_expressing' in results.columns:
        logger.info(f"  Mean % patients expressing: {results['pct_patients_expressing'].mean():.1f}%")
        logger.info(f"  Targets expressed in all patients: {(results['pct_patients_expressing'] == 100).sum()}")
    
    return results


if __name__ == "__main__":
    config = load_config()
    logger = setup_logger()
    
    # Load annotated data
    annotated_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    if not annotated_file.exists():
        logger.error(f"Annotated data file not found: {annotated_file}")
        sys.exit(1)
    
    logger.info("Loading annotated data...")
    # Use h5py reader without loading X matrix to save memory
    from scripts.utils.h5ad_reader import read_h5ad_with_h5py
    metadata = read_h5ad_with_h5py(
        annotated_file,
        load_X=False,  # Don't load full expression matrix
        load_obs=True,
        load_var=True,
        load_obsm=False,
        load_uns=False,
        load_layers=False,
        load_raw=False,
    )
    # Create minimal AnnData for metadata access
    import scanpy as sc
    obs_df = metadata.get('obs') if metadata.get('obs') is not None else pd.DataFrame()
    var_df = metadata.get('var') if metadata.get('var') is not None else pd.DataFrame()
    obs_names = metadata.get('obs_names', [])
    var_names = metadata.get('var_names', [])
    
    # Create AnnData with proper shape
    adata = sc.AnnData(shape=(len(obs_names) if obs_names else 0, len(var_names) if var_names else 0))
    if not obs_df.empty:
        adata.obs = obs_df
    if not var_df.empty:
        adata.var = var_df
    if obs_names:
        adata.obs_names = obs_names
    if var_names:
        adata.var_names = var_names
    
    # For expression access, we'll load only needed genes on-the-fly
    # Store path for on-demand loading
    adata.uns['_filepath'] = str(annotated_file)
    
    # Load ranked targets
    ranked_file = Path(config['project_root']) / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    if not ranked_file.exists():
        logger.error(f"Ranked targets file not found: {ranked_file}")
        sys.exit(1)
    
    ranked_targets = pd.read_csv(ranked_file)
    
    # Perform patient stratification analysis
    results = analyze_patient_stratification(adata, ranked_targets, config)
    
    print(f"\nPatient stratification analysis complete. Results saved to:")
    print(f"  {Path(config['project_root']) / config['output']['tables_dir'] / 'patient_stratification_analysis.csv'}")

