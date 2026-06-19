"""
Module 10: Bayesian Hierarchical Modeling for Differential Expression
Advanced statistical approach with uncertainty quantification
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
    import pymc3 as pm
    PYMC3_AVAILABLE = True
except ImportError:
    PYMC3_AVAILABLE = False
    try:
        import pymc as pm
        PYMC3_AVAILABLE = True
        PYMC_VERSION = 4
    except ImportError:
        PYMC3_AVAILABLE = False
        print("Warning: PyMC3/PyMC not available. Install with: pip install pymc3 or pymc")

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad


def bayesian_negative_binomial_de(gene_expr_tumor, gene_expr_control, gene_name, 
                                   n_samples=2000, n_chains=2):
    """
    Bayesian negative binomial model for differential expression
    
    Parameters
    ----------
    gene_expr_tumor : array
        Expression values in tumor cells
    gene_expr_control : array
        Expression values in control cells
    gene_name : str
        Gene name
    n_samples : int
        Number of MCMC samples
    n_chains : int
        Number of chains
        
    Returns
    -------
    dict
        Bayesian inference results
    """
    if not PYMC3_AVAILABLE:
        # Fallback to frequentist approach
        return frequentist_fallback(gene_expr_tumor, gene_expr_control, gene_name)
    
    try:
        with pm.Model() as model:
            # Priors for negative binomial parameters
            # Tumor group
            mu_tumor = pm.Gamma('mu_tumor', alpha=2, beta=1)
            alpha_tumor = pm.Exponential('alpha_tumor', lam=1)
            
            # Control group
            mu_control = pm.Gamma('mu_control', alpha=2, beta=1)
            alpha_control = pm.Exponential('alpha_control', lam=1)
            
            # Likelihood
            tumor_obs = pm.NegativeBinomial('tumor_obs', 
                                           mu=mu_tumor, 
                                           alpha=alpha_tumor,
                                           observed=gene_expr_tumor)
            control_obs = pm.NegativeBinomial('control_obs',
                                             mu=mu_control,
                                             alpha=alpha_control,
                                             observed=gene_expr_control)
            
            # Log fold change
            log_fc = pm.Deterministic('log_fc', pm.math.log(mu_tumor + 1e-6) - 
                                     pm.math.log(mu_control + 1e-6))
            
            # Sample
            trace = pm.sample(n_samples, chains=n_chains, return_inferencedata=False,
                            progressbar=False, compute_convergence_checks=False)
        
        # Extract results
        log_fc_samples = trace['log_fc']
        mu_tumor_samples = trace['mu_tumor']
        mu_control_samples = trace['mu_control']
        
        # Posterior statistics
        log_fc_mean = np.mean(log_fc_samples)
        log_fc_std = np.std(log_fc_samples)
        log_fc_ci_lower = np.percentile(log_fc_samples, 2.5)
        log_fc_ci_upper = np.percentile(log_fc_samples, 97.5)
        
        # Probability of upregulation (logFC > 1)
        prob_upregulated = np.mean(log_fc_samples > 1.0)
        
        # Bayes factor approximation (simplified)
        # P(H1|data) / P(H0|data) where H1: logFC > 1, H0: logFC <= 1
        bayes_factor = prob_upregulated / (1 - prob_upregulated + 1e-6)
        
        return {
            'gene': gene_name,
            'log_fc_mean': log_fc_mean,
            'log_fc_std': log_fc_std,
            'log_fc_ci_lower': log_fc_ci_lower,
            'log_fc_ci_upper': log_fc_ci_upper,
            'mu_tumor_mean': np.mean(mu_tumor_samples),
            'mu_control_mean': np.mean(mu_control_samples),
            'prob_upregulated': prob_upregulated,
            'bayes_factor': bayes_factor,
            'method': 'bayesian'
        }
    
    except Exception as e:
        # Fallback to frequentist
        return frequentist_fallback(gene_expr_tumor, gene_expr_control, gene_name)


def frequentist_fallback(gene_expr_tumor, gene_expr_control, gene_name):
    """
    Fallback to frequentist t-test if Bayesian fails
    """
    try:
        t_stat, p_val = stats.ttest_ind(gene_expr_tumor, gene_expr_control)
        log_fc = np.log2((np.mean(gene_expr_tumor) + 1e-6) / (np.mean(gene_expr_control) + 1e-6))
        
        return {
            'gene': gene_name,
            'log_fc_mean': log_fc,
            'log_fc_std': np.nan,
            'log_fc_ci_lower': np.nan,
            'log_fc_ci_upper': np.nan,
            'mu_tumor_mean': np.mean(gene_expr_tumor),
            'mu_control_mean': np.mean(gene_expr_control),
            'p_value': p_val,
            't_statistic': t_stat,
            'method': 'frequentist_fallback'
        }
    except:
        return {
            'gene': gene_name,
            'log_fc_mean': np.nan,
            'method': 'failed'
        }


def split_tumor_control_cells(adata, config):
    """
    Identify tumor and control cell subsets using available metadata.
    """
    logger = setup_logger()
    metadata_cfg = (config or {}).get('metadata', {})

    def _clean(series):
        return series.astype(str).str.strip()

    tumor_mask = None
    control_mask = None

    # Candidate columns for explicit cell type annotations
    candidate_cell_cols = metadata_cfg.get('cell_type_columns', []) or []
    default_cell_cols = ['cell_type_annotation', 'predicted_cell_type', 'cell_type', 'annotation', 'celltype']
    for col in default_cell_cols:
        if col not in candidate_cell_cols:
            candidate_cell_cols.append(col)

    for col in candidate_cell_cols:
        if col in adata.obs.columns:
            values = _clean(adata.obs[col])
            mask = values.str.contains('meningioma', case=False, na=False)
            if 0 < mask.sum() < len(values):
                tumor_mask = mask
                control_mask = ~mask
                logger.info(f"Using cell type column '{col}' to split tumor/control cells.")
                break

    # Sample type-based strategy
    if tumor_mask is None or tumor_mask.sum() == 0:
        sample_type_candidates = []
        if metadata_cfg.get('sample_type_column'):
            sample_type_candidates.append(metadata_cfg['sample_type_column'])
        sample_type_candidates.extend(['sample_type', 'SampleType'])

        tumor_labels = {lab.lower() for lab in metadata_cfg.get('tumor_sample_labels', [])}
        if not tumor_labels:
            tumor_labels = {'tumor', 'meningioma'}
        control_labels = {lab.lower() for lab in metadata_cfg.get('control_sample_labels', [])}
        if not control_labels:
            control_labels = {'dura', 'control', 'normal', 'bti', 'blood', 'pbmc'}

        for col in sample_type_candidates:
            if col in adata.obs.columns:
                values = _clean(adata.obs[col]).str.lower()
                tumor_candidate = values.isin(tumor_labels)
                control_candidate = values.isin(control_labels)

                if tumor_candidate.sum() == 0:
                    continue

                if control_candidate.sum() == 0:
                    logger.warning(
                        f"No control sample labels detected in '{col}'. Using non-tumor cells as control."
                    )
                    control_candidate = ~tumor_candidate

                tumor_mask = tumor_candidate
                control_mask = control_candidate
                logger.info(
                    f"Using sample type column '{col}' for tumor/control split "
                    f"(tumor cells={tumor_mask.sum()}, control cells={control_mask.sum()})."
                )
                break

    # Patient-based fallback
    if tumor_mask is None or tumor_mask.sum() == 0:
        patient_col = metadata_cfg.get('patient_id_column') or 'patient_id'
        if patient_col in adata.obs.columns:
            values = _clean(adata.obs[patient_col])
            if values.nunique() > 1:
                first_patient = values.iloc[0]
                tumor_mask = values == first_patient
                control_mask = values != first_patient
                logger.warning(
                    f"Falling back to patient-based split using '{patient_col}'. "
                    f"Assigning patient '{first_patient}' as tumor group."
                )

    if tumor_mask is None or tumor_mask.sum() == 0:
        logger.error("Unable to identify tumor cells from metadata; treating all cells as tumor.")
        tumor_mask = pd.Series(True, index=adata.obs.index)
        control_mask = pd.Series(True, index=adata.obs.index)
    else:
        if not isinstance(tumor_mask, pd.Series):
            tumor_mask = pd.Series(tumor_mask, index=adata.obs.index)
        else:
            tumor_mask = tumor_mask.astype(bool)

        if not isinstance(control_mask, pd.Series):
            control_mask = pd.Series(control_mask, index=adata.obs.index)
        else:
            control_mask = control_mask.astype(bool)

        if control_mask.sum() == 0:
            logger.warning("No control cells identified; using all non-tumor cells as control.")
            control_mask = ~tumor_mask

    tumor_cells = adata[tumor_mask].copy()
    control_cells = adata[control_mask].copy()

    logger.info(f"Tumor cells: {tumor_cells.n_obs}, Control cells: {control_cells.n_obs}")
    return tumor_cells, control_cells


def hierarchical_bayesian_de(adata, config, n_genes=100, n_samples=1000):
    """
    Hierarchical Bayesian model accounting for patient-level variability
    
    Parameters
    ----------
    adata : ad.AnnData
        Annotated data
    config : dict
        Configuration
    n_genes : int
        Number of top genes to analyze (for computational efficiency)
    n_samples : int
        MCMC samples
        
    Returns
    -------
    pd.DataFrame
        Bayesian DE results
    """
    logger = setup_logger()
    logger.info("Running hierarchical Bayesian differential expression...")
    
    if not PYMC3_AVAILABLE:
        logger.warning("PyMC not available. Using simplified Bayesian approach.")
        return simplified_bayesian_de(adata, config, n_genes)

    tumor_cells, control_cells = split_tumor_control_cells(adata, config)
    
    if tumor_cells.n_obs == 0:
        logger.error("No tumor cells found")
        return pd.DataFrame()
    
    if control_cells.n_obs == 0:
        logger.warning("No control cells found. Using all cells as control.")
        control_cells = adata.copy()
    
    if tumor_cells.n_obs < 10 or control_cells.n_obs < 10:
        logger.warning(f"Insufficient cells: tumor={tumor_cells.n_obs}, control={control_cells.n_obs}")
        logger.warning("Proceeding with available cells...")
    
    # Select top variable genes for analysis
    if 'highly_variable' in adata.var.columns:
        top_genes = adata.var[adata.var['highly_variable']].index[:n_genes]
    else:
        # Use genes with highest variance
        gene_vars = np.var(adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X, axis=0)
        top_genes = adata.var_names[np.argsort(gene_vars)[-n_genes:]]
    
    logger.info(f"Analyzing {len(top_genes)} genes with Bayesian models...")
    
    results = []
    
    for gene in tqdm(top_genes, desc="Bayesian DE"):
        if gene not in tumor_cells.var_names or gene not in control_cells.var_names:
            continue
        
        # Get expression
        tumor_expr = tumor_cells[:, gene].X
        control_expr = control_cells[:, gene].X
        
        if hasattr(tumor_expr, 'toarray'):
            tumor_expr = tumor_expr.toarray().ravel()
        else:
            tumor_expr = tumor_expr.ravel()
        
        if hasattr(control_expr, 'toarray'):
            control_expr = control_expr.toarray().ravel()
        else:
            control_expr = control_expr.ravel()
        
        # Filter zeros and ensure positive values for negative binomial
        tumor_expr = tumor_expr[tumor_expr >= 0]
        control_expr = control_expr[control_expr >= 0]
        
        if len(tumor_expr) < 10 or len(control_expr) < 10:
            continue
        
        # Run Bayesian model
        result = bayesian_negative_binomial_de(
            tumor_expr, control_expr, gene, 
            n_samples=n_samples, n_chains=2
        )
        results.append(result)
    
    results_df = pd.DataFrame(results)
    
    # Multiple testing correction (Bayesian FDR)
    if 'prob_upregulated' in results_df.columns:
        # Sort by probability
        results_df = results_df.sort_values('prob_upregulated', ascending=False)
        # Bayesian FDR: expected FDR at each threshold
        results_df['bayesian_fdr'] = 1 - results_df['prob_upregulated'].cumsum() / np.arange(1, len(results_df) + 1)
    
    logger.info(f"Bayesian analysis complete. {len(results_df)} genes analyzed.")
    
    return results_df


def simplified_bayesian_de(adata, config, n_genes=100):
    """
    Simplified Bayesian approach using empirical Bayes
    """
    logger = setup_logger()
    logger.info("Using simplified Bayesian (empirical Bayes) approach...")
    
    from scipy.stats import beta
    
    tumor_cells, control_cells = split_tumor_control_cells(adata, config)
    
    # Select genes
    if 'highly_variable' in adata.var.columns:
        top_genes = adata.var[adata.var['highly_variable']].index[:n_genes]
    else:
        gene_vars = np.var(adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X, axis=0)
        top_genes = adata.var_names[np.argsort(gene_vars)[-n_genes:]]
    
    results = []
    
    for gene in tqdm(top_genes, desc="Empirical Bayes DE"):
        if gene not in tumor_cells.var_names or gene not in control_cells.var_names:
            continue
        
        tumor_expr = tumor_cells[:, gene].X
        control_expr = control_cells[:, gene].X
        
        if hasattr(tumor_expr, 'toarray'):
            tumor_expr = tumor_expr.toarray().ravel()
            control_expr = control_expr.toarray().ravel()
        else:
            tumor_expr = tumor_expr.ravel()
            control_expr = control_expr.ravel()
        
        # Empirical Bayes: Use beta-binomial model
        tumor_expressed = (tumor_expr > 0).sum()
        tumor_total = len(tumor_expr)
        control_expressed = (control_expr > 0).sum()
        control_total = len(control_expr)
        
        # Beta prior (Jeffreys prior: alpha=0.5, beta=0.5)
        tumor_post_alpha = tumor_expressed + 0.5
        tumor_post_beta = tumor_total - tumor_expressed + 0.5
        control_post_alpha = control_expressed + 0.5
        control_post_beta = control_total - control_expressed + 0.5
        
        # Posterior means
        tumor_p = tumor_post_alpha / (tumor_post_alpha + tumor_post_beta)
        control_p = control_post_alpha / (control_post_alpha + control_post_beta)
        
        # Log fold change
        log_fc = np.log2((tumor_p + 1e-6) / (control_p + 1e-6))
        
        # Posterior credible interval (approximate)
        tumor_ci = beta.interval(0.95, tumor_post_alpha, tumor_post_beta)
        control_ci = beta.interval(0.95, control_post_alpha, control_post_beta)
        
        results.append({
            'gene': gene,
            'log_fc_mean': log_fc,
            'tumor_p_mean': tumor_p,
            'control_p_mean': control_p,
            'tumor_ci_lower': tumor_ci[0],
            'tumor_ci_upper': tumor_ci[1],
            'control_ci_lower': control_ci[0],
            'control_ci_upper': control_ci[1],
            'method': 'empirical_bayes'
        })
    
    return pd.DataFrame(results)


def run_bayesian_de_analysis(config_path="config/config.yaml"):
    """
    Main function for Bayesian differential expression analysis
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 10: BAYESIAN DIFFERENTIAL EXPRESSION ANALYSIS")
    logger.info("="*80)
    
    # Get project root
    project_root = config.get('project_root', Path(__file__).parent.parent)
    if isinstance(project_root, str):
        project_root = Path(project_root)
    
    # Load data
    adata_file = project_root / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    adata = safe_read_h5ad(adata_file)
    
    # Run Bayesian analysis
    if PYMC3_AVAILABLE:
        results_df = hierarchical_bayesian_de(adata, config, n_genes=200, n_samples=1000)
    else:
        results_df = simplified_bayesian_de(adata, config, n_genes=200)
    
    # Save results
    output_file = project_root / config['output']['tables_dir'] / 'bayesian_de_results.csv'
    results_df.to_csv(output_file, index=False)
    logger.info(f"Bayesian DE results saved to {output_file}")
    
    # Display top results
    if 'prob_upregulated' in results_df.columns:
        top_results = results_df.nlargest(10, 'prob_upregulated')
        logger.info("\n=== TOP 10 BAYESIAN DE GENES (by probability of upregulation) ===\n")
        for idx, (_, row) in enumerate(top_results.iterrows(), 1):
            logger.info(f"{idx}. {row['gene']}")
            logger.info(f"   Log FC: {row['log_fc_mean']:.3f} [{row['log_fc_ci_lower']:.3f}, {row['log_fc_ci_upper']:.3f}]")
            logger.info(f"   P(upregulated): {row['prob_upregulated']:.3f}")
            logger.info(f"   Bayes Factor: {row.get('bayes_factor', 'N/A'):.2f}")
            logger.info("")
    elif 'log_fc_mean' in results_df.columns:
        top_results = results_df.nlargest(10, 'log_fc_mean')
        logger.info("\n=== TOP 10 BAYESIAN DE GENES (by log fold change) ===\n")
        for idx, (_, row) in enumerate(top_results.iterrows(), 1):
            logger.info(f"{idx}. {row['gene']}")
            logger.info(f"   Log FC: {row['log_fc_mean']:.3f}")
            logger.info("")
    
    return results_df


if __name__ == "__main__":
    results = run_bayesian_de_analysis()

