"""
Module 6: Multi-Factor Scoring and Ranking
Ranks CAR-T targets based on multiple criteria
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from scipy.stats import zscore, pearsonr
from tqdm import tqdm
import h5py
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
import seaborn as sns

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import read_h5ad_with_h5py
from scripts.utils.gene_symbol_mapper import filter_ribosomal_proteins, add_gene_symbols, get_display_name

try:
    import cupy as cp

    _GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # pragma: no cover - GPUs not always available in CI
    cp = None
    _GPU_AVAILABLE = False


def _build_gene_resolver(var_names, var_df, project_root_path):
    """
    Build helper mappings to resolve gene identifiers (symbols or Ensembl IDs)
    to the AnnData var_names.

    Parameters
    ----------
    var_names : Iterable[str]
        Names present in AnnData.var_names
    var_df : pd.DataFrame or None
        Gene metadata table (AnnData.var)
    project_root_path : Path
        Root of the project for locating mapping tables

    Returns
    -------
    dict
        Mapping from gene names (symbols or Ensembl IDs) to AnnData var_names
    """
    logger = setup_logger()

    # Map Ensembl IDs (with and without version) to var_names
    var_lookup = {}
    for var_name in var_names:
        if not isinstance(var_name, str):
            continue
        var_lookup[var_name] = var_name
        if "." in var_name:
            base_id = var_name.split(".")[0]
            var_lookup.setdefault(base_id, var_name)

    # Try to pull gene symbols directly from AnnData var
    symbol_to_var = {}
    for column in ("gene_symbol", "gene_symbols", "gene_name", "feature_name"):
        if var_df is not None and column in var_df.columns:
            symbols_series = var_df[column]
            for symbol, var_name in zip(symbols_series, var_names):
                if isinstance(symbol, str) and symbol.strip():
                    symbol_to_var.setdefault(symbol.upper(), var_name)
            if symbol_to_var:
                break

    # Optional external mapping table
    mapping_path = project_root_path / "data" / "external" / "ensembl_to_symbol_mapping.csv"
    symbol_to_ensembl = {}
    if mapping_path.exists():
        try:
            mapping_df = pd.read_csv(mapping_path)
            symbol_to_ensembl = dict(
                zip(
                    mapping_df["gene_symbol"].astype(str).str.upper(),
                    mapping_df["ensembl_id"].astype(str),
                )
            )
        except Exception as exc:
            logger.warning(f"Could not read Ensembl mapping at {mapping_path}: {exc}")

    def resolve_gene(gene):
        if not isinstance(gene, str):
            return None
        trimmed = gene.strip()
        if not trimmed:
            return None
        if trimmed.startswith("ENSG"):
            base = trimmed.split(".")[0]
            return var_lookup.get(trimmed) or var_lookup.get(base)
        upper = trimmed.upper()
        if upper in symbol_to_var:
            return symbol_to_var[upper]
        if upper in symbol_to_ensembl:
            ensembl_id = symbol_to_ensembl[upper]
            if isinstance(ensembl_id, str):
                base = ensembl_id.split(".")[0]
                return var_lookup.get(ensembl_id) or var_lookup.get(base)
        return None

    return resolve_gene


def score_car_t_targets(tumor_specific_df, config, annotated_data_path=None):
    """
    Score CAR-T targets based on multiple criteria
    
    Parameters
    ----------
    tumor_specific_df : pd.DataFrame
        Tumor-specific surface proteins
    config : dict
        Configuration dictionary
    annotated_data_path : str or Path, optional
        Path to annotated h5ad file. When provided, expression metrics are
        computed on-the-fly without loading the dense matrix into memory.
        
    Returns
    -------
    pd.DataFrame
        Ranked targets with scores
    """
    logger = setup_logger()
    logger.info("Scoring CAR-T targets...")
    
    # Check if DataFrame is empty
    if tumor_specific_df.empty:
        logger.warning("No tumor-specific proteins found. Returning empty DataFrame.")
        logger.warning("This may indicate:")
        logger.warning("  1. The tumor_specificity_threshold is too high")
        logger.warning("  2. No genes met the specificity criteria")
        logger.warning("  3. Gene matching failed in Module 5")
        # Return empty DataFrame with expected columns
        empty_df = pd.DataFrame(columns=tumor_specific_df.columns.tolist() + 
                               ['score_expr_magnitude', 'score_specificity', 'score_clonality', 
                                'score_immunogenicity', 'score_no_escape', 'total_score', 'rank'])
        return empty_df
    
    metadata = None
    obs_df = None
    var_df = None
    obs_names = None
    var_names = None
    var_names_list = []
    tumor_indices = None
    obs_index_lookup = {}

    if annotated_data_path is not None:
        metadata = read_h5ad_with_h5py(
            annotated_data_path,
            load_X=False,
            load_obs=True,
            load_var=True,
            load_obsm=False,
            load_uns=False,
            load_layers=False,
            load_raw=False,
        )
        obs_df = metadata.get('obs')
        var_df = metadata.get('var')
        obs_names = np.array(metadata.get('obs_names', []), dtype=str)
        var_names = np.array(metadata.get('var_names', []), dtype=str)
        var_names_list = var_names.tolist()

        if obs_names.size:
            obs_index_lookup = {name: idx for idx, name in enumerate(obs_names)}

        sample_type_col = config.get('metadata', {}).get('sample_type_column', 'sample_type')
        tumor_labels = set(
            label.lower()
            for label in config.get('metadata', {}).get('tumor_sample_labels', ['tumor', 'bti'])
        )

        if obs_df is not None and sample_type_col in obs_df.columns:
            sample_series = obs_df[sample_type_col].astype(str).str.lower()
            tumor_mask = sample_series.isin(tumor_labels)
            if tumor_mask.sum() == 0:
                logger.warning(
                    "No cells matched tumor labels %s; defaulting to all cells.",
                    sorted(tumor_labels),
                )
                tumor_mask = pd.Series(True, index=obs_df.index)
        else:
            logger.warning("sample_type column not found. Using all cells as tumor cells.")
            tumor_mask = pd.Series(True, index=obs_df.index if obs_df is not None else range(len(obs_names)))

        tumor_indices = np.where(tumor_mask.to_numpy(dtype=bool))[0]
        if tumor_indices.size == 0:
            logger.warning("Tumor mask produced zero cells; falling back to all cells.")
            tumor_indices = np.arange(len(obs_names))
        else:
            tumor_indices = np.sort(tumor_indices.astype(int))

    scores_df = tumor_specific_df.copy()
    weights = config['scoring']['weights']
    project_root_cfg = Path(config.get('project_root', project_root))
    results_tables_dir = project_root_cfg / config['output']['tables_dir']

    resolve_gene = _build_gene_resolver(var_names_list if 'var_names_list' in locals() else [], var_df, project_root_cfg)
    gene_to_var_name = {}
    unresolved_genes = []
    for gene in scores_df['gene_name']:
        resolved = resolve_gene(gene)
        gene_to_var_name[gene] = resolved
        if resolved is None:
            unresolved_genes.append(gene)

    if unresolved_genes:
        logger.warning(
            "Unable to map %d genes to AnnData var_names (first few: %s)",
            len(unresolved_genes),
            unresolved_genes[:10],
        )

    scores_df['resolved_var_name'] = scores_df['gene_name'].map(gene_to_var_name)
    
    advanced_cfg = config.get('scoring', {}).get('advanced_weights', {})
    rare_cells_path = results_tables_dir / 'vae_rare_cells.csv'
    gnn_predictions_path = results_tables_dir / 'gnn_target_predictions.csv'
    
    rare_cell_names = []
    rare_cell_metadata = None
    rare_indices = None
    if rare_cells_path.exists():
        try:
            rare_cell_metadata = pd.read_csv(rare_cells_path)
            if 'cell_name' in rare_cell_metadata.columns:
                rare_cell_names = (
                    rare_cell_metadata['cell_name'].dropna().astype(str).unique().tolist()
                )
                if obs_index_lookup:
                    matched_names = [name for name in rare_cell_names if name in obs_index_lookup]
                    if matched_names:
                        rare_indices = np.array(
                            [obs_index_lookup[name] for name in matched_names], dtype=int
                        )
                        rare_indices = np.unique(np.sort(rare_indices))
                        logger.info(
                            "Loaded %d VAE-identified rare cells for scoring.", len(matched_names)
                        )
                    else:
                        logger.warning(
                            "Rare cell names from VAE results did not match annotated dataset indices; "
                            "skipping rare cell contribution."
                        )
                else:
                    logger.warning(
                        "Annotated data indices unavailable; skipping rare cell contribution."
                    )
        except Exception as exc:
            logger.warning(f"Could not load VAE rare cell results: {exc}")

    gnn_predictions = None
    if gnn_predictions_path.exists():
        try:
            gnn_predictions = pd.read_csv(gnn_predictions_path)
            logger.info(
                "Loaded %d GNN target predictions.", len(gnn_predictions)
            )
        except Exception as exc:
            logger.warning(f"Could not load GNN predictions: {exc}")
            gnn_predictions = None
    
    rare_default_weight = 0.1 if rare_indices is not None else 0.0
    gnn_default_weight = 0.1 if gnn_predictions is not None else 0.0
    advanced_weights = {
        'rare_cell': float(advanced_cfg.get('rare_cell', rare_default_weight)),
        'gnn_network': float(advanced_cfg.get('gnn_network', gnn_default_weight)),
    }
    if rare_indices is None and advanced_weights['rare_cell'] > 0:
        logger.warning(
            "Rare cell weight specified but no rare cell data available; setting weight to 0."
        )
        advanced_weights['rare_cell'] = 0.0
    if gnn_predictions is None and advanced_weights['gnn_network'] > 0:
        logger.warning(
            "GNN weight specified but no GNN predictions available; setting weight to 0."
        )
        advanced_weights['gnn_network'] = 0.0
    
    overall_mean_expr = dict(zip(scores_df['gene_name'], scores_df['meningioma_mean_expr']))
    rare_pct_expr = {}
    rare_enrichment_score = {}
    rare_mean_expr = {}
    rare_combined_score = {}
    
    # ===== FACTOR 1: Expression Magnitude =====
    logger.info("Calculating expression magnitude scores...")
    # Normalize meningioma expression (0-100 scale)
    expr_min = scores_df['meningioma_mean_expr'].min()
    expr_max = scores_df['meningioma_mean_expr'].max()
    expr_range = expr_max - expr_min + 1e-6
    
    scores_df['score_expr_magnitude'] = (
        (scores_df['meningioma_mean_expr'] - expr_min) / expr_range * 100
    )
    
    # ===== FACTOR 2: Tumor Specificity =====
    logger.info("Calculating specificity scores...")
    specificity_z = zscore(scores_df['tumor_specificity_score'])
    scores_df['score_specificity'] = specificity_z * 25  # Scale to 0-100
    scores_df['score_specificity'] = np.clip(scores_df['score_specificity'], 0, 100)
    
    # ===== FACTOR 3: Clonality (% cells expressing gene) =====
    logger.info("Calculating clonality scores...")
    clonality = {}
    use_gpu = bool(config.get('scoring', {}).get('use_gpu', _GPU_AVAILABLE))
    if use_gpu and not _GPU_AVAILABLE:
        logger.warning("GPU acceleration requested but CuPy is unavailable; falling back to CPU.")
        use_gpu = False

    var_index_lookup = {
        name: idx for idx, name in enumerate(var_names_list if 'var_names_list' in locals() else [])
    }

    if annotated_data_path is not None and var_index_lookup:
        with h5py.File(annotated_data_path, 'r') as handle:
            X_dataset = handle['X']
            total_cells = X_dataset.shape[0]

            if tumor_indices is None:
                tumor_indices = np.arange(total_cells, dtype=int)

            for gene in tqdm(scores_df['gene_name'], desc="Clonality"):
                var_name = gene_to_var_name.get(gene)
                if var_name is None or var_name not in var_index_lookup:
                    clonality[gene] = 0.0
                    rare_pct_expr[gene] = 0.0
                    rare_mean_expr[gene] = 0.0
                    rare_enrichment_score[gene] = 0.0
                    rare_combined_score[gene] = 0.0
                    continue

                col_idx = var_index_lookup[var_name]

                try:
                    expr = np.asarray(X_dataset[tumor_indices, col_idx], dtype=np.float32)
                except Exception as exc:
                    logger.warning("Unable to read expression vector for %s: %s", gene, exc)
                    clonality[gene] = 0.0
                    rare_pct_expr[gene] = 0.0
                    rare_mean_expr[gene] = 0.0
                    rare_enrichment_score[gene] = 0.0
                    rare_combined_score[gene] = 0.0
                    continue

                if use_gpu:
                    expr_gpu = cp.asarray(expr)
                    pct_expressed = (
                        float(cp.count_nonzero(expr_gpu > 0).get()) / expr_gpu.size * 100
                        if expr_gpu.size > 0
                        else 0.0
                    )
                else:
                    pct_expressed = (expr > 0).sum() / len(expr) * 100 if len(expr) > 0 else 0.0

                clonality[gene] = pct_expressed

                if rare_indices is not None and rare_indices.size > 0:
                    rare_expr = np.asarray(X_dataset[rare_indices, col_idx], dtype=np.float32)
                    if use_gpu:
                        rare_expr_gpu = cp.asarray(rare_expr)
                        pct_rare = (
                            float(cp.count_nonzero(rare_expr_gpu > 0).get()) / rare_expr_gpu.size * 100
                            if rare_expr_gpu.size > 0
                            else 0.0
                        )
                        mean_rare = float(cp.mean(rare_expr_gpu).get()) if rare_expr_gpu.size > 0 else 0.0
                    else:
                        pct_rare = (
                            (rare_expr > 0).sum() / rare_expr.size * 100 if rare_expr.size > 0 else 0.0
                        )
                        mean_rare = float(np.mean(rare_expr)) if rare_expr.size > 0 else 0.0

                    overall_mean = float(overall_mean_expr.get(gene, 0.0))
                    enrichment_ratio = mean_rare / (overall_mean + 1e-6) if mean_rare > 0 else 0.0
                    capped_ratio = min(enrichment_ratio, 3.0)
                    enrichment_score = (capped_ratio / 3.0) * 100
                    combined_score = 0.6 * pct_rare + 0.4 * enrichment_score
                else:
                    pct_rare = 0.0
                    mean_rare = 0.0
                    enrichment_score = 0.0
                    combined_score = 0.0

                rare_pct_expr[gene] = pct_rare
                rare_mean_expr[gene] = mean_rare
                rare_enrichment_score[gene] = enrichment_score
                rare_combined_score[gene] = combined_score
    else:
        logger.warning(
            "Annotated data path not provided or variable index unavailable; "
            "using precomputed meningioma_pct_expressed values if present."
        )
        if 'meningioma_pct_expressed' in scores_df.columns:
            clonality = scores_df.set_index('gene_name')['meningioma_pct_expressed'].to_dict()
        else:
            clonality = {gene: 0.0 for gene in scores_df['gene_name']}
        rare_pct_expr = {gene: 0.0 for gene in scores_df['gene_name']}
        rare_mean_expr = {gene: 0.0 for gene in scores_df['gene_name']}
        rare_enrichment_score = {gene: 0.0 for gene in scores_df['gene_name']}
        rare_combined_score = {gene: 0.0 for gene in scores_df['gene_name']}
    
    scores_df['clonality'] = scores_df['gene_name'].map(clonality)
    scores_df['score_clonality'] = np.clip(scores_df['clonality'] / 100 * 100, 0, 100)
    
    # ===== FACTOR 4: Immunogenicity Prediction =====
    logger.info("Calculating immunogenicity scores...")
    # Predict HLA-peptide binding affinity
    # Simplified: based on tumor specificity
    # In practice, use NetMHCpan, MixMHCpred, or PHRASING
    
    def predict_immunogenicity(gene_name, expression_level, tumor_specificity):
        """
        Simplified immunogenicity prediction
        In practice, use MixMHCpred, NetMHC, or PHRASING
        """
        # Higher specificity likely = better immunogenicity
        return min(tumor_specificity * 20, 100)
    
    scores_df['score_immunogenicity'] = scores_df.apply(
        lambda row: predict_immunogenicity(
            row['gene_name'], 
            row['meningioma_mean_expr'],
            row['tumor_specificity_score']
        ),
        axis=1
    )
    
    # ===== FACTOR 5: Escapability Risk (genetic/epigenetic loss) =====
    logger.info("Calculating escapability scores...")
    # Lower risk if gene is in non-fragile region, not under selection for loss
    # Placeholder: Assume safe unless known to be deleted
    escapability_risk = {}
    for gene in scores_df['gene_name']:
        # Check copy number status
        # In practice, compare tumor vs. normal copy number
        # Placeholder: Assume safe unless known to be deleted
        escapability_risk[gene] = 10  # Out of 100, where higher = more likely to escape
    
    scores_df['escapability_risk'] = scores_df['gene_name'].map(escapability_risk)
    scores_df['score_no_escape'] = 100 - scores_df['escapability_risk']
    
    # ===== FACTOR 6: Rare Cell Coverage (VAE) =====
    if rare_indices is not None and rare_indices.size > 0:
        logger.info("Calculating rare cell coverage scores from VAE outputs...")
    else:
        logger.info("Skipping rare cell coverage scoring (no VAE rare cell data).")
    scores_df['rare_cell_pct'] = scores_df['gene_name'].map(rare_pct_expr).fillna(0.0)
    scores_df['rare_cell_mean_expr'] = scores_df['gene_name'].map(rare_mean_expr).fillna(0.0)
    scores_df['rare_cell_enrichment_score'] = scores_df['gene_name'].map(
        rare_enrichment_score
    ).fillna(0.0)
    scores_df['score_rare_cell'] = scores_df['gene_name'].map(rare_combined_score).fillna(0.0)
    
    # ===== FACTOR 7: GNN Network Influence =====
    gnn_scaled_scores = {}
    gnn_raw_scores = {}
    if gnn_predictions is not None and not gnn_predictions.empty:
        logger.info("Incorporating GNN network scores...")
        gene_column = None
        for candidate in ('gene', 'gene_name', 'target'):
            if candidate in gnn_predictions.columns:
                gene_column = candidate
                break
        if gene_column is None or 'gnn_score' not in gnn_predictions.columns:
            logger.warning("GNN predictions file missing expected columns; skipping GNN scoring.")
        else:
            gnn_predictions['gene_upper'] = gnn_predictions[gene_column].astype(str).str.upper()
            gnn_raw_series = gnn_predictions.set_index('gene_upper')['gnn_score']
            gnn_min = gnn_raw_series.min()
            gnn_max = gnn_raw_series.max()
            if np.isfinite(gnn_min) and np.isfinite(gnn_max) and gnn_max > gnn_min:
                gnn_scaled_series = (gnn_raw_series - gnn_min) / (gnn_max - gnn_min) * 100
            else:
                gnn_scaled_series = pd.Series(
                    50.0, index=gnn_raw_series.index, dtype=float
                )
            gnn_raw_scores = gnn_raw_series.to_dict()
            gnn_scaled_scores = gnn_scaled_series.to_dict()
    else:
        if gnn_predictions is None:
            logger.info("Skipping GNN scoring (no predictions available).")
    
    scores_df['gnn_raw_score'] = scores_df['gene_name'].str.upper().map(gnn_raw_scores).fillna(np.nan)
    scores_df['score_gnn_network'] = scores_df['gene_name'].str.upper().map(
        gnn_scaled_scores
    ).fillna(0.0)
    
    # ===== COMBINED SCORE =====
    logger.info("Calculating combined scores...")
    # Weighted average
    weighted_sum = (
        scores_df['score_expr_magnitude'] * weights['expression_magnitude'] +
        scores_df['score_specificity'] * weights['specificity'] +
        scores_df['score_clonality'] * weights['clonality'] +
        scores_df['score_immunogenicity'] * weights['immunogenicity'] +
        scores_df['score_no_escape'] * weights['no_escape']
    )
    total_weight = (
        weights['expression_magnitude']
        + weights['specificity']
        + weights['clonality']
        + weights['immunogenicity']
        + weights['no_escape']
    )
    
    if advanced_weights.get('rare_cell', 0) > 0:
        weighted_sum += scores_df['score_rare_cell'] * advanced_weights['rare_cell']
        total_weight += advanced_weights['rare_cell']
    
    if advanced_weights.get('gnn_network', 0) > 0:
        weighted_sum += scores_df['score_gnn_network'] * advanced_weights['gnn_network']
        total_weight += advanced_weights['gnn_network']
    
    scores_df['combined_car_t_score'] = weighted_sum / max(total_weight, 1e-6)
    
    # Sort by combined score
    scores_df = scores_df.sort_values('combined_car_t_score', ascending=False)
    
    logger.info(f"Scoring complete. Top target: {scores_df.iloc[0]['gene_name']} "
                f"(score: {scores_df.iloc[0]['combined_car_t_score']:.1f})")
    
    return scores_df


def display_top_targets(ranked_targets, n=10):
    """
    Display top ranked targets
    Matches user's format exactly
    
    Parameters
    ----------
    ranked_targets : pd.DataFrame
        Ranked targets
    n : int
        Number of top targets to display
    """
    logger = setup_logger()
    logger.info(f"\n=== TOP {n} CAR-T TARGETS ===\n")
    
    top_n = ranked_targets.head(n)
    
    for idx, (_, row) in enumerate(top_n.iterrows(), 1):
        logger.info(f"{idx}. {row['gene_name']}")
        logger.info(f"   Combined Score: {row['combined_car_t_score']:.1f}/100")
        logger.info(f"   - Expression: {row['score_expr_magnitude']:.1f}/100")
        logger.info(f"   - Specificity: {row['score_specificity']:.1f}/100")
        logger.info(f"   - Clonality: {row['score_clonality']:.1f}/100")
        logger.info(f"   - Immunogenicity: {row['score_immunogenicity']:.1f}/100")
        logger.info(f"   - Escapability Risk: {row['escapability_risk']:.1f}%")
        if 'score_rare_cell' in row.index:
            logger.info(f"   - Rare Cell Coverage: {row['score_rare_cell']:.1f}/100")
            if 'rare_cell_pct' in row.index:
                logger.info(f"     Rare cell pct: {row['rare_cell_pct']:.1f}%")
        if 'score_gnn_network' in row.index:
            logger.info(f"   - GNN Network Influence: {row['score_gnn_network']:.1f}/100")
            if 'gnn_raw_score' in row.index and not pd.isna(row['gnn_raw_score']):
                logger.info(f"     Raw GNN score: {row['gnn_raw_score']:.2f}")
        logger.info("")


def generate_ultra_hd_figures(ranked_targets, output_dir, top_n=10):
    """
    Create comprehensive publication-grade visualisations for CAR-T target scoring.
    Generates multiple high-quality figures including radar charts, heatmaps, 
    distribution plots, and multi-panel comparisons.

    Parameters
    ----------
    ranked_targets : pd.DataFrame
        Ranked target table containing scoring components.
    output_dir : Path
        Directory where figures should be written.
    top_n : int
        Number of top targets to visualise.
    """
    logger = setup_logger()
    if ranked_targets.empty:
        logger.warning("No ranked targets available for figure generation.")
        return []

    # Load gene symbol mapping for better labels
    mapping_path = Path(__file__).parent.parent / "data" / "external" / "ensembl_to_symbol_mapping.csv"
    gene_symbol_map = {}
    if mapping_path.exists():
        try:
            mapping_df = pd.read_csv(mapping_path)
            gene_symbol_map = dict(zip(
                mapping_df['ensembl_id'].astype(str).str.upper(),
                mapping_df['gene_symbol'].astype(str)
            ))
        except Exception as exc:
            logger.warning(f"Could not load gene symbol mapping: {exc}")

    # Set publication-quality style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")
    
    # Prepare data
    top_targets = ranked_targets.head(top_n).copy()
    top_targets = top_targets.reset_index(drop=True)
    top_targets['rank'] = top_targets.index + 1
    
    # Use gene symbols if already in dataframe, otherwise try to map
    top_targets = add_gene_symbols(top_targets, 'gene_name', 'gene_symbol', fallback_to_id=True)
    
    # Create display name (symbol(ID) or just ID) for tables/reports
    top_targets['display_name'] = top_targets.apply(
        lambda row: get_display_name(row, 'gene_name', 'gene_symbol'), axis=1
    )
    
    # Create figure label (symbol only, no ID) for figures
    def get_figure_label(row):
        """Get gene symbol only for figure labels (not IDs)"""
        symbol = row.get('gene_symbol', '')
        if pd.notna(symbol) and symbol and symbol != 'nan' and symbol != str(row.get('gene_name', '')):
            return symbol
        # Fallback to gene_name if no symbol
        return str(row.get('gene_name', ''))
    
    top_targets['figure_label'] = top_targets.apply(get_figure_label, axis=1)

    component_columns = [
        'score_expr_magnitude',
        'score_specificity',
        'score_clonality',
        'score_immunogenicity',
        'score_no_escape',
        'score_rare_cell',
        'score_gnn_network',
    ]
    available_components = [col for col in component_columns if col in top_targets.columns]
    component_labels = {
        'score_expr_magnitude': 'Expression',
        'score_specificity': 'Specificity',
        'score_clonality': 'Clonality',
        'score_immunogenicity': 'Immunogenicity',
        'score_no_escape': 'No Escape',
        'score_rare_cell': 'Rare Cell',
        'score_gnn_network': 'GNN Network',
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_paths = []

    # ============================================================================
    # FIGURE 1: Supplementary overview (streamlined — not a duplicate of main-text figs)
    # Three panels: ranking, cohort distribution, component decomposition
    # ============================================================================
    logger.info("Generating streamlined supplementary scoring overview (3 panels)...")
    fig1 = plt.figure(figsize=(14, 10), facecolor='white')
    gs = fig1.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.38,
                           left=0.08, right=0.97, top=0.94, bottom=0.07)
    gs_row0 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.35, 1.0],
                                      wspace=0.32)

    # Panel A: Combined score bar chart (top N)
    ax1a = fig1.add_subplot(gs_row0[0, 0])
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(top_targets)))
    bars = ax1a.barh(
        range(len(top_targets)),
        top_targets['combined_car_t_score'],
        color=colors,
        edgecolor='black',
        linewidth=0.8,
        height=0.72,
    )
    ax1a.set_yticks(range(len(top_targets)))
    figure_labels = []
    for i, row in top_targets.iterrows():
        symbol = row.get('gene_symbol', '') if pd.notna(row.get('gene_symbol', '')) else row.get('gene_name', '')
        if symbol and symbol != 'nan':
            figure_labels.append(f"{i+1}. {symbol}")
        else:
            symbol = row.get('figure_label', row.get('gene_symbol', row.get('gene_name', '')))
            figure_labels.append(f"{i+1}. {symbol}")
    ax1a.set_yticklabels(figure_labels, fontsize=10)
    ax1a.invert_yaxis()
    ax1a.set_xlabel('Combined CAR-T score', fontsize=12, fontweight='bold')
    ax1a.set_title('(A) Top targets by composite score', fontsize=13, fontweight='bold', pad=10)
    ax1a.grid(axis='x', alpha=0.3, linestyle='--')
    ax1a.spines['top'].set_visible(False)
    ax1a.spines['right'].set_visible(False)
    xmax = max(top_targets['combined_car_t_score'].max(), 1.0) * 1.06
    ax1a.set_xlim(0, xmax)
    for i, (bar, score) in enumerate(zip(bars, top_targets['combined_car_t_score'])):
        ax1a.text(min(score + xmax * 0.01, xmax * 0.99), bar.get_y() + bar.get_height() / 2,
                  f'{score:.1f}', va='center', fontsize=9, fontweight='bold')

    # Panel B: Full-cohort composite score distribution (context)
    ax1b = fig1.add_subplot(gs_row0[0, 1])
    ax1b.hist(
        ranked_targets['combined_car_t_score'],
        bins=30,
        color='steelblue',
        edgecolor='black',
        alpha=0.75,
    )
    ax1b.axvline(
        float(top_targets['combined_car_t_score'].mean()),
        color='crimson',
        linestyle='--',
        linewidth=2,
        label=f'Mean (top {len(top_targets)})',
    )
    ax1b.set_xlabel('Combined score', fontsize=11, fontweight='bold')
    ax1b.set_ylabel('Targets (n)', fontsize=11, fontweight='bold')
    ax1b.set_title('(B) Cohort distribution', fontsize=13, fontweight='bold', pad=10)
    ax1b.legend(fontsize=9)
    ax1b.grid(alpha=0.28, linestyle='--')
    ax1b.spines['top'].set_visible(False)
    ax1b.spines['right'].set_visible(False)

    # Panel C: Component score heatmap (decomposition for top N)
    ax1c = fig1.add_subplot(gs[1])
    if available_components:
        heatmap_data = top_targets[['figure_label'] + available_components].set_index('figure_label')
        heatmap_data.columns = [
            component_labels.get(col, col.replace('score_', '').replace('_', ' ').title())
            for col in heatmap_data.columns
        ]
        im = ax1c.imshow(heatmap_data.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)
        ax1c.set_xticks(range(len(heatmap_data.columns)))
        ax1c.set_xticklabels(heatmap_data.columns, rotation=35, ha='right', fontsize=10)
        ax1c.set_yticks(range(len(heatmap_data)))
        ax1c.set_yticklabels(heatmap_data.index, fontsize=10)
        for i in range(len(heatmap_data)):
            for j in range(len(heatmap_data.columns)):
                ax1c.text(
                    j, i, f'{heatmap_data.iloc[i, j]:.0f}',
                    ha="center", va="center", color="black", fontsize=8, fontweight='bold',
                )
        cbar = plt.colorbar(im, ax=ax1c, fraction=0.035, pad=0.02)
        cbar.set_label('Subscore (0–100)', fontsize=11, fontweight='bold')
        ax1c.set_title(
            '(C) Multi-factor subscores (top targets)',
            fontsize=13, fontweight='bold', pad=12,
        )

    fig1.suptitle(
        'Multi-factor CAR-T scoring (supplementary summary)',
        fontsize=14,
        fontweight='bold',
        y=0.98,
    )

    figure_path1 = output_dir / "comprehensive_scoring_analysis_ultra_hd.png"
    fig1.savefig(figure_path1, dpi=600, bbox_inches='tight', facecolor='white')
    logger.info(f"Saved comprehensive overview to {figure_path1}")
    generated_paths.append(figure_path1)
    plt.close(fig1)

    # ============================================================================
    # FIGURE 2: Radar/Spider Charts for Top 5 Targets
    # ============================================================================
    logger.info("Generating radar charts for top targets...")
    from math import pi
    
    top_5 = top_targets.head(5)
    n_components = len(available_components)
    
    if n_components >= 3:
        angles = [n / float(n_components) * 2 * pi for n in range(n_components)]
        angles += angles[:1]  # Complete the circle

        # Large fonts for print / supplement legibility (Figure S2)
        _r_spoke = 15
        _r_radial = 14
        _r_title = 17
        _r_suptitle = 24

        fig2, axes2 = plt.subplots(
            2, 3, figsize=(28, 19),
            subplot_kw=dict(projection='polar'),
            facecolor='white',
        )
        axes2 = axes2.flatten()

        # Create colors for top 5
        colors_radar = plt.cm.viridis(np.linspace(0.2, 0.9, 5))

        for idx, (ax, (_, row)) in enumerate(zip(axes2[:5], top_5.iterrows())):
            values = [row[col] for col in available_components]
            values += values[:1]  # Complete the circle

            labels = [
                component_labels.get(col, col.replace('score_', '').replace('_', ' ').title())
                for col in available_components
            ]

            symbol = row.get('figure_label', row.get('gene_symbol', row.get('display_name', '')))
            ax.plot(angles, values, 'o-', linewidth=3.5, color=colors_radar[idx], label=symbol)
            ax.fill(angles, values, alpha=0.25, color=colors_radar[idx])
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(labels, fontsize=_r_spoke, fontweight='bold')
            ax.set_ylim(0, 100)
            ax.set_yticks([20, 40, 60, 80, 100])
            ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=_r_radial, fontweight='bold')
            ax.tick_params(axis='x', pad=14)
            ax.tick_params(axis='y', pad=4)
            ax.grid(True, linestyle='--', alpha=0.5)
            ax.set_title(
                f"#{idx+1}: {symbol}\nScore: {row['combined_car_t_score']:.1f}",
                fontsize=_r_title,
                fontweight='bold',
                pad=28,
            )

        # Hide the 6th subplot
        axes2[5].axis('off')

        fig2.suptitle(
            'Radar charts: top 5 CAR-T targets (multi-factor profile)',
            fontsize=_r_suptitle,
            fontweight='bold',
            y=0.98,
        )
        
        figure_path2 = output_dir / "radar_charts_top_targets_ultra_hd.png"
        fig2.savefig(figure_path2, dpi=600, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved radar charts to {figure_path2}")
        generated_paths.append(figure_path2)
        plt.close(fig2)

    # ============================================================================
    # FIGURE 3: Enhanced Heatmap with Annotations
    # ============================================================================
    logger.info("Generating enhanced heatmap...")
    if available_components:
        fig3, ax3 = plt.subplots(figsize=(20, 14), facecolor='white')
        
        # Use figure_label (symbol only) for heatmap index
        heatmap_data = top_targets[['figure_label'] + available_components].set_index('figure_label')
        heatmap_data.columns = [component_labels.get(col, col.replace('score_', '').replace('_', ' ').title()) 
                                for col in heatmap_data.columns]
        
        # Create custom colormap
        sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdYlGn', 
                   vmin=0, vmax=100, linewidths=2, linecolor='white',
                   cbar_kws={'label': 'Score (0-100)', 'shrink': 0.8},
                   ax=ax3, square=False, 
                   annot_kws={'size': 11, 'weight': 'bold', 'color': 'black'})
        
        ax3.set_title('CAR-T Target Scoring Matrix: Component Breakdown', 
                     fontsize=20, fontweight='bold', pad=20)
        ax3.set_xlabel('Scoring Components', fontsize=16, fontweight='bold')
        ax3.set_ylabel('Top CAR-T Targets', fontsize=16, fontweight='bold')
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right', fontsize=12)
        plt.setp(ax3.get_yticklabels(), rotation=0, fontsize=11)
        
        figure_path3 = output_dir / "enhanced_heatmap_ultra_hd.png"
        fig3.savefig(figure_path3, dpi=600, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved enhanced heatmap to {figure_path3}")
        generated_paths.append(figure_path3)
        plt.close(fig3)

    # ============================================================================
    # FIGURE 4: Multi-Dimensional Scatter Matrix (Supplementary; cohort stats inset)
    # ============================================================================
    logger.info("Generating multi-dimensional scatter matrix...")
    if len(available_components) >= 3:
        fig4, axes4 = plt.subplots(2, 2, figsize=(20, 18), facecolor='white')
        axes4 = axes4.flatten()

        pairs = [
            ('score_specificity', 'score_clonality'),
            ('score_expr_magnitude', 'score_specificity'),
            ('score_clonality', 'score_rare_cell') if 'score_rare_cell' in available_components
            else ('score_clonality', 'score_immunogenicity'),
            ('score_gnn_network', 'combined_car_t_score') if 'score_gnn_network' in available_components
            else ('score_immunogenicity', 'combined_car_t_score'),
        ]

        stats_rows = []
        panel_i = 0
        for ax, (x_col, y_col) in zip(axes4, pairs):
            panel_i += 1
            x_label = component_labels.get(x_col, x_col.replace('score_', '').replace('_', ' ').title())
            y_label = component_labels.get(y_col, y_col.replace('score_', '').replace('_', ' ').title())

            if (
                x_col not in ranked_targets.columns
                or y_col not in ranked_targets.columns
                or 'combined_car_t_score' not in ranked_targets.columns
            ):
                ax.text(0.5, 0.5, 'Insufficient columns for this panel', ha='center', va='center', transform=ax.transAxes)
                ax.set_axis_off()
                continue

            use = pd.DataFrame({
                '_x': pd.to_numeric(ranked_targets[x_col], errors='coerce'),
                '_y': pd.to_numeric(ranked_targets[y_col], errors='coerce'),
                '_cs': pd.to_numeric(ranked_targets['combined_car_t_score'], errors='coerce'),
            }).replace([np.inf, -np.inf], np.nan).dropna()
            n_cohort = len(use)

            r_val = p_val = np.nan
            if n_cohort >= 2:
                sx = float(use['_x'].std())
                sy = float(use['_y'].std())
                if sx > 1e-12 and sy > 1e-12:
                    r_val, p_val = pearsonr(use['_x'].values, use['_y'].values)

            mappable_last = None
            if n_cohort > 0:
                mappable_last = ax.scatter(
                    use['_x'],
                    use['_y'],
                    c=use['_cs'],
                    s=55,
                    cmap='plasma',
                    alpha=0.28,
                    edgecolors='none',
                    zorder=1,
                )

            if x_col in top_targets.columns and y_col in top_targets.columns:
                mappable_last = ax.scatter(
                    top_targets[x_col],
                    top_targets[y_col],
                    c=top_targets['combined_car_t_score'],
                    s=320,
                    cmap='plasma',
                    alpha=0.88,
                    edgecolors='black',
                    linewidths=2,
                    zorder=3,
                )
                for idx, row in top_targets.iterrows():
                    ax.annotate(
                        f"{idx + 1}",
                        (row[x_col], row[y_col]),
                        fontsize=12,
                        fontweight='bold',
                        ha='center',
                        va='center',
                        color='white' if row['combined_car_t_score'] < 40 else 'black',
                        zorder=4,
                    )

            if mappable_last is not None:
                plt.colorbar(mappable_last, ax=ax, label='Combined score', shrink=0.82)

            ax.set_xlabel(x_label, fontsize=14, fontweight='bold')
            ax.set_ylabel(y_label, fontsize=14, fontweight='bold')
            ax.grid(alpha=0.3, linestyle='--', zorder=0)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

            if np.isfinite(r_val) and np.isfinite(p_val):
                p_txt = f'{p_val:.2e}' if p_val < 1e-4 else f'{p_val:.4f}'
                box_txt = (
                    f'Pearson r = {r_val:.3f}\n'
                    f'p = {p_txt}\n'
                    f'n = {n_cohort}'
                )
            else:
                box_txt = f'n = {n_cohort}\n(r undefined\nor constant axis)'
            ax.text(
                0.02,
                0.98,
                box_txt,
                transform=ax.transAxes,
                fontsize=12,
                fontweight='bold',
                va='top',
                ha='left',
                linespacing=1.25,
                bbox=dict(boxstyle='round,pad=0.45', facecolor='wheat', edgecolor='0.35', alpha=0.92),
                zorder=5,
            )

            stats_rows.append({
                'panel': panel_i,
                'x_variable': x_col,
                'y_variable': y_col,
                'x_label': x_label,
                'y_label': y_label,
                'pearson_r': r_val if np.isfinite(r_val) else '',
                'p_value_two_sided': p_val if np.isfinite(p_val) else '',
                'n_cohort': n_cohort,
            })

        n_ranked_total = len(ranked_targets)
        fig4.suptitle(
            f'Multi-dimensional score relationships (all ranked targets n = {n_ranked_total}; '
            f'numbered points = top {len(top_targets)} by composite)',
            fontsize=16,
            fontweight='bold',
            y=0.995,
        )

        figure_path4 = output_dir / "scatter_matrix_ultra_hd.png"
        fig4.savefig(figure_path4, dpi=600, bbox_inches='tight', facecolor='white')
        if stats_rows:
            stats_path = output_dir / "scatter_matrix_ultra_hd_stats.csv"
            pd.DataFrame(stats_rows).to_csv(stats_path, index=False)
            logger.info(f"Saved scatter matrix cohort stats to {stats_path}")
        logger.info(f"Saved scatter matrix to {figure_path4}")
        generated_paths.append(figure_path4)
        plt.close(fig4)

    # ============================================================================
    # FIGURE 5: Score Component Stacked Bar Chart
    # ============================================================================
    logger.info("Generating stacked bar chart...")
    if available_components:
        fig5, ax5 = plt.subplots(figsize=(20, 12), facecolor='white')
        
        # Prepare data for stacking
        bottom = np.zeros(len(top_targets))
        colors_stack = plt.cm.Set3(np.linspace(0, 1, len(available_components)))
        
        for i, col in enumerate(available_components):
            values = top_targets[col].values
            ax5.barh(range(len(top_targets)), values, left=bottom, 
                    label=component_labels.get(col, col), 
                    color=colors_stack[i], edgecolor='black', linewidth=1.5)
            bottom += values
        
        ax5.set_yticks(range(len(top_targets)))
        ax5.set_yticklabels([f"{i+1}. {name}" for i, name in enumerate(top_targets['figure_label'])], 
                           fontsize=11)
        ax5.set_xlabel('Cumulative Component Scores', fontsize=14, fontweight='bold')
        ax5.set_title('Stacked Component Scores by Target', fontsize=16, fontweight='bold', pad=15)
        ax5.legend(loc='lower right', fontsize=11, framealpha=0.9)
        ax5.grid(axis='x', alpha=0.3, linestyle='--')
        ax5.spines['top'].set_visible(False)
        ax5.spines['right'].set_visible(False)
        
        figure_path5 = output_dir / "stacked_scores_ultra_hd.png"
        fig5.savefig(figure_path5, dpi=600, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved stacked bar chart to {figure_path5}")
        generated_paths.append(figure_path5)
        plt.close(fig5)

    # ============================================================================
    # FIGURE 6: Distribution and Violin Plots
    # ============================================================================
    logger.info("Generating distribution plots...")
    if available_components:
        fig6, axes6 = plt.subplots(2, 2, figsize=(20, 16), facecolor='white')
        axes6 = axes6.flatten()
        
        # Violin plot of component distributions
        plot_data = []
        for col in available_components:
            for val in top_targets[col].values:
                plot_data.append({'Component': component_labels.get(col, col), 'Score': val})
        plot_df = pd.DataFrame(plot_data)
        
        sns.violinplot(data=plot_df, x='Component', y='Score', ax=axes6[0], 
                      palette='husl', inner='box')
        axes6[0].set_title('A. Component Score Distributions', fontsize=14, fontweight='bold')
        axes6[0].set_xticklabels(axes6[0].get_xticklabels(), rotation=45, ha='right')
        axes6[0].grid(axis='y', alpha=0.3, linestyle='--')
        
        # Box plot comparison
        sns.boxplot(data=plot_df, x='Component', y='Score', ax=axes6[1], palette='Set2')
        axes6[1].set_title('B. Component Score Box Plots', fontsize=14, fontweight='bold')
        axes6[1].set_xticklabels(axes6[1].get_xticklabels(), rotation=45, ha='right')
        axes6[1].grid(axis='y', alpha=0.3, linestyle='--')
        
        # Histogram of combined scores
        axes6[2].hist(ranked_targets['combined_car_t_score'], bins=40, 
                     color='steelblue', edgecolor='black', alpha=0.7)
        axes6[2].axvline(top_targets['combined_car_t_score'].mean(), 
                        color='red', linestyle='--', linewidth=2, 
                        label=f'Top {top_n} Mean: {top_targets["combined_car_t_score"].mean():.1f}')
        axes6[2].axvline(ranked_targets['combined_car_t_score'].median(), 
                        color='green', linestyle='--', linewidth=2,
                        label=f'Overall Median: {ranked_targets["combined_car_t_score"].median():.1f}')
        axes6[2].set_xlabel('Combined CAR-T Score', fontsize=12, fontweight='bold')
        axes6[2].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes6[2].set_title('C. Combined Score Distribution', fontsize=14, fontweight='bold')
        axes6[2].legend(fontsize=10)
        axes6[2].grid(alpha=0.3, linestyle='--')
        
        # Cumulative distribution
        sorted_scores = np.sort(ranked_targets['combined_car_t_score'])
        cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
        axes6[3].plot(sorted_scores, cumulative, linewidth=3, color='purple')
        axes6[3].axvline(top_targets['combined_car_t_score'].min(), 
                        color='red', linestyle='--', linewidth=2,
                        label=f'Top {top_n} Threshold: {top_targets["combined_car_t_score"].min():.1f}')
        axes6[3].set_xlabel('Combined CAR-T Score', fontsize=12, fontweight='bold')
        axes6[3].set_ylabel('Cumulative Proportion', fontsize=12, fontweight='bold')
        axes6[3].set_title('D. Cumulative Score Distribution', fontsize=14, fontweight='bold')
        axes6[3].legend(fontsize=10)
        axes6[3].grid(alpha=0.3, linestyle='--')
        
        for ax in axes6:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        fig6.suptitle('Score Distribution Analysis', fontsize=18, fontweight='bold', y=0.995)
        
        figure_path6 = output_dir / "distribution_analysis_ultra_hd.png"
        fig6.savefig(figure_path6, dpi=600, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved distribution plots to {figure_path6}")
        generated_paths.append(figure_path6)
        plt.close(fig6)

    logger.info(f"Generated {len(generated_paths)} ultra HD figures")
    return generated_paths

def rank_targets(config_path="config/config.yaml",
                 tumor_specific_file=None,
                 annotated_data_file=None):
    """
    Main ranking function
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    tumor_specific_file : str, optional
        Path to tumor-specific proteins CSV file
    annotated_data_file : str, optional
        Path to annotated h5ad file
        
    Returns
    -------
    pd.DataFrame
        Ranked targets
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 6: MULTI-FACTOR SCORING AND RANKING")
    logger.info("="*80)
    
    # Load tumor-specific proteins
    if tumor_specific_file is None:
        tumor_specific_file = Path(config['project_root']) / config['output']['tables_dir'] / 'tumor_specific_surface_proteins.csv'
    else:
        tumor_specific_file = Path(tumor_specific_file)
    
    if not tumor_specific_file.exists():
        raise FileNotFoundError(f"Tumor-specific proteins file not found: {tumor_specific_file}")
    
    tumor_specific = pd.read_csv(tumor_specific_file)
    
    # Get project root for mapping file access
    project_root_cfg = Path(config.get('project_root', project_root))
    
    # Add gene symbols for better readability (needed before filtering)
    tumor_specific = add_gene_symbols(tumor_specific, 'gene_name', 'gene_symbol', fallback_to_id=True)
    
    # Filter out ALL intracellular proteins - critical biological correction
    # CAR-T cells can only target cell surface proteins with accessible ectodomains
    # Exclude: ribosomal, elongation factors, histones, nuclear proteins, chaperones, etc.
    total_targets = len(tumor_specific)
    
    # First, try to resolve gene symbols from Ensembl IDs if they're missing
    # Use the gene symbol mapper to get symbols from gene_name if gene_symbol is missing
    from scripts.utils.gene_symbol_mapper import load_ensembl_symbol_mapping
    id_to_symbol = load_ensembl_symbol_mapping(project_root_cfg)
    
    # Fill missing gene symbols by looking up Ensembl IDs
    def resolve_symbol(gene_name, existing_symbol):
        if pd.notna(existing_symbol) and existing_symbol and existing_symbol != 'nan':
            return existing_symbol
        if pd.notna(gene_name):
            gene_upper = str(gene_name).strip().upper()
            if gene_upper in id_to_symbol:
                return id_to_symbol[gene_upper]
            # Try base ID
            if '.' in gene_upper:
                base_id = gene_upper.split('.')[0]
                if base_id in id_to_symbol:
                    return id_to_symbol[base_id]
        return existing_symbol
    
    if 'gene_symbol' in tumor_specific.columns:
        tumor_specific['gene_symbol'] = tumor_specific.apply(
            lambda row: resolve_symbol(row['gene_name'], row.get('gene_symbol')), axis=1
        )
    else:
        tumor_specific['gene_symbol'] = tumor_specific['gene_name'].apply(
            lambda x: id_to_symbol.get(str(x).strip().upper(), id_to_symbol.get(str(x).split('.')[0].upper() if '.' in str(x) else str(x).upper(), ''))
        )
    
    # Build comprehensive intracellular protein mask
    # CAR-T cells can only target cell surface proteins with accessible ectodomains
    gene_name_series = tumor_specific['gene_name'].astype(str).str.upper()
    symbol_series = tumor_specific['gene_symbol'].astype(str).str.upper() if 'gene_symbol' in tumor_specific.columns else pd.Series([''] * len(tumor_specific), dtype=str)
    
    # Comprehensive intracellular protein patterns
    # Ribosomal proteins
    ribosomal_mask = (
        symbol_series.str.startswith('RPS') | symbol_series.str.startswith('RPL') |
        symbol_series.str.startswith('MRPS') | symbol_series.str.startswith('MRPL') |
        symbol_series.str.startswith('RPSA') | symbol_series.str.startswith('RPLP')
    )
    
    # Elongation factors (translation machinery - cytoplasmic)
    elongation_mask = (
        symbol_series.str.startswith('EEF1') | symbol_series.str.startswith('EEF2') |
        symbol_series.isin(['EEF1D', 'EEF2'])
    )
    
    # Histones (nuclear proteins)
    histone_mask = (
        symbol_series.str.startswith('H1') | symbol_series.str.startswith('H2A') |
        symbol_series.str.startswith('H2B') | symbol_series.str.startswith('H3') |
        symbol_series.str.startswith('H4') | symbol_series.str.startswith('HIST') |
        symbol_series.isin(['H2AZ1', 'H2AFZ', 'H2AFY', 'H2AFV', 'H2AFX'])
    )
    
    # Translation initiation factors (cytoplasmic)
    translation_init_mask = symbol_series.str.startswith('EIF')
    
    # Nuclear RNA-binding proteins
    nuclear_rna_mask = (
        symbol_series.str.startswith('HNRNP') | symbol_series.str.startswith('SNRP')
    )
    
    # Chaperones (mostly cytoplasmic)
    chaperone_mask = (
        symbol_series.str.startswith('HSPA') | symbol_series.str.startswith('HSPB') |
        symbol_series.str.startswith('HSPC') | symbol_series.str.startswith('HSPD') |
        symbol_series.str.startswith('HSPE') | symbol_series.str.startswith('HSPH') |
        symbol_series.str.startswith('DNAJ') | symbol_series.str.startswith('CCT')
    )
    
    # Also check via Ensembl ID mappings
    additional_intracellular = []
    for idx, row in tumor_specific.iterrows():
        gene_name = str(row['gene_name']).strip().upper()
        gene_symbol = str(row.get('gene_symbol', '')).strip().upper()
        
        # Check mapped symbol
        if gene_name in id_to_symbol:
            mapped_symbol = str(id_to_symbol[gene_name]).strip().upper()
            if (mapped_symbol.startswith(('RPS', 'RPL', 'MRPS', 'MRPL', 'EEF1', 'EEF2', 'H1', 'H2A', 'H2B', 'H3', 'H4', 'HIST', 'EIF', 'HNRNP', 'SNRP', 'HSPA', 'HSPB', 'HSPC', 'HSPD', 'HSPE', 'HSPH', 'DNAJ', 'CCT')) or
               mapped_symbol in ['EEF1D', 'EEF2', 'H2AZ1', 'H2AFZ', 'H2AFY', 'H2AFV', 'H2AFX']):
                additional_intracellular.append(idx)
        elif '.' in gene_name:
            base_id = gene_name.split('.')[0]
            if base_id in id_to_symbol:
                mapped_symbol = str(id_to_symbol[base_id]).strip().upper()
                if (mapped_symbol.startswith(('RPS', 'RPL', 'MRPS', 'MRPL', 'EEF1', 'EEF2', 'H1', 'H2A', 'H2B', 'H3', 'H4', 'HIST', 'EIF', 'HNRNP', 'SNRP', 'HSPA', 'HSPB', 'HSPC', 'HSPD', 'HSPE', 'HSPH', 'DNAJ', 'CCT')) or
                   mapped_symbol in ['EEF1D', 'EEF2', 'H2AZ1', 'H2AFZ', 'H2AFY', 'H2AFV', 'H2AFX']):
                    additional_intracellular.append(idx)
    
    # Combine all intracellular masks
    intracellular_mask = (
        ribosomal_mask | elongation_mask | histone_mask | 
        translation_init_mask | nuclear_rna_mask | chaperone_mask
    )
    
    # Add additional found via mapping
    if additional_intracellular:
        additional_mask = pd.Series(False, index=tumor_specific.index)
        additional_mask.loc[additional_intracellular] = True
        intracellular_mask = intracellular_mask | additional_mask
    
    intracellular_removed = int(intracellular_mask.sum())
    if intracellular_removed > 0:
        intra_examples = tumor_specific.loc[intracellular_mask, ['gene_name', 'gene_symbol']].head(15)
        logger.warning(
            "Found %d intracellular proteins to remove (examples: %s)",
            intracellular_removed,
            ", ".join([
                f"{row['gene_symbol'] if pd.notna(row['gene_symbol']) and row['gene_symbol'] else row['gene_name']}"
                for _, row in intra_examples.iterrows()
            ])
        )
        tumor_specific = tumor_specific.loc[~intracellular_mask].copy()
        logger.info(
            "Removed %d intracellular proteins (%d -> %d targets).",
            intracellular_removed,
            total_targets,
            len(tumor_specific),
        )
    else:
        # Fallback to utility helper as double-check
        logger.info("Primary filtering found no intracellular proteins. Running fallback check...")
        tumor_specific_before = len(tumor_specific)
        tumor_specific = filter_ribosomal_proteins(tumor_specific, 'gene_name', 'gene_symbol')
        if len(tumor_specific) < tumor_specific_before:
            logger.info(
                "Fallback filtering removed additional proteins (%d -> %d targets).",
                tumor_specific_before,
                len(tumor_specific),
            )
        else:
            logger.info("No intracellular proteins found in tumor-specific targets.")
    
    # Check if file is empty (only headers)
    if tumor_specific.empty:
        logger.warning("Tumor-specific proteins file is empty (no genes met the threshold).")
        logger.warning("Module 6 will create an empty output file.")
        logger.warning("Consider:")
        logger.warning("  1. Lowering tumor_specificity_threshold in config.yaml")
        logger.warning("  2. Checking gene matching in Module 5 logs")
    
    # Load annotated data
    if annotated_data_file is None:
        annotated_data_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    else:
        annotated_data_file = Path(annotated_data_file)
    
    if not annotated_data_file.exists():
        raise FileNotFoundError(f"Annotated data file not found: {annotated_data_file}")
    
    # Score targets
    ranked_targets = score_car_t_targets(
        tumor_specific,
        config,
        annotated_data_path=annotated_data_file,
    )
    
    # Display top targets
    display_top_targets(ranked_targets, n=10)
    
    # Add gene symbols if not already present
    ranked_targets = add_gene_symbols(ranked_targets, 'gene_name', 'gene_symbol', fallback_to_id=True)
    
    # Add display name (symbol(ID) format)
    ranked_targets['display_name'] = ranked_targets.apply(
        lambda row: get_display_name(row, 'gene_name', 'gene_symbol'), axis=1
    )
    
    # Save results
    output_path = Path(config['project_root']) / config['output']['tables_dir'] / 'ranked_car_t_targets.csv'
    ranked_targets.to_csv(output_path, index=False)
    logger.info(f"Saved ranked targets to {output_path}")

    figures_dir = Path(config['project_root']) / config['output']['figures_dir']
    figures_dir.mkdir(parents=True, exist_ok=True)
    generate_ultra_hd_figures(ranked_targets, figures_dir)
    
    return ranked_targets


if __name__ == "__main__":
    ranked_targets = rank_targets()

