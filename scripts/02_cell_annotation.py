"""
Module 2: Cell Type Annotation
Performs dimensionality reduction, clustering, and cell type annotation
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.h5ad_reader import safe_read_h5ad

sc.settings.verbosity = 3
sc.settings.set_figure_params(dpi=80, facecolor='white')

MARKER_SYNONYMS = {
    'EMA': 'MUC1',
    'TCRA': 'TRAC',
    'TCRB': 'TRBC1',
    'EGFR': 'ENSG00000146648',
    'PDGFRA': 'ENSG00000134853',
    'PDGFRB': 'ENSG00000113721',
    'PROM1': 'ENSG00000007062',
    'VIM': 'ENSG00000026025',
    'CD3E': 'ENSG00000198851',
    'CD3D': 'ENSG00000167286',
    'CD3G': 'ENSG00000160654',
    'CD19': 'ENSG00000177455',
    'MS4A1': 'ENSG00000156738',
    'IGHM': 'ENSG00000211899',
    'IGHG1': 'ENSG00000211895',
    'IGHG2': 'ENSG00000211896',
    'CD14': 'ENSG00000170458',
    'CD163': 'ENSG00000177575',
    'CSF1R': 'ENSG00000182578',
    'ADGRE1': 'ENSG00000174807',
    'ITGAM': 'ENSG00000005844',
    'CD68': 'ENSG00000129226',
    'PTPRC': 'ENSG00000081237',
    'PECAM1': 'ENSG00000261371',
    'COL1A1': 'ENSG00000108821',
    'COL1A2': 'ENSG00000164692',
    'COL3A1': 'ENSG00000168542',
    'FN1': 'ENSG00000115414',
    'CDH1': 'ENSG00000039068',
    'FLT1': 'ENSG00000102755',
    'KDR': 'ENSG00000128052',
    'VWF': 'ENSG00000110799',
    'CDH5': 'ENSG00000179776',
    'CSPG4': 'ENSG00000173546',
    'ANPEP': 'ENSG00000166825',
    'RGS5': 'ENSG00000143248',
    'ACTA2': 'ENSG00000107796',
}


def _normalize_gene_id(gene_id: str) -> str:
    if gene_id is None:
        return ""
    gene_id = str(gene_id).strip()
    if gene_id == "":
        return ""
    return gene_id.upper().split('.')[0]


def _build_symbol_to_var_lookup(adata, config):
    logger = setup_logger()
    project_root = Path(config['project_root'])

    symbol_to_var = {}
    var_names = pd.Index(adata.var_names.astype(str))
    var_names_upper = var_names.str.upper()

    # Direct access by existing var names (works if already gene symbols or Ensembl IDs)
    for raw_name, upper_name in zip(var_names, var_names_upper):
        symbol_to_var.setdefault(upper_name, raw_name)
        norm_id = _normalize_gene_id(raw_name)
        if norm_id:
            symbol_to_var.setdefault(norm_id, raw_name)

    # Additional columns that might contain gene symbols
    potential_symbol_cols = [
        'gene_symbol', 'gene_symbols', 'symbol', 'symbols', 'gene_name'
    ]
    for col in potential_symbol_cols:
        if col in adata.var.columns:
            series = adata.var[col].astype(str)
            for raw_symbol, raw_name in zip(series, var_names):
                symbol = str(raw_symbol).strip()
                if not symbol or symbol.lower() == 'nan':
                    continue
                symbol_to_var.setdefault(symbol.upper(), raw_name)

    # Load external mapping files
    mapping_paths = [
        project_root / 'data' / 'external' / 'ensembl_to_symbol_mapping_comprehensive.csv',
        project_root / 'data' / 'external' / 'ensembl_to_symbol_mapping.csv'
    ]

    # Precompute normalized var name map for fast lookup
    normalized_var_map = {
        _normalize_gene_id(name): actual_name
        for name, actual_name in zip(var_names, var_names)
    }

    total_loaded = 0
    for mapping_path in mapping_paths:
        if not mapping_path.exists():
            continue
        try:
            mapping_df = pd.read_csv(mapping_path, usecols=['ensembl_id', 'gene_symbol'])
        except ValueError:
            # Columns missing or malformed
            logger.warning(f"Mapping file {mapping_path} missing required columns.")
            continue

        mapping_df = mapping_df.dropna(subset=['ensembl_id', 'gene_symbol'])
        if mapping_df.empty:
            continue

        for _, row in mapping_df.iterrows():
            gene_symbol = str(row['gene_symbol']).strip().upper()
            if not gene_symbol:
                continue
            ensembl_id = _normalize_gene_id(row['ensembl_id'])
            if not ensembl_id:
                continue
            if gene_symbol in symbol_to_var:
                continue
            matched_var = normalized_var_map.get(ensembl_id)
            if matched_var:
                symbol_to_var[gene_symbol] = matched_var
                total_loaded += 1

    if total_loaded:
        logger.info(f"Mapped {total_loaded} gene symbols to dataset features using external tables.")

    # Apply manual synonyms (aliases)
    for alias, canonical in MARKER_SYNONYMS.items():
        canonical_key = canonical.upper()
        if canonical_key in symbol_to_var:
            symbol_to_var.setdefault(alias.upper(), symbol_to_var[canonical_key])

    return symbol_to_var


def _convert_markers(marker_list, symbol_to_var, logger, cell_type, category):
    converted = []
    missing = []
    seen = set()

    for gene in marker_list:
        if gene is None:
            continue
        gene_key = str(gene).strip()
        if gene_key == "":
            continue

        lookup_keys = [
            gene_key.upper(),
            _normalize_gene_id(gene_key),
            MARKER_SYNONYMS.get(gene_key.upper(), "").upper()
        ]

        matched_name = None
        for key in lookup_keys:
            if not key:
                continue
            if key in symbol_to_var:
                matched_name = symbol_to_var[key]
                break

        if matched_name:
            if matched_name not in seen:
                converted.append(matched_name)
                seen.add(matched_name)
        else:
            missing.append(gene_key)

    if missing:
        missing_report = ", ".join(sorted(set(missing)))
        logger.warning(
            f"{cell_type}: unable to map {category} markers -> {missing_report}"
        )

    return converted


def normalize_and_scale(adata, config):
    """
    Normalize and scale the data
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        Normalized and scaled AnnData object
    """
    logger = setup_logger()
    logger.info("Normalizing and scaling data...")
    
    # Normalization
    sc.pp.normalize_total(adata, target_sum=config['analysis']['target_sum'])
    sc.pp.log1p(adata)
    
    # Store raw normalized counts
    adata.layers['log_norm'] = adata.X.copy()
    
    # Highly variable genes
    logger.info("Identifying highly variable genes...")
    hvg_kwargs = dict(
        adata=adata,
        n_top_genes=config['analysis']['n_top_genes'],
        batch_key='patient_id',
        flavor='seurat_v3'
    )
    try:
        sc.pp.highly_variable_genes(**hvg_kwargs)
    except ImportError as exc:
        logger.warning(f"seurat_v3 flavor unavailable ({exc}). Falling back to seurat flavor.")
        hvg_kwargs['flavor'] = 'seurat'
        sc.pp.highly_variable_genes(**hvg_kwargs)
    
    logger.info(f"Found {adata.var['highly_variable'].sum()} highly variable genes")
    
    # Scale
    sc.pp.scale(adata, max_value=10)
    
    return adata


def dimensionality_reduction(adata, config):
    """
    Perform PCA and UMAP
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        AnnData object with PCA and UMAP
    """
    logger = setup_logger()
    logger.info("Performing dimensionality reduction...")
    
    # PCA
    sc.tl.pca(adata, n_comps=config['analysis']['n_pcs'])
    
    # Neighborhood graph
    sc.pp.neighbors(adata, n_neighbors=config['analysis']['n_neighbors'], n_pcs=30)
    
    # UMAP
    sc.tl.umap(adata)
    
    # Leiden clustering at multiple resolutions
    for res in config['analysis']['leiden_resolutions']:
        sc.tl.leiden(adata, resolution=res, key_added=f'leiden_{res}')
    
    logger.info("Dimensionality reduction complete")
    
    return adata


def annotate_cell_types(adata, config):
    """
    Annotate cell types using marker genes
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
        
    Returns
    -------
    ad.AnnData
        AnnData object with cell type annotations
    """
    logger = setup_logger()
    logger.info("Annotating cell types...")
    
    # Convert config markers to proper format
    cell_type_markers = {}
    for key, value in config['cell_type_markers'].items():
        cell_type_name = key.replace('_', ' ')
        cell_type_markers[cell_type_name] = {
            'positive': value['positive'],
            'negative': value['negative']
        }
    
    symbol_to_var = _build_symbol_to_var_lookup(adata, config)

    # Use log-normalized layer for scoring if available, then restore original X
    use_log_norm = 'log_norm' in adata.layers
    if use_log_norm:
        original_X = adata.X
        adata.X = adata.layers['log_norm'].copy()

    # Calculate marker scores
    for cell_type, markers in cell_type_markers.items():
        positive_genes = _convert_markers(
            markers['positive'],
            symbol_to_var,
            logger,
            cell_type,
            "positive"
        )
        negative_genes = _convert_markers(
            markers['negative'],
            symbol_to_var,
            logger,
            cell_type,
            "negative"
        )
        
        if len(positive_genes) > 0:
            sc.tl.score_genes(adata, positive_genes, score_name=f'{cell_type}_score_pos', use_raw=False)
        
        if len(negative_genes) > 0:
            sc.tl.score_genes(adata, negative_genes, score_name=f'{cell_type}_score_neg', use_raw=False)
        
        # Combined score
        if len(positive_genes) > 0 and len(negative_genes) > 0:
            adata.obs[f'{cell_type}_score'] = (
                adata.obs[f'{cell_type}_score_pos'] - 
                adata.obs[f'{cell_type}_score_neg']
            )
        elif len(positive_genes) > 0:
            adata.obs[f'{cell_type}_score'] = adata.obs[f'{cell_type}_score_pos']
        else:
            adata.obs[f'{cell_type}_score'] = 0

    if use_log_norm:
        adata.X = original_X
    
    # Assign cell type based on highest score
    score_cols = [col for col in adata.obs.columns 
                  if col.endswith('_score') and not col.endswith('_pos') and not col.endswith('_neg')]
    
    if len(score_cols) > 0:
        adata.obs['predicted_cell_type'] = (
            adata.obs[score_cols].idxmax(axis=1).str.replace('_score', '')
        )
        
        # Filter low-confidence annotations
        max_scores = adata.obs[score_cols].max(axis=1)
        adata.obs.loc[max_scores < 0.1, 'predicted_cell_type'] = 'Unknown'
    else:
        adata.obs['predicted_cell_type'] = 'Unknown'

    adata.obs['predicted_cell_type'] = adata.obs['predicted_cell_type'].astype(str)
    
    # Also use reference-based annotation
    adata = reference_based_annotation(adata, cell_type_markers)
    
    logger.info("Cell type distribution:")
    logger.info(adata.obs['cell_type_annotation'].value_counts())
    
    return adata


def reference_based_annotation(adata, cell_type_markers):
    """
    Reference-based cell type annotation using cosine similarity
    Query annotation using correlation with known transcriptomes
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    cell_type_markers : dict
        Dictionary of cell type markers
        
    Returns
    -------
    ad.AnnData
        AnnData object with reference-based annotations
    """
    logger = setup_logger()
    logger.info("Performing reference-based annotation using cosine similarity...")
    
    # Create reference expression profiles for each cell type
    # Match user's approach: reference_profiles[cell_type] = adata[:, valid_markers].X.mean(axis=0)
    reference_profiles = {}
    
    for cell_type, markers in cell_type_markers.items():
        positive_markers = [g for g in markers['positive'] if g in adata.var_names]
        
        if len(positive_markers) == 0:
            continue
        
        # Create reference profile: mean expression of positive markers across all cells
        try:
            cell_subset = adata[:, positive_markers]
            if hasattr(cell_subset.X, 'toarray'):
                marker_expr = cell_subset.X.toarray()
            else:
                marker_expr = cell_subset.X
            
            # Mean expression of each marker gene across all cells (axis=0 means across cells)
            reference_profiles[cell_type] = marker_expr.mean(axis=0)
        except (KeyError, IndexError) as e:
            logger.warning(f"Error creating reference profile for {cell_type}: {e}")
            continue
    
    if len(reference_profiles) == 0:
        logger.warning("No reference profiles created, falling back to marker-based scoring")
        adata.obs['cell_type_annotation'] = adata.obs.get('predicted_cell_type', 'Unknown').astype(str)
        return adata
    
    # Get full expression matrix for all cells
    if hasattr(adata.X, 'toarray'):
        X_full = adata.X.toarray()
    else:
        X_full = adata.X
    
    # Build reference array: each row is a reference profile for one cell type
    # Since different cell types may have different markers, we need to handle this
    # We'll use the union of all marker genes and pad with zeros for non-marker genes
    all_marker_genes = set()
    for markers in cell_type_markers.values():
        all_marker_genes.update([g for g in markers['positive'] if g in adata.var_names])
    all_marker_genes = sorted(list(all_marker_genes))
    
    if len(all_marker_genes) == 0:
        logger.warning("No marker genes found, falling back to marker-based scoring")
        adata.obs['cell_type_annotation'] = adata.obs.get('predicted_cell_type', 'Unknown').astype(str)
        return adata
    
    # Build reference profiles using full gene space (pad with zeros for non-marker genes)
    reference_list = []
    reference_names = []
    
    for cell_type, markers in cell_type_markers.items():
        if cell_type not in reference_profiles:
            continue
        
        positive_markers = [g for g in markers['positive'] if g in adata.var_names]
        if len(positive_markers) == 0:
            continue
        
        # Create reference profile vector for all genes (zeros for non-markers)
        ref_profile = np.zeros(X_full.shape[1])
        
        # Fill in marker gene positions with reference values
        for i, gene in enumerate(positive_markers):
            if gene in adata.var_names:
                gene_idx = adata.var_names.get_loc(gene)
                if i < len(reference_profiles[cell_type]):
                    ref_profile[gene_idx] = reference_profiles[cell_type][i]
        
        reference_list.append(ref_profile)
        reference_names.append(cell_type)
    
    if len(reference_list) == 0:
        logger.warning("No valid reference profiles, falling back to marker-based scoring")
        adata.obs['cell_type_annotation'] = adata.obs.get('predicted_cell_type', 'Unknown').astype(str)
        return adata
    
    # Convert to array: shape (n_cell_types, n_genes)
    reference_array = np.array(reference_list)
    
    # Calculate cosine similarity between cells and reference profiles
    # X_full: (n_cells, n_genes)
    # reference_array: (n_cell_types, n_genes)
    similarities = cosine_similarity(X_full, reference_array)
    
    # Create DataFrame with similarities
    similarities_df = pd.DataFrame(
        similarities,
        columns=reference_names,
        index=adata.obs_names
    )
    
    # Assign cell type based on highest similarity
    adata.obs['annotation_similarity'] = similarities_df.max(axis=1)
    adata.obs['cell_type_annotation'] = similarities_df.idxmax(axis=1)
    
    # Filter out low-confidence annotations (similarity < 0.3)
    low_confidence_mask = adata.obs['annotation_similarity'] < 0.3
    adata.obs.loc[low_confidence_mask, 'cell_type_annotation'] = 'Unknown'

    adata.obs['cell_type_annotation'] = adata.obs['cell_type_annotation'].astype(str)
    
    logger.info("Cell type annotation results:")
    logger.info(adata.obs['cell_type_annotation'].value_counts())
    
    return adata


def visualize_annotation(adata, config):
    """
    Generate visualization plots for cell type annotation
    Matches user's format: UMAP + dotplot in 1x2 layout
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData object
    config : dict
        Configuration dictionary
    """
    logger = setup_logger()
    logger.info("Generating annotation visualizations...")
    
    # Convert config markers to proper format (same as in annotate_cell_types)
    cell_type_markers = {}
    for key, value in config['cell_type_markers'].items():
        cell_type_name = key.replace('_', ' ')
        cell_type_markers[cell_type_name] = {
            'positive': value['positive'],
            'negative': value['negative']
        }
    
    # Create 1x2 subplot layout
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # UMAP colored by cell type
    sc.pl.umap(adata, color='cell_type_annotation', ax=axes[0], show=False, 
               legend_loc='on data')
    axes[0].set_title('Cell Type Annotation (scRNA-seq)')
    
    # Dotplot of marker genes
    symbol_to_var = _build_symbol_to_var_lookup(adata, config)
    marker_genes_plot = []
    for cell_type, markers in cell_type_markers.items():
        converted = _convert_markers(
            markers['positive'][:3],
            symbol_to_var,
            logger,
            cell_type,
            'positive',
        )
        marker_genes_plot.extend(converted)
    marker_genes_plot = list(dict.fromkeys(marker_genes_plot))  # preserve order
    
    if len(marker_genes_plot) > 0:
        sc.pl.dotplot(
            adata,
            marker_genes_plot,
            groupby='cell_type_annotation',
            ax=axes[1],
            show=False,
        )
        axes[1].set_title('Marker Genes Dotplot')
    else:
        axes[1].text(
            0.5,
            0.5,
            'No marker genes available',
            ha='center',
            va='center',
            transform=axes[1].transAxes,
        )
        axes[1].set_title('Marker Genes Dotplot')
    
    plt.tight_layout()
    
    output_path = Path(config['project_root']) / config['output']['figures_dir'] / 'cell_type_annotation.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved annotation plot to {output_path}")
    plt.close()


def annotate_cells(config_path="config/config.yaml", input_file=None):
    """
    Main cell annotation function
    
    Parameters
    ----------
    config_path : str
        Path to configuration file
    input_file : str, optional
        Path to preprocessed h5ad file. If None, uses default path.
        
    Returns
    -------
    ad.AnnData
        Annotated AnnData object
    """
    config = load_config(config_path)
    logger = setup_logger()
    
    logger.info("="*80)
    logger.info("MODULE 2: CELL TYPE ANNOTATION")
    logger.info("="*80)
    
    # Load preprocessed data
    if input_file is None:
        input_file = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_processed.h5ad'
    else:
        input_file = Path(input_file)
    
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    logger.info(f"Loading data from {input_file}")
    adata = safe_read_h5ad(input_file)
    
    # Normalize and scale
    adata = normalize_and_scale(adata, config)
    
    # Dimensionality reduction
    adata = dimensionality_reduction(adata, config)
    
    # Annotate cell types
    adata = annotate_cell_types(adata, config)
    
    # Visualize
    visualize_annotation(adata, config)
    
    # Save annotated data
    output_path = Path(config['project_root']) / 'data/processed/meningioma_scrnaseq_annotated.h5ad'
    adata.write(output_path)
    logger.info(f"Saved annotated data to {output_path}")
    
    return adata


if __name__ == "__main__":
    adata = annotate_cells()

