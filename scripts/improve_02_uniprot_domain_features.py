"""
Add Protein Domain Features from UniProt API
Queries UniProt for extracellular domains, signal peptides, and other domain information
"""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from tqdm import tqdm

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.uniprot_topology import batch_uniprot_features, get_uniprot_features


FEATURE_COLUMNS = [
    'gene_symbol',
    'uniprot_id',
    'has_signal_peptide',
    'extracellular_length',
    'intracellular_length',
    'glycosylation_sites',
    'disulfide_bonds',
    'ecd_residue_ranges_str',
    'is_secreted',
    'is_membrane',
    'protein_name',
]


def add_uniprot_features(ranked_targets, config):
    """
    Add UniProt domain features to ranked targets
    """
    logger = setup_logger()
    logger.info("=" * 80)
    logger.info("ADDING UNIPROT DOMAIN FEATURES")
    logger.info("=" * 80)

    if 'gene_symbol' not in ranked_targets.columns:
        logger.error("gene_symbol column not found in ranked targets")
        return ranked_targets

    uniprot_cache_file = project_root / 'data' / 'external' / 'uniprot_features_cache.csv'
    uniprot_cache_file.parent.mkdir(parents=True, exist_ok=True)

    cache = {}
    if uniprot_cache_file.exists():
        try:
            cache_df = pd.read_csv(uniprot_cache_file)
            cache = {
                row['gene_symbol']: row.to_dict()
                for _, row in cache_df.iterrows()
            }
            logger.info(f"Loaded {len(cache)} cached UniProt features")
        except Exception:
            pass

    gene_symbols = ranked_targets['gene_symbol'].dropna().unique().tolist()
    logger.info(f"Processing {len(gene_symbols)} unique gene symbols")

    new_features = []
    failed = []

    for gene_symbol in tqdm(gene_symbols, desc="Querying UniProt"):
        if gene_symbol in cache and cache[gene_symbol].get('extracellular_length', 0) > 0:
            new_features.append(cache[gene_symbol])
            continue

        features = get_uniprot_features(gene_symbol)
        if features:
            row = {k: features.get(k) for k in FEATURE_COLUMNS if k != 'gene_symbol'}
            row['gene_symbol'] = gene_symbol
            row['has_signal_peptide'] = int(bool(row.get('has_signal_peptide')))
            new_features.append(row)
            cache[gene_symbol] = row
        else:
            failed.append(gene_symbol)
            row = {
                'gene_symbol': gene_symbol,
                'uniprot_id': None,
                'has_signal_peptide': 0,
                'extracellular_length': 0,
                'intracellular_length': 0,
                'glycosylation_sites': 0,
                'disulfide_bonds': 0,
                'ecd_residue_ranges_str': '',
                'is_secreted': False,
                'is_membrane': False,
                'protein_name': '',
            }
            new_features.append(row)
            cache[gene_symbol] = row

    if new_features:
        cache_df = pd.DataFrame(new_features)
        cache_df.to_csv(uniprot_cache_file, index=False)
        logger.info(f"Saved UniProt features cache: {uniprot_cache_file}")

    if failed:
        logger.warning(f"Failed to get UniProt data for {len(failed)} genes: {failed[:10]}")

    features_df = pd.DataFrame(new_features)
    merge_cols = [c for c in FEATURE_COLUMNS if c in features_df.columns]

    for col in merge_cols:
        if col != 'gene_symbol' and col in ranked_targets.columns:
            ranked_targets = ranked_targets.drop(columns=[col])

    ranked_targets = ranked_targets.merge(
        features_df[merge_cols],
        on='gene_symbol',
        how='left',
    )

    for col in merge_cols:
        if col == 'gene_symbol':
            continue
        if col == 'has_signal_peptide':
            ranked_targets[col] = ranked_targets[col].fillna(0).astype(int)
        elif col in ('is_secreted', 'is_membrane'):
            ranked_targets[col] = ranked_targets[col].fillna(False)
        elif col in ('ecd_residue_ranges_str', 'protein_name'):
            ranked_targets[col] = ranked_targets[col].fillna('')
        else:
            ranked_targets[col] = ranked_targets[col].fillna(0)

    logger.info(f"Added UniProt features: {merge_cols}")
    logger.info(f"  Signal peptides: {ranked_targets['has_signal_peptide'].sum()}")
    logger.info(
        f"  Mean extracellular length: {ranked_targets['extracellular_length'].mean():.1f}"
    )
    logger.info(
        f"  Targets with ECD > 50 aa: "
        f"{(ranked_targets['extracellular_length'] > 50).sum()}"
    )
    logger.info(
        f"  Mean glycosylation sites: {ranked_targets['glycosylation_sites'].mean():.1f}"
    )

    return ranked_targets


if __name__ == "__main__":
    config = load_config()
    tables_dir = Path(config['output']['tables_dir'])
    ranked_file = project_root / tables_dir / 'ranked_car_t_targets.csv'

    if ranked_file.exists():
        ranked_targets = pd.read_csv(ranked_file)
        ranked_targets = add_uniprot_features(ranked_targets, config)
        ranked_targets.to_csv(ranked_file, index=False)

        pathway_file = project_root / tables_dir / 'ranked_car_t_targets_pathway_annotated.csv'
        if pathway_file.exists():
            pathway_df = pd.read_csv(pathway_file)
            pathway_df = add_uniprot_features(pathway_df, config)
            pathway_df.to_csv(pathway_file, index=False)

        print("\n[OK] Updated ranked targets with UniProt features")
    else:
        print(f"Ranked targets file not found: {ranked_file}")
