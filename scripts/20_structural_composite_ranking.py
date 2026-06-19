"""
ECD accessibility ranking from AlphaFold conformation scores.

NOTE: Generic anti-CD19 Fab HADDOCK scores are NOT used for target prioritisation
(see scripts/25_scientific_validity_corrections.py). HADDOCK outputs are retained
for exploratory epitope geometry only. Ranking uses conformation_score only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

READINESS_MAP = {'High': 1.0, 'Moderate': 0.6, 'Low': 0.2}
HADDOCK_COHORT = ['SLC7A2', 'DCN', 'ITGBL1', 'CD9', 'BST2', 'APP', 'EVI2A']


def _load_haddock_variant_scores(validation_dir: Path) -> pd.DataFrame:
    """Load H-only, extended, and fullFab scores; pick variant per gene."""
    variant_files = [
        ('H_only', validation_dir / 'haddock_openmm_phase3_full.csv'),
        ('extended', validation_dir / 'haddock_openmm_phase3_extended.csv'),
        ('fullFab_HL', validation_dir / 'haddock_fullfab_phase3.csv'),
    ]
    by_gene: dict[str, dict[str, float]] = {}
    for variant, path in variant_files:
        if not path.exists():
            continue
        sub = pd.read_csv(path)
        sub = sub[sub.get('status', 'completed') == 'completed']
        for _, row in sub.iterrows():
            gene = row['gene_symbol']
            score = pd.to_numeric(row.get('haddock_score'), errors='coerce')
            if pd.isna(score):
                continue
            by_gene.setdefault(gene, {})[variant] = float(score)

    rows = []
    for gene, scores in by_gene.items():
        h_only = scores.get('H_only')
        extended = scores.get('extended')
        fullfab = scores.get('fullFab_HL')
        if gene in HADDOCK_COHORT and fullfab is not None:
            merged, variant = fullfab, 'fullFab_HL'
        elif extended is not None:
            merged, variant = extended, 'extended'
        elif h_only is not None:
            merged, variant = h_only, 'H_only'
        else:
            continue
        rows.append({
            'gene_symbol': gene,
            'haddock_score_h_only': h_only,
            'haddock_score_extended': extended,
            'haddock_score_fullfab': fullfab,
            'haddock_score_merged': merged,
            'haddock_variant_used': variant,
        })
    return pd.DataFrame(rows)


def _normalize_series(s: pd.Series, invert: bool = False) -> pd.Series:
    s = pd.to_numeric(s, errors='coerce')
    valid = s.dropna()
    if valid.empty:
        return pd.Series(0.5, index=s.index)
    lo, hi = valid.min(), valid.max()
    if hi - lo < 1e-9:
        out = pd.Series(0.5, index=s.index)
    else:
        out = (s - lo) / (hi - lo)
    if invert:
        out = 1.0 - out
    return out.fillna(0.0)


def compute_structural_composite(
    config_path: str = 'config/config.yaml',
) -> pd.DataFrame:
    config = load_config(config_path)
    validation_dir = project_root / config['output']['tables_dir'] / 'real_validation'

    conf = pd.read_csv(validation_dir / 'target_conformation_assessment.csv')
    dock = pd.read_csv(validation_dir / 'target_docking_assessment.csv')
    haddock_scores = _load_haddock_variant_scores(validation_dir)

    dock_cols = [c for c in [
        'gene_symbol', 'docking_readiness', 'haddock_score', 'haddock_dockq',
        'docking_method', 'epitope_peptide_11mer',
    ] if c in dock.columns]
    df = conf.merge(dock[dock_cols], on='gene_symbol', how='left', suffixes=('', '_dock'))
    if not haddock_scores.empty:
        df = df.merge(haddock_scores, on='gene_symbol', how='left', suffixes=('', '_hadd'))
        df['haddock_score_merged'] = df['haddock_score_merged'].combine_first(
            df.get('haddock_score', pd.Series(dtype=float))
        )
    else:
        df['haddock_score_merged'] = df.get('haddock_score', pd.Series(dtype=float))
    score_col = 'haddock_score_merged'

    conf_norm = _normalize_series(df['conformation_score'])
    if score_col:
        # More negative HADDOCK = better binding geometry in restrained docking
        haddock_norm = _normalize_series(df[score_col], invert=True)
    else:
        haddock_norm = pd.Series(0.0, index=df.index)

    readiness_col = 'docking_readiness' if 'docking_readiness' in df.columns else 'docking_readiness_dock'
    readiness = df.get(readiness_col, pd.Series(dtype=object)).map(READINESS_MAP).fillna(0.0)
    has_haddock = df[score_col].notna()
    # HADDOCK-validated targets default to High readiness
    readiness = readiness.where(~has_haddock, 1.0)
    has_ecd = pd.to_numeric(df['extracellular_length'], errors='coerce').fillna(0) > 0

    # Prioritisation uses ECD/conformation only; HADDOCK kept as exploratory column
    df['haddock_exploratory_norm'] = haddock_norm * has_haddock.astype(float)
    df['structural_composite_score'] = conf_norm
    # Penalize no ECD (e.g. FOXC1)
    df.loc[~has_ecd, 'structural_composite_score'] *= 0.1
    df['structural_composite_rank'] = (
        df['structural_composite_score'].rank(ascending=False, method='min').astype(int)
    )
    df['haddock_validated'] = has_haddock
    df = df.sort_values('structural_composite_score', ascending=False)

    out = validation_dir / 'structural_composite_ranking.csv'
    df.to_csv(out, index=False)
    return df


def main():
    logger = setup_logger()
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/config.yaml')
    args = parser.parse_args()
    df = compute_structural_composite(config_path=args.config)
    logger.info('Top structural composite targets:')
    cols = ['gene_symbol', 'structural_composite_score', 'conformation_score',
            'haddock_score_merged', 'haddock_score', 'docking_readiness', 'extracellular_length']
    cols = [c for c in cols if c in df.columns]
    for _, r in df.head(10)[cols].iterrows():
        logger.info(f"  {r['gene_symbol']}: composite={r['structural_composite_score']:.3f}")
    out = project_root / 'results' / 'tables' / 'real_validation' / 'structural_composite_ranking.csv'
    logger.info(f'Saved: {out}')


if __name__ == '__main__':
    main()
