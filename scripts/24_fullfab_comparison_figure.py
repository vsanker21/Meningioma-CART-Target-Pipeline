"""
Grouped comparison: H-only vs Full Fab H+L HADDOCK flexref scores (cohort antigens).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

COHORT_GENES = ['SLC7A2', 'DCN', 'ITGBL1', 'CD9', 'BST2', 'APP', 'EVI2A']


def _load_scores(validation_dir: Path) -> pd.DataFrame:
    h_only = pd.read_csv(validation_dir / 'haddock_openmm_phase3_full.csv')
    fullfab = pd.read_csv(validation_dir / 'haddock_fullfab_phase3.csv')
    h = h_only[h_only['gene_symbol'].isin(COHORT_GENES)][['gene_symbol', 'haddock_score']].rename(
        columns={'haddock_score': 'h_only_score'},
    )
    f = fullfab[fullfab['gene_symbol'].isin(COHORT_GENES)][['gene_symbol', 'haddock_score']].rename(
        columns={'haddock_score': 'fullfab_score'},
    )
    df = h.merge(f, on='gene_symbol', how='inner')
    df['h_only_score'] = pd.to_numeric(df['h_only_score'], errors='coerce')
    df['fullfab_score'] = pd.to_numeric(df['fullfab_score'], errors='coerce')
    df['delta'] = df['fullfab_score'] - df['h_only_score']
    return df.sort_values('fullfab_score')


def create_fullfab_comparison_figure(
    output_path: Path | None = None,
    dpi: int = 300,
) -> Path:
    config = load_config()
    validation_dir = project_root / config['output']['tables_dir'] / 'real_validation'
    df = _load_scores(validation_dir)

    output_path = output_path or (
        project_root / 'results' / 'figures' / 'figure_haddock_fullfab_comparison.png'
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    genes = df['gene_symbol'].tolist()
    x = np.arange(len(genes))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars_h = ax.bar(
        x - width / 2, df['h_only_score'], width,
        label='H-only (7JIC heavy)', color='#4C78A8', edgecolor='white',
    )
    bars_f = ax.bar(
        x + width / 2, df['fullfab_score'], width,
        label='Full Fab H+L (7JIC H + L)', color='#54A24B', edgecolor='white',
    )

    ax.axhline(-50, color='#888888', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.text(len(genes) - 0.5, -48, 'High readiness threshold (−50)', fontsize=8, color='#666666')

    for i, (_, row) in enumerate(df.iterrows()):
        delta = row['delta']
        y = min(row['h_only_score'], row['fullfab_score']) - 12
        sign = '↓' if delta < 0 else '↑'
        ax.text(
            x[i], y, f'{sign}{abs(delta):.0f}',
            ha='center', va='top', fontsize=8, color='#333333',
        )

    ax.set_xticks(x)
    ax.set_xticklabels(genes, fontweight='bold')
    ax.set_ylabel('HADDOCK flexref score (more negative = better)')
    ax.set_title(
        'H-only vs Full Fab H+L docking scores\n'
        'HADDOCK3 + OpenMM Phase 3 cohort (generic 7JIC surrogate)',
        fontweight='bold',
    )
    ax.legend(loc='lower left')
    ax.grid(axis='y', alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=None)
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    logger = setup_logger()
    out = create_fullfab_comparison_figure(
        output_path=Path(args.output) if args.output else None,
        dpi=args.dpi,
    )
    logger.info(f'Saved: {out}')


if __name__ == '__main__':
    main()
