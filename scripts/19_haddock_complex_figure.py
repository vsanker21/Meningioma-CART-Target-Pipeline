"""
Generate multi-panel figure of HADDOCK3+OpenMM antigen-Fab complexes.

Uses post-MD ensembles from openmm_output (best model per gene by flexref rank).
Renders Cα backbone projections (scientific overview, not publication ray-tracing).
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
from scripts.utils.mmgbsa_openmm import best_post_md_pdb

try:
    from Bio.PDB import PDBParser
    HAS_BIOPYTHON = True
except ImportError:
    HAS_BIOPYTHON = False

DEFAULT_GENES = ['BST2', 'ITGBL1', 'SLC7A2', 'CD9', 'APP', 'DCN', 'EVI2A']
HADDOCK_SCORES = {
    'BST2': -191.666,
    'ITGBL1': -188.961,
    'SLC7A2': -160.983,
    'CD9': -162.566,
    'APP': -144.374,
    'DCN': -131.172,
    'EVI2A': -119.003,
}


def _load_fullfab_scores() -> dict[str, float]:
    config = load_config()
    path = (
        project_root / config['output']['tables_dir']
        / 'real_validation' / 'haddock_fullfab_phase3.csv'
    )
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[df.get('status', 'completed') == 'completed']
    return {
        row['gene_symbol']: float(row['haddock_score'])
        for _, row in df.iterrows()
        if pd.notna(row.get('haddock_score'))
    }


def _best_openmm_pdb(gene: str) -> Path | None:
    run_dir = project_root / 'data' / 'haddock_runs' / gene / 'haddock_run'
    out_dir = run_dir / '6_openmm' / 'openmm_output'
    if not out_dir.exists():
        return None
    pdbs = sorted(out_dir.glob('*.pdb'))
    if not pdbs:
        return None
    # flexref_1 is top-ranked in all four completed runs
    preferred = out_dir / 'flexref_1_omm.pdb'
    return preferred if preferred.exists() else pdbs[0]


def _best_fullfab_pdb(gene: str) -> Path | None:
    run_dir = project_root / 'data' / 'haddock_runs' / f'{gene}_fullFab' / 'haddock_run'
    return best_post_md_pdb(run_dir)


def _chain_label(cid: str, full_fab: bool) -> str:
    if cid == 'A':
        return 'Antigen (epitope fragment)'
    if cid == 'B':
        return 'Fab heavy (7JIC)' if full_fab else 'Fab surrogate (7JIC H)'
    if cid == 'C':
        return 'Fab light (7JIC)'
    return f'Chain {cid}'


def _ca_coords_by_chain(pdb_path: Path) -> dict[str, np.ndarray]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('complex', str(pdb_path))
    chains: dict[str, list] = {}
    for model in structure:
        for chain in model:
            coords = [
                a.coord for res in chain if res.id[0] == ' '
                for a in res if a.name == 'CA'
            ]
            if coords:
                chains[chain.id] = np.array(coords)
    return chains


def _render_complex_panels(
    genes: list[str],
    pdb_fn,
    scores: dict[str, float],
    output_path: Path,
    *,
    full_fab: bool,
    suptitle: str,
    dpi: int,
) -> Path:
    if not HAS_BIOPYTHON:
        raise RuntimeError('Biopython required for PDB parsing')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(genes)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.atleast_1d(axes).flatten()
    colors = {'A': '#E45756', 'B': '#4C78A8', 'C': '#54A24B', 'D': '#F58518'}
    seen_labels: set[str] = set()

    for ax, gene in zip(axes, genes):
        pdb_path = pdb_fn(gene)
        if pdb_path is None:
            ax.text(0.5, 0.5, f'{gene}\n(no structure)', ha='center', va='center')
            ax.set_title(gene, fontweight='bold')
            ax.axis('off')
            continue

        chains = _ca_coords_by_chain(pdb_path)
        for cid in sorted(chains.keys()):
            pts = chains[cid]
            label = _chain_label(cid, full_fab)
            show_label = label if label not in seen_labels else None
            if show_label:
                seen_labels.add(label)
            ax.scatter(
                pts[:, 0], pts[:, 1],
                s=8, c=colors.get(cid, '#888888'),
                alpha=0.85, label=show_label, edgecolors='none',
            )
        ax.set_aspect('equal')
        ax.set_xlabel('x (Å)')
        ax.set_ylabel('y (Å)')
        score = scores.get(gene)
        subtitle = f'HADDOCK (flexref) {score:.1f}' if score is not None else 'post-MD ensemble'
        ax.set_title(f'{gene} — {subtitle}', fontweight='bold', fontsize=11)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(alpha=0.2)

    for ax in axes[len(genes):]:
        ax.axis('off')

    fig.suptitle(suptitle, fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return output_path


def create_haddock_complex_figure(
    genes: list[str] | None = None,
    output_path: Path | None = None,
    dpi: int = 300,
) -> Path:
    genes = genes or DEFAULT_GENES
    return _render_complex_panels(
        genes,
        _best_openmm_pdb,
        HADDOCK_SCORES,
        output_path or project_root / 'results' / 'figures' / 'figure_haddock_openmm_complexes.png',
        full_fab=False,
        suptitle=(
            'HADDOCK3 + OpenMM explicit-solvent antigen–Fab complexes\n'
            '(Cα projection; Fab = PDB 7JIC heavy chain surrogate)'
        ),
        dpi=dpi,
    )


def create_fullfab_complex_figure(
    genes: list[str] | None = None,
    output_path: Path | None = None,
    dpi: int = 300,
) -> Path:
    genes = genes or DEFAULT_GENES
    return _render_complex_panels(
        genes,
        _best_fullfab_pdb,
        _load_fullfab_scores(),
        output_path or project_root / 'results' / 'figures' / 'figure_haddock_fullfab_complexes.png',
        full_fab=True,
        suptitle=(
            'HADDOCK3 + OpenMM Full Fab H+L antigen–paratope complexes\n'
            '(Cα projection; 3-molecule: antigen + 7JIC heavy + light chains)'
        ),
        dpi=dpi,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--genes', nargs='+', default=DEFAULT_GENES)
    parser.add_argument('--output', default=None)
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--fullfab', action='store_true', help='Full Fab H+L 3-molecule complexes')
    args = parser.parse_args()
    logger = setup_logger()
    kwargs = dict(
        genes=args.genes,
        output_path=Path(args.output) if args.output else None,
        dpi=args.dpi,
    )
    out = create_fullfab_complex_figure(**kwargs) if args.fullfab else create_haddock_complex_figure(**kwargs)
    logger.info(f'Saved: {out}')


if __name__ == '__main__':
    main()
