"""
Finalize structural validation: collect all HADDOCK runs, merge tables,
composite ranking, reference-independent metrics, figures, Layer 1, manuscript.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

HADDOCK_GENES = ['SLC7A2', 'DCN', 'ITGBL1', 'CD9', 'BST2', 'APP', 'EVI2A']


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def merge_docking_assessment(validation_dir: Path, haddock_df: pd.DataFrame) -> None:
    dock_path = validation_dir / 'target_docking_assessment.csv'
    if dock_path.exists():
        dock = pd.read_csv(dock_path)
    else:
        dock = pd.DataFrame(columns=['gene_symbol'])

    for _, r in haddock_df.iterrows():
        if r.get('status') != 'completed':
            continue
        mask = dock['gene_symbol'] == r['gene_symbol']
        if not mask.any():
            dock = pd.concat([dock, pd.DataFrame([{'gene_symbol': r['gene_symbol']}])], ignore_index=True)
            mask = dock['gene_symbol'] == r['gene_symbol']
        dock.loc[mask, 'haddock_score'] = r.get('haddock_score')
        dock.loc[mask, 'haddock_dockq'] = r.get('dockq')
        dock.loc[mask, 'haddock_fnat'] = r.get('fnat')
        dock.loc[mask, 'docking_method'] = 'HADDOCK3+OpenMM'
        dock.loc[mask, 'docking_readiness'] = (
            'High' if pd.notna(r.get('haddock_score')) and float(r['haddock_score']) < -50 else 'Moderate'
        )
    dock.to_csv(dock_path, index=False)


def main():
    logger = setup_logger()
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-validation', action='store_true')
    parser.add_argument('--skip-manuscript', action='store_true')
    args = parser.parse_args()

    config = load_config()
    vdir = project_root / config['output']['tables_dir'] / 'real_validation'

    collect = _load_mod('collect', project_root / 'scripts' / 'collect_haddock_results.py')
    haddock_df = collect.collect(genes=HADDOCK_GENES)
    merge_docking_assessment(vdir, haddock_df)

    subprocess.run([
        sys.executable,
        str(project_root / 'scripts' / '22_reference_independent_docking_metrics.py'),
        '--genes', *HADDOCK_GENES,
    ], check=True, cwd=project_root)

    comp = _load_mod('comp20', project_root / 'scripts' / '20_structural_composite_ranking.py')
    ranking = comp.compute_structural_composite()
    logger.info('Top 7 structural composite (HADDOCK cohort):')
    haddock_ranked = ranking[ranking['haddock_validated'] == True].head(7)  # noqa: E712
    for _, r in haddock_ranked.iterrows():
        logger.info(
            f"  {r['gene_symbol']}: {r['structural_composite_score']:.3f} "
            f"(conf={r['conformation_score']:.2f}, haddock={r.get('haddock_score_merged', r.get('haddock_score'))})"
        )

    fig19 = _load_mod('fig19', project_root / 'scripts' / '19_haddock_complex_figure.py')
    fig19.create_haddock_complex_figure(genes=HADDOCK_GENES)
    fig19.create_fullfab_complex_figure(genes=HADDOCK_GENES)

    fig24 = _load_mod('fig24', project_root / 'scripts' / '24_fullfab_comparison_figure.py')
    fig24.create_fullfab_comparison_figure()

    conf = pd.read_csv(vdir / 'target_conformation_assessment.csv')
    dock = pd.read_csv(vdir / 'target_docking_assessment.csv')
    m17 = _load_mod('m17', project_root / 'scripts' / '17_target_conformation_assessment.py')
    m17.create_conformation_figure(
        conf, dock, project_root / 'results' / 'figures' / 'figure_target_conformation_assessment.png',
    )

    if not args.skip_validation:
        subprocess.run([
            sys.executable, str(project_root / 'complete_all_validation_layers.py'),
        ], check=True, cwd=project_root)

    if not args.skip_manuscript:
        subprocess.run([
            sys.executable, str(project_root / 'scripts' / 'add_conformation_to_manuscript.py'),
        ], check=True, cwd=project_root)
        subprocess.run([
            sys.executable, str(project_root / 'scripts' / 'patch_cross_dataset_wording.py'),
            '--in-place',
        ], check=True, cwd=project_root)

    logger.info('Structural validation finalization complete.')


if __name__ == '__main__':
    main()
