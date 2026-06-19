"""Collect HADDOCK3+OpenMM scores from completed run directories."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

_mod_path = project_root / 'scripts' / '18_haddock_openmm_phase3_full.py'
_spec = importlib.util.spec_from_file_location('haddock_phase3', _mod_path)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)
parse_caprieval_scores = mod.parse_caprieval_scores
_haddock_run_complete = mod._haddock_run_complete


def collect(genes: list[str] | None = None, config_path: str = 'config/config.yaml'):
    logger = setup_logger()
    config = load_config(config_path)
    validation_dir = project_root / config['output']['tables_dir'] / 'real_validation'
    conf_path = validation_dir / 'target_conformation_assessment.csv'
    assessment_df = pd.read_csv(conf_path)

    genes = genes or [
        'SLC7A2', 'DCN', 'ITGBL1', 'CD9', 'BST2', 'APP', 'EVI2A',
    ]
    rows = []
    for gene in genes:
        run_dir = project_root / 'data' / 'haddock_runs' / gene / 'haddock_run'
        row = assessment_df[assessment_df['gene_symbol'] == gene]
        uniprot = row.iloc[0]['uniprot_id'] if not row.empty else ''
        if not run_dir.exists():
            rows.append({'gene_symbol': gene, 'status': 'no_run_dir'})
            continue
        complete = _haddock_run_complete(run_dir)
        scores = parse_caprieval_scores(run_dir)
        status = 'completed' if complete and scores.get('haddock_score') is not None else 'in_progress'
        rows.append({
            'gene_symbol': gene,
            'uniprot_id': uniprot,
            'status': status,
            'haddock_run_dir': str(run_dir),
            **scores,
            'docking_method': 'HADDOCK3+OpenMM',
        })
        logger.info(f'{gene}: {status} score={scores.get("haddock_score")}')

    out_df = pd.DataFrame(rows)
    out_path = validation_dir / 'haddock_openmm_phase3_full.csv'
    out_df.to_csv(out_path, index=False)
    logger.info(f'Saved: {out_path}')
    return out_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--genes', nargs='+', default=None)
    parser.add_argument('--config', default='config/config.yaml')
    args = parser.parse_args()
    collect(genes=args.genes, config_path=args.config)


if __name__ == '__main__':
    main()
