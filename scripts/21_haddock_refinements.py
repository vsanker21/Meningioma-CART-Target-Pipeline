"""
HADDOCK3 refinements: extended Phase 3, full Fab (H+L), longer MD, MM-GBSA rescoring.

Scientific protocol:
  - Extended targets: production HADDOCK3+OpenMM (1 ns) on top-12 conformation-ranked surface antigens
  - Full Fab: 3-molecule HADDOCK (antigen + 7JIC heavy + light as separate PDBs)
  - Longer MD: +4 ns OpenMM continuation from top-ranked post-1 ns pose (~5 ns total)
  - MM-GBSA: GBn2 implicit-solvent ΔG_bind = E_complex − E_antigen − E_fab (minimized)
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger
from scripts.utils.mmgbsa_openmm import best_post_md_pdb, compute_mmgbsa_wsl
from scripts.utils.openmm_extend_md import (
    DEFAULT_EXTEND_NS,
    antigen_ca_rmsd,
    extend_md_wsl,
    long_md_complete,
    long_md_metadata_path,
    long_md_output_pdb,
)

_mod_path = project_root / 'scripts' / '18_haddock_openmm_phase3_full.py'
_spec = importlib.util.spec_from_file_location('haddock18', _mod_path)
h18 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h18)

HADDOCK_COHORT = ['SLC7A2', 'DCN', 'ITGBL1', 'CD9', 'BST2', 'APP', 'EVI2A']
LONG_MD_TOP_N = 3


def _prune_run_dir(run_dir: Path) -> None:
    """Drop bulky intermediates after a successful run to limit disk use."""
    import shutil
    for name in ('1_rigidbody', '4_flexref', 'analysis'):
        p = run_dir / name
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
    omm = run_dir / '6_openmm'
    if omm.is_dir():
        for sub in ('intermediates', 'solvation_boxes', 'md_raw_output', 'pdbfixer', 'simulation_stats'):
            p = omm / sub
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)


def load_extended_targets(path: Path | None = None) -> list[str]:
    path = path or (
        project_root / 'results' / 'tables' / 'real_validation' / 'haddock_extended_targets.txt'
    )
    if path.exists():
        return [ln.strip() for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]
    return extended_dockable_targets()


def extended_dockable_targets(min_ecd: int = 50, top_n: int = 12) -> list[str]:
    config = load_config()
    vdir = project_root / config['output']['tables_dir'] / 'real_validation'
    conf = pd.read_csv(vdir / 'target_conformation_assessment.csv')
    mask = (
        (pd.to_numeric(conf['extracellular_length'], errors='coerce').fillna(0) >= min_ecd)
        & conf['top_epitope_patch_start'].notna()
        & conf['top_epitope_patch_end'].notna()
        & conf['is_surface'].fillna(False)
    )
    ranked = conf[mask].sort_values('conformation_score', ascending=False)
    return ranked.head(top_n)['gene_symbol'].tolist()


def extended_new_targets() -> list[str]:
    """Targets in extended list without a completed standard HADDOCK run."""
    all_ext = load_extended_targets()
    pending = []
    for gene in all_ext:
        run_dir = project_root / 'data' / 'haddock_runs' / gene / 'haddock_run'
        if h18._haddock_run_complete(run_dir):
            continue
        pending.append(gene)
    return pending


def _gpu_settings(config: dict) -> tuple[bool, int, int | None]:
    gpu_cfg = config.get('gpu', {})
    use_gpu = bool(gpu_cfg.get('enabled', True))
    cuda_device = int(gpu_cfg.get('cuda_device', 0))
    ncores = gpu_cfg.get('haddock_ncores')
    return use_gpu, cuda_device, int(ncores) if ncores is not None else None


def run_haddock_batch(
    genes: list[str],
    params: dict,
    logger,
    run_key_fn,
    full_fab: bool = False,
    resume: bool = False,
    assessment_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    config = load_config()
    use_gpu, cuda_device, ncores = _gpu_settings(config)
    vdir = project_root / config['output']['tables_dir'] / 'real_validation'
    if assessment_df is None:
        assessment_df = pd.read_csv(vdir / 'target_conformation_assessment.csv')

    h18.ensure_wsl_symlink(logger)
    rows = []
    for gene in genes:
        logger.info(f'\n=== {gene} (full_fab={full_fab}) ===')
        row = assessment_df[assessment_df['gene_symbol'] == gene]
        if row.empty:
            rows.append({'gene_symbol': gene, 'status': 'not_in_assessment'})
            continue
        result = h18.prepare_and_run_target(
            gene,
            row.iloc[0],
            params,
            logger,
            resume=resume,
            use_gpu=use_gpu,
            cuda_device=cuda_device,
            openmm_ncores=ncores,
            run_key=run_key_fn(gene),
            full_fab=full_fab,
        )
        rows.append(result)
        logger.info(f"  -> {result.get('status')} score={result.get('haddock_score')}")
        if result.get('status') == 'completed' and result.get('haddock_run_dir'):
            _prune_run_dir(Path(result['haddock_run_dir']))
    return pd.DataFrame(rows)


def run_extended_phase3(resume: bool = False) -> pd.DataFrame:
    logger = setup_logger()
    genes = extended_new_targets()
    logger.info(f'Extended Phase 3 — pending targets ({len(genes)}): {genes}')
    if not genes:
        logger.info('All extended targets already complete.')
        return pd.DataFrame()
    df = run_haddock_batch(
        genes, h18.FULL_CFG, logger,
        run_key_fn=lambda g: g,
        full_fab=False,
        resume=resume,
    )
    _save_results(df, 'haddock_openmm_phase3_extended.csv')
    return df


def fullfab_pending(genes: list[str] | None = None) -> list[str]:
    """Genes without a completed 3-molecule Full Fab HADDOCK run."""
    genes = genes or HADDOCK_COHORT
    pending = []
    for gene in genes:
        run_dir = project_root / 'data' / 'haddock_runs' / f'{gene}_fullFab' / 'haddock_run'
        if h18._haddock_run_complete(run_dir):
            continue
        pending.append(gene)
    return pending


def run_full_fab(resume: bool = False, genes: list[str] | None = None) -> pd.DataFrame:
    logger = setup_logger()
    genes = genes or fullfab_pending()
    if not genes:
        logger.info('All Full Fab targets already complete.')
        return pd.DataFrame()
    logger.info(f'Full Fab H+L Phase 3 (3-molecule) — targets ({len(genes)}): {genes}')
    df = run_haddock_batch(
        genes, h18.FULL_FAB_CFG, logger,
        run_key_fn=lambda g: f'{g}_fullFab',
        full_fab=True,
        resume=resume,
    )
    _save_results(df, 'haddock_fullfab_phase3.csv')
    return df


def _top_haddock_genes(n: int = LONG_MD_TOP_N) -> list[str]:
    config = load_config()
    vdir = project_root / config['output']['tables_dir'] / 'real_validation'
    haddock_csv = vdir / 'haddock_openmm_phase3_full.csv'
    if haddock_csv.exists():
        scores = pd.read_csv(haddock_csv)
        completed = scores[scores['status'] == 'completed'].copy()
        completed['haddock_score'] = pd.to_numeric(completed['haddock_score'], errors='coerce')
        return completed.sort_values('haddock_score').head(n)['gene_symbol'].tolist()
    return ['BST2', 'ITGBL1', 'CD9']


def run_longer_md(resume: bool = False) -> pd.DataFrame:
    """
    Extend explicit-solvent MD from Phase 3 top pose (+4 ns → ~5 ns cumulative).

    Does not re-run HADDOCK (avoids disk blow-up and WSL instability).
    """
    logger = setup_logger()
    top_genes = _top_haddock_genes()
    logger.info(
        f'Longer MD continuation (+{DEFAULT_EXTEND_NS} ns, top {LONG_MD_TOP_N}): {top_genes}'
    )

    rows = []
    for gene in top_genes:
        src = best_post_md_pdb(project_root / 'data' / 'haddock_runs' / gene / 'haddock_run')
        out_pdb = long_md_output_pdb(gene)
        if resume and long_md_complete(gene):
            logger.info(f'  {gene}: already extended -> {out_pdb}')
            meta = {}
            meta_path = long_md_metadata_path(gene)
            if meta_path.exists():
                import json
                meta = json.loads(meta_path.read_text(encoding='utf-8'))
            rows.append({
                'gene_symbol': gene,
                'status': 'completed',
                'input_pdb': str(src) if src else '',
                'output_pdb': str(out_pdb),
                'extend_ns': meta.get('extend_ns', DEFAULT_EXTEND_NS),
                'cumulative_ns_approx': meta.get('cumulative_ns_approx', 1.0 + DEFAULT_EXTEND_NS),
                'method': meta.get('method', 'OpenMM_explicit_TIP3P_continuation'),
            })
            continue

        if src is None:
            logger.warning(f'  {gene}: no post-MD source structure')
            rows.append({'gene_symbol': gene, 'status': 'no_source_pdb'})
            continue

        logger.info(f'  {gene}: extending MD from {src.name}')
        meta = extend_md_wsl(src, gene)
        rmsd = None
        if meta.get('status') == 'completed' and out_pdb.exists():
            rmsd = antigen_ca_rmsd(src, out_pdb)
        rows.append({
            'gene_symbol': gene,
            'status': meta.get('status', 'failed'),
            'input_pdb': str(src),
            'output_pdb': str(out_pdb) if out_pdb.exists() else '',
            'extend_ns': meta.get('extend_ns', DEFAULT_EXTEND_NS),
            'cumulative_ns_approx': meta.get('cumulative_ns_approx'),
            'platform': meta.get('platform'),
            'antigen_ca_rmsd_pre_to_post_A': rmsd,
            'method': meta.get('method'),
            'error': meta.get('error'),
        })
        logger.info(f"  -> {meta.get('status')} RMSD={rmsd}")

    df = pd.DataFrame(rows)
    _save_results(df, 'haddock_longmd_phase3.csv')
    return df


def _save_results(df: pd.DataFrame, filename: str) -> None:
    if df.empty:
        return
    config = load_config()
    out = project_root / config['output']['tables_dir'] / 'real_validation' / filename
    df.to_csv(out, index=False)
    setup_logger().info(f'Saved: {out}')


def collect_all_variants() -> pd.DataFrame:
    """Merge scores from standard, extended, fullFab, and longMD runs."""
    logger = setup_logger()
    config = load_config()
    vdir = project_root / config['output']['tables_dir'] / 'real_validation'
    conf = pd.read_csv(vdir / 'target_conformation_assessment.csv')

    specs = [
        ('standard', lambda g: g),
        ('extended', lambda g: g),
        ('fullFab', lambda g: f'{g}_fullFab'),
        ('longMD', lambda g: f'{g}_longMD'),
    ]
    rows = []
    gene_sets = set()
    for csv_name in (
        'haddock_openmm_phase3_full.csv',
        'haddock_openmm_phase3_extended.csv',
        'haddock_fullfab_phase3.csv',
        'haddock_longmd_phase3.csv',
    ):
        p = vdir / csv_name
        if p.exists():
            for g in pd.read_csv(p)['gene_symbol'].dropna():
                gene_sets.add(g)

    all_genes = sorted(gene_sets) if gene_sets else HADDOCK_COHORT

    for variant, key_fn in specs:
        for gene in all_genes:
            if variant == 'extended' and gene not in load_extended_targets():
                continue
            if variant == 'fullFab' and gene not in HADDOCK_COHORT:
                continue
            if variant == 'longMD':
                if not long_md_complete(gene):
                    continue
                run_key = key_fn(gene)
            elif variant == 'standard':
                run_key = gene
            else:
                run_key = key_fn(gene) if variant != 'extended' else gene

            if variant == 'longMD':
                row = conf[conf['gene_symbol'] == gene]
                uniprot = row.iloc[0]['uniprot_id'] if not row.empty else ''
                rows.append({
                    'gene_symbol': gene,
                    'run_variant': variant,
                    'run_key': run_key,
                    'uniprot_id': uniprot,
                    'status': 'completed',
                    'haddock_run_dir': str(long_md_output_pdb(gene)),
                    'haddock_score': None,
                    'notes': 'OpenMM continuation MD (~5 ns cumulative)',
                })
                continue

            run_dir = project_root / 'data' / 'haddock_runs' / run_key / 'haddock_run'
            if not run_dir.exists():
                continue
            complete = h18._haddock_run_complete(run_dir)
            scores = h18.parse_caprieval_scores(run_dir)
            row = conf[conf['gene_symbol'] == gene]
            uniprot = row.iloc[0]['uniprot_id'] if not row.empty else ''
            rows.append({
                'gene_symbol': gene,
                'run_variant': variant,
                'run_key': run_key,
                'uniprot_id': uniprot,
                'status': 'completed' if complete and scores.get('haddock_score') else 'in_progress',
                'haddock_run_dir': str(run_dir),
                **scores,
            })
    out_df = pd.DataFrame(rows)
    out_path = vdir / 'haddock_all_variants_summary.csv'
    out_df.to_csv(out_path, index=False)
    logger.info(f'Collected {len(out_df)} variant runs -> {out_path}')
    return out_df


def run_mmgbsa_rescore(
    include_extended: bool = True,
    include_fullfab: bool = True,
    include_longmd: bool = True,
) -> pd.DataFrame:
    """MM-GBSA on all completed post-MD complexes."""
    logger = setup_logger()
    config = load_config()
    vdir = project_root / config['output']['tables_dir'] / 'real_validation'

    jobs: list[tuple[str, str, Path, tuple[str, ...]]] = []

    for gene in HADDOCK_COHORT:
        pdb = best_post_md_pdb(project_root / 'data' / 'haddock_runs' / gene / 'haddock_run')
        if pdb:
            jobs.append((gene, 'standard_H_only', pdb, ('B',)))

    if include_extended:
        for gene in load_extended_targets():
            pdb = best_post_md_pdb(
                project_root / 'data' / 'haddock_runs' / gene / 'haddock_run',
            )
            if pdb:
                jobs.append((gene, 'extended', pdb, ('B',)))

    if include_fullfab:
        for gene in HADDOCK_COHORT:
            run_dir = project_root / 'data' / 'haddock_runs' / f'{gene}_fullFab' / 'haddock_run'
            pdb = best_post_md_pdb(run_dir)
            if pdb:
                jobs.append((gene, 'fullFab_HL', pdb, ('B', 'C')))

    if include_longmd:
        for gene in HADDOCK_COHORT:
            pdb = long_md_output_pdb(gene)
            if pdb.exists():
                jobs.append((gene, 'longMD_5ns_total', pdb, ('B',)))

    rows = []
    ref_metrics_path = vdir / 'docking_reference_independent_metrics.csv'
    ref_df = pd.read_csv(ref_metrics_path) if ref_metrics_path.exists() else pd.DataFrame()

    for gene, variant, pdb, fab_chains in jobs:
        logger.info(f'MM-GBSA: {gene} ({variant})')
        res = compute_mmgbsa_wsl(pdb, antigen_chains=('A',), fab_chains=fab_chains)
        if res is None:
            continue
        iface_res = None
        if not ref_df.empty and gene in ref_df['gene_symbol'].values:
            iface_res = ref_df.loc[ref_df['gene_symbol'] == gene, 'antigen_interface_residues'].iloc[0]
        delta = res.get('delta_g_bind_kcal_mol')
        delta_norm = (
            float(delta) / float(iface_res)
            if delta is not None and iface_res and float(iface_res) > 0
            else None
        )
        rows.append({
            'gene_symbol': gene,
            'run_variant': variant,
            'pdb_model': str(pdb),
            'antigen_interface_residues': iface_res,
            'delta_g_bind_per_iface_res_kcal_mol': delta_norm,
            **{k: res.get(k) for k in (
                'e_complex_kcal_mol', 'e_antigen_kcal_mol', 'e_fab_kcal_mol',
                'delta_g_bind_kcal_mol', 'method', 'platform', 'error',
            )},
            'notes': (
                'Relative ranking proxy; not absolute ΔG. GBn2 single-point minimization. '
                'Use delta_g_bind_per_iface_res for cross-target comparison.'
            ),
        })
        if res.get('delta_g_bind_kcal_mol') is not None:
            logger.info(f"  ΔG_bind = {res['delta_g_bind_kcal_mol']:.2f} kcal/mol")
        elif res.get('error'):
            logger.warning(f"  MM-GBSA error: {res['error'][:200]}")

    out_df = pd.DataFrame(rows)
    out_path = vdir / 'haddock_mmgbsa_rescore.csv'
    out_df.to_csv(out_path, index=False)
    logger.info(f'Saved MM-GBSA: {out_path} ({len(out_df)} models)')
    return out_df


def run_all_refinements(resume: bool = False, skip_haddock: bool = False) -> None:
    logger = setup_logger()
    if skip_haddock:
        run_mmgbsa_rescore()
        collect_all_variants()
        return

    run_extended_phase3(resume=resume)
    run_full_fab(resume=resume)
    run_longer_md(resume=resume)
    collect_all_variants()
    run_mmgbsa_rescore()


def main():
    parser = argparse.ArgumentParser(description='HADDOCK refinements orchestrator')
    parser.add_argument('--extended', action='store_true', help='Run extended Phase 3 targets')
    parser.add_argument('--full-fab', action='store_true', help='Run full Fab H+L HADDOCK')
    parser.add_argument('--long-md', action='store_true', help='Run 5 ns longer MD on top-3')
    parser.add_argument('--mmgbsa', action='store_true', help='MM-GBSA rescoring only')
    parser.add_argument('--all', action='store_true', help='Run full refinement pipeline')
    parser.add_argument('--collect', action='store_true', help='Collect all variant scores')
    parser.add_argument('--resume', action='store_true', help='Resume completed runs')
    parser.add_argument('--genes', nargs='+', default=None, help='Subset for --full-fab')
    parser.add_argument('--extend-ns', type=float, default=None, help='Override MD extension length (ns)')
    args = parser.parse_args()

    if args.extend_ns is not None:
        import scripts.utils.openmm_extend_md as omm
        omm.DEFAULT_EXTEND_NS = args.extend_ns

    if args.all:
        run_all_refinements(resume=args.resume)
    elif args.extended:
        run_extended_phase3(resume=args.resume)
    elif args.full_fab:
        run_full_fab(resume=args.resume, genes=args.genes)
    elif args.long_md:
        run_longer_md(resume=args.resume)
    elif args.mmgbsa:
        run_mmgbsa_rescore()
    elif args.collect:
        collect_all_variants()
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
