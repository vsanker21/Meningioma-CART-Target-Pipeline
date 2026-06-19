"""
Phase 3 full: HADDOCK3 protein-protein docking + OpenMM explicit-solvent MD.

Runs HADDOCK3 inside WSL (.venv-haddock) because CNS/HADDOCK3 are Linux-native.
Prepares antigen ECD epitope fragments and Fab template (PDB 7JIC) per target.
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

try:
    from Bio.PDB import PDBIO, PDBParser, Select
    HAS_BIOPYTHON = True
except ImportError:
    HAS_BIOPYTHON = False

from scripts.utils.config_loader import load_config
from scripts.utils.logger import setup_logger

DEFAULT_GENES = ['SLC7A2', 'DCN', 'ITGBL1', 'CD9']
FAB_PDB = project_root / 'data' / 'external' / 'fab_templates' / '7JIC.pdb'
WSL_VENV = project_root / '.venv-haddock'
WSL_PROJECT = '/mnt/e/Meningioma CAR-T Cell Target'
# HADDOCK run_dir cannot contain spaces; use a no-space symlink in WSL home
WSL_LINK = '/home/vsanker/meningioma_cart_project'

# Quick vs production sampling
QUICK_CFG = {
    'rigidbody_sampling': 40,
    'flexref_sampling': 10,
    'seletop': 5,
    'openmm_simulation_timesteps': 50000,  # 100 ps
    'openmm_equilibration_timesteps': 2000,
    'solv_eq_timesteps': 500,
    'max_epitope_residues': 45,
}
FULL_CFG = {
    'rigidbody_sampling': 200,
    'flexref_sampling': 40,
    'seletop': 10,
    'openmm_simulation_timesteps': 500000,  # 1 ns
    'openmm_equilibration_timesteps': 10000,
    'solv_eq_timesteps': 2000,
    'max_epitope_residues': 45,
}
# Full Fab: 3-molecule docking (antigen + heavy + light); same sampling as production
FULL_FAB_CFG = {
    **FULL_CFG,
    'rigidbody_sampling': 200,
    'flexref_sampling': 40,
    'seletop': 5,  # 3-molecule OpenMM boxes are large; 5 poses balances rigor vs GPU RAM
}


def _quote_wsl(path: str) -> str:
    return "'" + path.replace("'", "'\\''") + "'"


def ensure_wsl_symlink(logger) -> None:
    """Create symlink without spaces for HADDOCK3 path validation."""
    cmd = f"ln -sfn {_quote_wsl(WSL_PROJECT)} {_quote_wsl(WSL_LINK)}"
    subprocess.run(['wsl', 'bash', '-lc', cmd], check=False, capture_output=True)
    logger.info(f'  WSL symlink: {WSL_LINK}')


def wsl_path(win_path: Path) -> str:
    """Map project file to no-space WSL symlink path for HADDOCK."""
    resolved = win_path.resolve()
    try:
        rel = resolved.relative_to(project_root.resolve())
        return f'{WSL_LINK}/{rel.as_posix()}'
    except ValueError:
        drive = resolved.drive.replace(':', '').lower()
        rest = str(resolved).split(':', 1)[1].replace('\\', '/')
        return f'/mnt/{drive}{rest}'


class _ResidueRangeSelect(Select):
    def __init__(self, start: int, end: int, chain_id: str = 'A'):
        self.start = start
        self.end = end
        self.chain_id = chain_id

    def accept_residue(self, residue):
        if residue.id[0] != ' ':
            return 0
        return 1 if self.start <= residue.id[1] <= self.end else 0


class _ChainSelect(Select):
    def __init__(self, chains: set[str]):
        self.chains = chains

    def accept_chain(self, chain):
        return 1 if chain.id in self.chains else 0


def _renumber_chains(structure, chain_map: dict[str, str]):
    for model in structure:
        for chain in list(model):
            new_id = chain_map.get(chain.id, chain.id)
            chain.id = new_id


def extract_pdb_residues(
    pdb_path: Path,
    residue_range: tuple[int, int],
    out_path: Path,
    chain_id: str = 'A',
    padding: int = 8,
) -> int:
    """Write PDB subset for residue range with optional padding."""
    start = max(1, residue_range[0] - padding)
    end = residue_range[1] + padding
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not HAS_BIOPYTHON:
        raise RuntimeError('Biopython required for PDB extraction')

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('antigen', str(pdb_path))
    _renumber_chains(structure, {c.id: chain_id for c in structure.get_chains()})
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_path), _ResidueRangeSelect(start, end, chain_id))
    return sum(1 for _ in open(out_path) if _.startswith('ATOM'))


def extract_fab_heavy_light(
    fab_source: Path,
    heavy_out: Path,
    light_out: Path,
) -> tuple[int, int]:
    """
    Extract Fab as two HADDOCK3 molecules (heavy→segid B, light→segid C).

    HADDOCK assigns one chain ID per molecule; a single multi-chain PDB cannot
    satisfy ambig restraints to both segid B and segid C.
    """
    if not HAS_BIOPYTHON:
        raise RuntimeError('Biopython required for PDB extraction')

    heavy_out.parent.mkdir(parents=True, exist_ok=True)
    parser = PDBParser(QUIET=True)

    def _write_chain(src_chain: str, dst_chain: str, out_path: Path) -> int:
        structure = parser.get_structure('fab', str(fab_source))
        for model in structure:
            for chain in list(model):
                if chain.id != src_chain:
                    model.detach_child(chain.id)
        for model in structure:
            for chain in model:
                if chain.id == src_chain:
                    chain.id = dst_chain
        io = PDBIO()
        io.set_structure(structure)
        io.save(str(out_path))
        return sum(1 for _ in open(out_path) if _.startswith('ATOM'))

    n_heavy = _write_chain('H', 'B', heavy_out)
    n_light = _write_chain('L', 'C', light_out)
    return n_heavy, n_light


def extract_fab_chains(
    fab_source: Path,
    out_path: Path,
    chains: tuple[str, ...] = ('H',),
    target_chain: str = 'B',
) -> int:
    """Extract Fab heavy chain (default) as single-chain molecule for HADDOCK."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not HAS_BIOPYTHON:
        raise RuntimeError('Biopython required for PDB extraction')

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('fab', str(fab_source))
    wanted = set(chains)
    for model in structure:
        for chain in list(model):
            if chain.id not in wanted:
                model.detach_child(chain.id)
    for chain_id in chains:
        _renumber_chains(structure, {chain_id: target_chain})
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out_path))
    return sum(1 for _ in open(out_path) if _.startswith('ATOM'))


def write_ambig_tbl(
    active_residues: list[int],
    antigen_chain: str = 'A',
    partner_chains: tuple[str, ...] = ('B',),
    out_path: Path | None = None,
) -> str:
    """Ambiguous distance restraints: epitope active residues to Fab surface."""
    lines = [
        '! Epitope-driven ambiguous restraints for CAR-T antigen-Fab docking',
    ]
    for res in active_residues:
        for partner in partner_chains:
            lines.append(
                f'assign (resi {res} and segid {antigen_chain}) '
                f'(segid {partner}) 2.0 2.0 0.0'
            )
    content = '\n'.join(lines) + '\n'
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding='utf-8')
    return content


def build_haddock_config(
    run_dir: Path,
    antigen_pdb: Path,
    fab_pdb: Path,
    ambig_tbl: Path,
    params: dict,
    ncores: int = 4,
    fab_light_pdb: Path | None = None,
) -> str:
    """Build HADDOCK3 workflow: topoaa -> rigidbody -> caprieval -> seletop -> flexref -> openmm."""
    antigen_wsl = wsl_path(antigen_pdb)
    fab_wsl = wsl_path(fab_pdb)
    ambig_wsl = wsl_path(ambig_tbl)
    run_wsl = wsl_path(run_dir)

    mol_lines = [f"  '{antigen_wsl}',", f"  '{fab_wsl}',"]
    if fab_light_pdb is not None:
        mol_lines.append(f"  '{wsl_path(fab_light_pdb)}',")
    molecules_block = '\n'.join(mol_lines)

    cfg = f"""
run_dir = '{run_wsl}'
mode = 'local'
ncores = {ncores}
molecules = [
{molecules_block}
]

[topoaa]
autohis = true

[rigidbody]
ambig_fname = '{ambig_wsl}'
sampling = {params['rigidbody_sampling']}
epsilon = 5
dielec = 'cdie'

[caprieval]

[seletop]
select = {params['seletop']}

[flexref]
ambig_fname = '{ambig_wsl}'
mdsteps_rigid = {params['flexref_sampling']}
mdsteps_cool3 = {params['flexref_sampling'] * 2}

[caprieval]

[openmm]
forcefield = 'amber14-all.xml'
explicit_solvent_model = 'amber14/tip3p.xml'
implicit_solvent = false
timestep_ps = 0.002
constraints = 'HBonds'
equilibration_timesteps = {params['openmm_equilibration_timesteps']}
simulation_timesteps = {params['openmm_simulation_timesteps']}
temperature_kelvin = 298.15
padding = 1.0
ion_concentration = 0.15
solv_equilibration = true
solv_eq_timesteps = {params['solv_eq_timesteps']}
save_intermediate = 1

[caprieval]
"""
    return cfg.strip() + '\n'


def run_haddock_wsl(
    cfg_path: Path,
    logger,
    timeout_s: int | None = None,
    use_gpu: bool = True,
    cuda_device: int = 0,
) -> tuple[bool, str]:
    cfg_wsl = wsl_path(cfg_path)
    venv_haddock = _quote_wsl(f'{WSL_LINK}/.venv-haddock/bin/haddock3')
    project_q = _quote_wsl(WSL_LINK)
    cfg_q = _quote_wsl(cfg_wsl)
    gpu_env = (
        f"export CUDA_VISIBLE_DEVICES={cuda_device} && "
        if use_gpu else ''
    )
    cmd = (
        f"cd {project_q} && "
        f"{gpu_env}"
        f"export OMP_NUM_THREADS=4 && "
        f"{venv_haddock} {cfg_q}"
    )
    if use_gpu:
        logger.info(f'  OpenMM GPU: CUDA device {cuda_device}')
    logger.info(f"  WSL HADDOCK3: {cfg_path.name}")
    try:
        result = subprocess.run(
            ['wsl', 'bash', '-lc', cmd],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            encoding='utf-8',
            errors='replace',
        )
        log_text = (result.stdout or '') + (result.stderr or '')
        if result.returncode != 0:
            logger.error(f"  HADDOCK3 failed (code {result.returncode})")
            logger.error(log_text[-2000:])
            return False, log_text
        return True, log_text
    except subprocess.TimeoutExpired:
        logger.error(f"  HADDOCK3 timed out after {timeout_s}s")
        return False, 'timeout'


def _read_capri_ss_tsv(tsv_path: Path) -> dict | None:
    """Parse HADDOCK3 capri_ss.tsv (best model = rank 1)."""
    rows = []
    header = None
    for line in tsv_path.read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        if header is None:
            header = line.split('\t')
            continue
        rows.append(dict(zip(header, line.split('\t'))))
    if not rows:
        return None
    best = rows[0]
    for key in ('score', 'irmsd', 'fnat', 'dockq'):
        val = best.get(key)
        if val in (None, '', '-'):
            continue
        try:
            num = float(val)
            best[key] = None if math.isnan(num) else num
        except ValueError:
            pass
    return best


def parse_caprieval_scores(run_dir: Path) -> dict:
    """Parse best HADDOCK score from final caprieval step (capri_ss.tsv)."""
    scores = {
        'haddock_score': None,
        'irmsd': None,
        'fnat': None,
        'dockq': None,
    }
    capri_dirs = sorted(
        (d for d in run_dir.iterdir() if d.is_dir() and re.match(r'^\d+_caprieval$', d.name)),
        key=lambda p: int(p.name.split('_')[0]),
        reverse=True,
    )
    for capri_dir in capri_dirs:
        ss_tsv = capri_dir / 'capri_ss.tsv'
        if not ss_tsv.exists():
            continue
        row = _read_capri_ss_tsv(ss_tsv)
        if row and row.get('score') is not None:
            scores['haddock_score'] = row['score']
            scores['irmsd'] = row.get('irmsd')
            scores['fnat'] = row.get('fnat')
            scores['dockq'] = row.get('dockq')
            scores['caprieval_step'] = capri_dir.name
            return scores
        if row and any(row.get(k) is not None for k in ('dockq', 'fnat', 'irmsd')):
            scores['irmsd'] = row.get('irmsd')
            scores['fnat'] = row.get('fnat')
            scores['dockq'] = row.get('dockq')
            continue
    for tsv in sorted(run_dir.glob('**/capri_ss.tsv'), reverse=True):
        row = _read_capri_ss_tsv(tsv)
        if row and row.get('score') is not None:
            scores['haddock_score'] = row.get('score')
            scores['irmsd'] = row.get('irmsd')
            scores['fnat'] = row.get('fnat')
            scores['dockq'] = row.get('dockq')
            return scores
    return scores


def _haddock_run_complete(run_dir: Path) -> bool:
    """True if workflow finished (final caprieval after openmm)."""
    if not run_dir.exists():
        return False
    capri_steps = sorted(
        int(d.name.split('_')[0])
        for d in run_dir.iterdir()
        if d.is_dir() and re.match(r'^\d+_caprieval$', d.name)
    )
    openmm_steps = [
        d for d in run_dir.iterdir()
        if d.is_dir() and re.match(r'^\d+_openmm$', d.name)
    ]
    if not openmm_steps or not capri_steps:
        return False
    openmm_idx = max(int(d.name.split('_')[0]) for d in openmm_steps)
    return max(capri_steps) > openmm_idx


def prepare_and_run_target(
    gene: str,
    row: pd.Series,
    params: dict,
    logger,
    skip_haddock: bool = False,
    resume: bool = False,
    use_gpu: bool = True,
    cuda_device: int = 0,
    openmm_ncores: int | None = None,
    run_key: str | None = None,
    partner_chains: tuple[str, ...] = ('B',),
    full_fab: bool = False,
) -> dict:
    uniprot_id = row.get('uniprot_id')
    patch_start = row.get('top_epitope_patch_start') or row.get('epitope_patch_start')
    patch_end = row.get('top_epitope_patch_end') or row.get('epitope_patch_end')

    result = {
        'gene_symbol': gene,
        'uniprot_id': uniprot_id,
        'status': 'skipped',
        'haddock_run_dir': '',
        'haddock_score': None,
        'irmsd': None,
        'fnat': None,
        'dockq': None,
        'openmm_simulation_timesteps': params['openmm_simulation_timesteps'],
        'docking_method': 'HADDOCK3+OpenMM' + ('+fullFab' if full_fab else ''),
        'run_variant': f'{run_key or gene}',
        'notes': '',
    }

    if pd.isna(patch_start) or pd.isna(patch_end):
        result['notes'] = 'no_epitope_patch'
        return result

    patch_start, patch_end = int(patch_start), int(patch_end)
    max_epitope = int(params.get('max_epitope_residues', 45))
    if patch_end - patch_start + 1 > max_epitope:
        mid = (patch_start + patch_end) // 2
        half = max_epitope // 2
        patch_start = max(1, mid - half)
        patch_end = patch_start + max_epitope - 1
        logger.info(
            f'  Trimmed epitope to {patch_start}-{patch_end} ({max_epitope} aa) for OpenMM stability'
        )
    active_residues = list(range(patch_start, patch_end + 1))

    af_pdb = project_root / 'data' / 'external' / 'alphafold_structures' / f'AF-{uniprot_id}-F1-model_v6.pdb'
    if not af_pdb.exists():
        af_pdb = project_root / 'data' / 'external' / 'alphafold_structures' / f'AF-{uniprot_id}-F1-model_v4.pdb'
    if not af_pdb.exists():
        result['notes'] = 'alphafold_pdb_missing'
        return result

    run_base = project_root / 'data' / 'haddock_runs' / (run_key or gene)
    haddock_run_dir = run_base / 'haddock_run'
    inputs = run_base / 'inputs'
    antigen_pdb = inputs / 'antigen_epitope.pdb'
    fab_pdb = inputs / ('fab_heavy.pdb' if full_fab else 'fab_template.pdb')
    fab_light_pdb = inputs / 'fab_light.pdb' if full_fab else None
    ambig_tbl = inputs / 'ambig.tbl'
    cfg_path = run_base / 'haddock.cfg'

    n_antigen = extract_pdb_residues(af_pdb, (patch_start, patch_end), antigen_pdb)
    if full_fab:
        n_heavy, n_light = extract_fab_heavy_light(FAB_PDB, fab_pdb, fab_light_pdb)
        partner_chains = ('B', 'C')
        if n_antigen < 10 or n_heavy < 50 or n_light < 50:
            result['notes'] = (
                f'invalid_pdb_atoms antigen={n_antigen} heavy={n_heavy} light={n_light}'
            )
            return result
    else:
        n_fab = extract_fab_chains(FAB_PDB, fab_pdb)
        if n_antigen < 10 or n_fab < 50:
            result['notes'] = f'invalid_pdb_atoms antigen={n_antigen} fab={n_fab}'
            return result

    write_ambig_tbl(active_residues, partner_chains=partner_chains, out_path=ambig_tbl)
    # CNS rigidbody/flexref are CPU-bound; OpenMM uses CUDA when patched (not ncores).
    haddock_ncores = int(openmm_ncores) if openmm_ncores is not None else 4
    cfg_text = build_haddock_config(
        haddock_run_dir, antigen_pdb, fab_pdb, ambig_tbl, params,
        ncores=haddock_ncores, fab_light_pdb=fab_light_pdb,
    )
    cfg_path.write_text(cfg_text, encoding='utf-8')
    result['haddock_run_dir'] = str(haddock_run_dir)

    if resume and _haddock_run_complete(haddock_run_dir):
        logger.info('  Resume: run already complete, parsing scores')
        scores = parse_caprieval_scores(haddock_run_dir)
        result.update(scores)
        result['status'] = 'completed'
        return result

    if not resume and haddock_run_dir.exists():
        shutil.rmtree(haddock_run_dir, ignore_errors=True)
    haddock_run_dir.mkdir(parents=True, exist_ok=True)

    if skip_haddock:
        result['status'] = 'prepared_only'
        return result

    ok, log_text = run_haddock_wsl(
        cfg_path, logger, use_gpu=use_gpu, cuda_device=cuda_device,
    )
    log_path = run_base / 'haddock_run.log'
    log_path.write_text(log_text, encoding='utf-8', errors='replace')

    if not ok:
        result['status'] = 'haddock_failed'
        result['notes'] = log_text[-500:]
        return result

    scores = parse_caprieval_scores(haddock_run_dir)
    result.update(scores)
    result['status'] = 'completed'
    return result


def run_phase3_full(
    genes: list[str] | None = None,
    quick: bool = False,
    prepare_only: bool = False,
    resume: bool = False,
    no_gpu: bool = False,
    config_path: str = 'config/config.yaml',
):
    logger = setup_logger()
    config = load_config(config_path)
    params = QUICK_CFG if quick else FULL_CFG
    gpu_cfg = config.get('gpu', {})
    use_gpu = bool(gpu_cfg.get('enabled', True)) and not no_gpu
    cuda_device = int(gpu_cfg.get('cuda_device', 0))
    openmm_ncores = gpu_cfg.get('haddock_ncores') or gpu_cfg.get('openmm_parallel_jobs')
    if openmm_ncores is not None:
        openmm_ncores = int(openmm_ncores)

    validation_dir = project_root / config['output']['tables_dir'] / 'real_validation'
    docking_path = validation_dir / 'target_docking_assessment.csv'
    conf_path = validation_dir / 'target_conformation_assessment.csv'

    if conf_path.exists():
        assessment_df = pd.read_csv(conf_path)
    elif docking_path.exists():
        assessment_df = pd.read_csv(docking_path)
    else:
        raise FileNotFoundError('Run Module 17 first (target_conformation_assessment.csv)')

    genes = genes or DEFAULT_GENES
    logger.info('=' * 80)
    logger.info('PHASE 3 FULL: HADDOCK3 + OpenMM explicit-solvent MD')
    logger.info(f'  Targets: {genes}')
    logger.info(f'  Mode: {"quick" if quick else "full"}')
    logger.info(f'  GPU: {"CUDA" if use_gpu else "CPU"} (device {cuda_device})')
    logger.info('=' * 80)

    if not WSL_VENV.exists():
        raise RuntimeError(
            'WSL HADDOCK venv not found. Run: '
            'wsl bash -c "cd /mnt/e/Meningioma CAR-T Cell Target && python3 -m venv .venv-haddock && .venv-haddock/bin/pip install haddock3 openmm pdbfixer"'
        )

    ensure_wsl_symlink(logger)

    results = []
    for gene in genes:
        logger.info(f'\n--- {gene} ---')
        row = assessment_df[assessment_df['gene_symbol'] == gene]
        if row.empty:
            logger.warning(f'  {gene} not in assessment table')
            results.append({'gene_symbol': gene, 'status': 'not_in_assessment'})
            continue
        result = prepare_and_run_target(
            gene, row.iloc[0], params, logger,
            skip_haddock=prepare_only, resume=resume,
            use_gpu=use_gpu, cuda_device=cuda_device, openmm_ncores=openmm_ncores,
        )
        results.append(result)
        logger.info(f"  Status: {result.get('status')} | score: {result.get('haddock_score')}")

    out_df = pd.DataFrame(results)
    out_path = validation_dir / 'haddock_openmm_phase3_full.csv'
    out_df.to_csv(out_path, index=False)
    logger.info(f'\nSaved: {out_path}')

    # Update docking assessment with HADDOCK scores
    if docking_path.exists():
        dock_df = pd.read_csv(docking_path)
        for _, r in out_df.iterrows():
            if r.get('status') == 'completed' and pd.notna(r.get('haddock_score')):
                mask = dock_df['gene_symbol'] == r['gene_symbol']
                if mask.any():
                    dock_df.loc[mask, 'haddock_score'] = r['haddock_score']
                    dock_df.loc[mask, 'haddock_irmsd'] = r.get('irmsd')
                    dock_df.loc[mask, 'docking_method'] = 'HADDOCK3+OpenMM'
                    dock_df.loc[mask, 'docking_readiness'] = (
                        'High' if float(r['haddock_score']) < -50 else 'Moderate'
                    )
        dock_df.to_csv(docking_path, index=False)
        logger.info(f'Updated: {docking_path}')

    return out_df


def main():
    parser = argparse.ArgumentParser(description='HADDOCK3 + OpenMM Phase 3 full run')
    parser.add_argument('--genes', nargs='+', default=DEFAULT_GENES)
    parser.add_argument('--quick', action='store_true', help='Reduced sampling for testing')
    parser.add_argument('--prepare-only', action='store_true', help='Prepare inputs only')
    parser.add_argument('--resume', action='store_true', help='Skip wipe; collect scores if run finished')
    parser.add_argument('--no-gpu', action='store_true', help='Force CPU OpenMM')
    parser.add_argument('--config', default='config/config.yaml')
    args = parser.parse_args()

    run_phase3_full(
        genes=args.genes,
        quick=args.quick,
        prepare_only=args.prepare_only,
        resume=args.resume,
        no_gpu=args.no_gpu,
        config_path=args.config,
    )


if __name__ == '__main__':
    main()
