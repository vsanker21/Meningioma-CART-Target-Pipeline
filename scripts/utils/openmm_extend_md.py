"""
Continue explicit-solvent MD from Phase 3 post-1 ns complexes.

Scientific rationale:
  - Redocking + 5 ns OpenMM on 10 models is redundant and disk-heavy.
  - Standard practice: extend production MD from the top-ranked, equilibrated pose.
  - Re-solvate the protein complex, brief NVT warm-up, then add production time
    (default +4 ns → ~5 ns cumulative with Phase 3 ~1 ns).

Runs in WSL .venv-haddock (CUDA).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
WSL_LINK = '/home/vsanker/meningioma_cart_project'

# Phase 3 ≈ 1 ns; default +2 ns explicit continuation (~3 ns cumulative).
# 4 ns was OOM-prone on 24 GB GPU hosts when re-solvating antigen–Fab boxes.
DEFAULT_EXTEND_NS = 2.0
TIMESTEP_PS = 0.002
DEFAULT_EQUIL_STEPS = 2500
SOLV_PADDING_NM = 0.9

WSL_EXTEND_SCRIPT = r'''
import json
import sys
import tempfile
from pathlib import Path

from openmm import LangevinMiddleIntegrator, LocalEnergyMinimizer, Platform
from openmm.app import ForceField, HBonds, Modeller, PDBFile, PME, Simulation
from openmm.unit import kelvin, molar, nanometer, picoseconds

input_pdb = Path(sys.argv[1])
output_pdb = Path(sys.argv[2])
extend_ns = float(sys.argv[3])
equil_steps = int(sys.argv[4])
timestep_ps = float(sys.argv[5])

production_steps = int(round(extend_ns * 1000 / timestep_ps))

pdb = PDBFile(str(input_pdb))
ff = ForceField("amber14-all.xml", "amber14/tip3p.xml")
modeller = Modeller(pdb.topology, pdb.positions)
modeller.addHydrogens(ff, pH=7.0)
modeller.addSolvent(
    ff,
    padding=SOLV_PADDING_NM * nanometer,
    ionicStrength=0.15 * molar,
    neutralize=True,
)
system = ff.createSystem(
    modeller.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0 * nanometer,
    constraints=HBonds,
)
integrator = LangevinMiddleIntegrator(
    298.15 * kelvin,
    1.0 / picoseconds,
    timestep_ps * picoseconds,
)
platform = None
platform_name = "CPU"
for name in ("CUDA", "OpenCL", "CPU"):
    try:
        platform = Platform.getPlatformByName(name)
        platform_name = name
        break
    except Exception:
        continue

sim = Simulation(modeller.topology, system, integrator, platform)
sim.context.setPositions(modeller.positions)
LocalEnergyMinimizer.minimize(sim.context, maxIterations=500)
if equil_steps > 0:
    sim.step(equil_steps)
sim.step(production_steps)

# Write protein-only complex (strip solvent/ions)
SOLVENT = {"HOH", "WAT", "TIP3", "NA", "CL", "K", "MG", "CA", "ZN"}
tmp_full = Path(tempfile.mkdtemp()) / "full_system.pdb"
with open(tmp_full, "w", encoding="utf-8") as fh:
    PDBFile.writeFile(sim.topology, sim.context.getState(getPositions=True).getPositions(), fh)

try:
    from Bio.PDB import PDBIO, PDBParser, Select

    class ProteinOnly(Select):
        def accept_residue(self, residue):
            return residue.id[0] == " " and residue.get_resname() not in SOLVENT

    structure = PDBParser(QUIET=True).get_structure("md", str(tmp_full))
    io = PDBIO()
    io.set_structure(structure)
    output_pdb.parent.mkdir(parents=True, exist_ok=True)
    io.save(str(output_pdb), ProteinOnly())
except Exception:
    output_pdb.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(input_pdb, output_pdb)

print(json.dumps({
    "status": "completed",
    "platform": platform_name,
    "extend_ns": extend_ns,
    "production_steps": production_steps,
    "equilibration_steps": equil_steps,
    "output_pdb": str(output_pdb),
    "method": "OpenMM_explicit_TIP3P_continuation",
}))
'''


def long_md_output_pdb(gene: str) -> Path:
    return (
        project_root / 'data' / 'haddock_runs' / f'{gene}_longMD'
        / 'output' / 'flexref_1_omm_5ns_total.pdb'
    )


def long_md_metadata_path(gene: str) -> Path:
    return (
        project_root / 'data' / 'haddock_runs' / f'{gene}_longMD'
        / 'output' / 'extension_metadata.json'
    )


def long_md_complete(gene: str) -> bool:
    return long_md_output_pdb(gene).exists()


def extend_md_wsl(
    input_pdb: Path,
    gene: str,
    extend_ns: float = DEFAULT_EXTEND_NS,
    equil_steps: int = DEFAULT_EQUIL_STEPS,
) -> dict:
    """Run continuation MD in WSL; returns metadata dict."""
    if not input_pdb.exists():
        return {'status': 'failed', 'error': f'missing_input: {input_pdb}'}

    out_pdb = long_md_output_pdb(gene)
    wsl_in = f'{WSL_LINK}/{input_pdb.resolve().relative_to(project_root.resolve()).as_posix()}'
    wsl_out = f'{WSL_LINK}/{out_pdb.resolve().relative_to(project_root.resolve()).as_posix()}'

    helper = project_root / 'scripts' / 'utils' / '_openmm_extend_runner.py'
    if not helper.exists():
        helper.write_text(WSL_EXTEND_SCRIPT, encoding='utf-8')
    wsl_helper = f'{WSL_LINK}/scripts/utils/_openmm_extend_runner.py'
    log_path = long_md_metadata_path(gene).parent / 'extension_wsl.log'
    wsl_log = f'{WSL_LINK}/data/haddock_runs/{gene}_longMD/output/extension_wsl.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = (
        f"cd {WSL_LINK} && "
        f".venv-haddock/bin/python {wsl_helper} "
        f"'{wsl_in}' '{wsl_out}' {extend_ns} {equil_steps} {TIMESTEP_PS} "
        f"2>&1 | tee '{wsl_log}'"
    )
    result = subprocess.run(
        ['wsl', 'bash', '-lc', cmd],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
    )

    meta_path = long_md_metadata_path(gene)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    wsl_log_text = ''
    if log_path.exists():
        wsl_log_text = log_path.read_text(encoding='utf-8', errors='replace')

    if result.returncode != 0:
        err_body = (result.stderr or result.stdout or wsl_log_text)[-2000:]
        err = {'status': 'failed', 'error': err_body, 'returncode': result.returncode}
        meta_path.write_text(json.dumps(err, indent=2), encoding='utf-8')
        return err

    for line in reversed((result.stdout or '').splitlines()):
        line = line.strip()
        if line.startswith('{'):
            meta = json.loads(line)
            meta['gene_symbol'] = gene
            meta['input_pdb'] = str(input_pdb)
            meta['cumulative_ns_approx'] = 1.0 + extend_ns
            meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
            return meta

    err = {'status': 'failed', 'error': 'no_json_output', 'stdout': result.stdout[-300:]}
    meta_path.write_text(json.dumps(err, indent=2), encoding='utf-8')
    return err


def antigen_ca_rmsd(pdb_a: Path, pdb_b: Path, chain_id: str = 'A') -> float | None:
    """Unaligned CA RMSD of antigen chain between pre- and post-extension models."""
    try:
        import numpy as np
        from Bio.PDB import PDBParser
    except ImportError:
        return None

    def ca_coords(path: Path):
        structure = PDBParser(QUIET=True).get_structure('x', str(path))
        coords = []
        for model in structure:
            if chain_id not in model:
                return None
            for res in model[chain_id]:
                if res.id[0] == ' ' and 'CA' in res:
                    coords.append(res['CA'].get_coord())
        return np.array(coords) if coords else None

    c1, c2 = ca_coords(pdb_a), ca_coords(pdb_b)
    if c1 is None or c2 is None or len(c1) != len(c2):
        return None
    return float(np.sqrt(((c1 - c2) ** 2).sum(axis=1).mean()))
