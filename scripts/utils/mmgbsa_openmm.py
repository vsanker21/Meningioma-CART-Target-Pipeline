"""
MM-GBSA binding energy proxy via OpenMM implicit solvent (GBn2).

ΔG_bind ≈ E_complex − E_antigen − E_fab  (single-point minimization per component).

Run in WSL .venv-haddock for CUDA; falls back to CPU on Windows if OpenMM present.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
WSL_LINK = '/home/vsanker/meningioma_cart_project'

WSL_MMGBSA_SCRIPT = r'''
import json
import sys
import tempfile
from pathlib import Path

from Bio.PDB import PDBIO, PDBParser, Select
from openmm import LocalEnergyMinimizer, Platform
from openmm.app import ForceField, HBonds, PDBFile, Simulation, Modeller
from openmm import LangevinMiddleIntegrator
from openmm.unit import kelvin, kilocalories_per_mole, nanometer, picoseconds
from pdbfixer import PDBFixer

pdb_path = Path(sys.argv[1])
antigen_chains = set(sys.argv[2].split(",")) if sys.argv[2] else {"A"}
fab_chains = set(sys.argv[3].split(",")) if sys.argv[3] else {"B"}


class ChainSelect(Select):
    def __init__(self, chains):
        self.chains = chains

    def accept_chain(self, chain):
        return 1 if chain.id in self.chains else 0


def write_subset(src: Path, chains: set[str], out: Path) -> None:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("x", str(src))
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(out), ChainSelect(chains))


def fix_structure(pdb_file: Path) -> Path:
    """Add missing atoms/H; neutralize terminal chemistry for fragments."""
    fixer = PDBFixer(filename=str(pdb_file))
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    out = pdb_file.parent / f"{pdb_file.stem}_fixed.pdb"
    with open(out, "w", encoding="utf-8") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh)
    return out


def minimized_energy(pdb_file: Path) -> tuple[float, str]:
    fixed = fix_structure(pdb_file)
    ff = ForceField("amber14-all.xml", "implicit/gbn2.xml")
    pdb = PDBFile(str(fixed))
    modeller = Modeller(pdb.topology, pdb.positions)
    try:
        modeller.addHydrogens(forcefield=ff, pH=7.0)
    except Exception:
        pass
    system = ff.createSystem(
        modeller.topology,
        implicitSolventKappa=0.73 / nanometer,
        constraints=HBonds,
    )
    platform = None
    platform_used = "CPU"
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            platform = Platform.getPlatformByName(name)
            platform_used = name
            break
        except Exception:
            continue
    integrator = LangevinMiddleIntegrator(
        300 * kelvin, 1.0 / picoseconds, 0.002 * picoseconds,
    )
    sim = Simulation(modeller.topology, system, integrator, platform)
    sim.context.setPositions(modeller.positions)
    LocalEnergyMinimizer.minimize(sim.context, maxIterations=1000)
    state = sim.context.getState(getEnergy=True)
    e = float(state.getPotentialEnergy().value_in_unit(kilocalories_per_mole))
    return e, platform_used


tmp = Path(tempfile.mkdtemp())
fixed_complex = fix_structure(pdb_path)
antigen_pdb = tmp / "antigen.pdb"
fab_pdb = tmp / "fab.pdb"
write_subset(fixed_complex, antigen_chains, antigen_pdb)
write_subset(fixed_complex, fab_chains, fab_pdb)

e_complex, plat = minimized_energy(fixed_complex)
e_antigen, _ = minimized_energy(antigen_pdb)
e_fab, _ = minimized_energy(fab_pdb)
delta = e_complex - e_antigen - e_fab

print(json.dumps({
    "e_complex_kcal_mol": e_complex,
    "e_antigen_kcal_mol": e_antigen,
    "e_fab_kcal_mol": e_fab,
    "delta_g_bind_kcal_mol": delta,
    "method": "MM-GBSA_GBn2_minimized",
    "platform": plat,
}))
'''


def compute_mmgbsa_wsl(
    pdb_path: Path,
    antigen_chains: tuple[str, ...] = ('A',),
    fab_chains: tuple[str, ...] = ('B',),
) -> dict | None:
    """Run MM-GBSA in WSL venv with CUDA."""
    if not pdb_path.exists():
        return None
    wsl_pdb = f'{WSL_LINK}/{pdb_path.resolve().relative_to(project_root.resolve()).as_posix()}'
    ag = ','.join(antigen_chains)
    fab = ','.join(fab_chains)
    helper = project_root / 'data' / 'tmp_mmgbsa_runner.py'
    helper.write_text(WSL_MMGBSA_SCRIPT, encoding='utf-8')
    wsl_helper = f'{WSL_LINK}/data/tmp_mmgbsa_runner.py'
    cmd = (
        f"cd {WSL_LINK} && "
        f".venv-haddock/bin/python {wsl_helper} '{wsl_pdb}' '{ag}' '{fab}'"
    )
    result = subprocess.run(
        ['wsl', 'bash', '-lc', cmd],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    helper.unlink(missing_ok=True)
    if result.returncode != 0:
        return {'error': (result.stderr or result.stdout)[-500:]}
    for line in reversed((result.stdout or '').splitlines()):
        line = line.strip()
        if line.startswith('{'):
            return json.loads(line)
    return {'error': 'no_json_output', 'stdout': result.stdout[-300:]}


def best_post_md_pdb(run_dir: Path) -> Path | None:
    """Prefer lowest-index post-OpenMM model; fall back to flexref."""
    omm_dir = run_dir / '6_openmm' / 'openmm_output'
    if omm_dir.is_dir():
        omm_models = sorted(omm_dir.glob('flexref_*_omm.pdb'))
        if omm_models:
            return omm_models[0]
    flex = run_dir / '5_flexref' / 'flexref_1.pdb'
    if flex.exists():
        return flex
    candidates = sorted(run_dir.glob('**/flexref_*_omm.pdb'))
    return candidates[0] if candidates else None
