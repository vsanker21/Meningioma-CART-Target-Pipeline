"""WSL runner for OpenMM explicit-solvent MD continuation (invoked by openmm_extend_md.py)."""
import json
import sys
import tempfile
from pathlib import Path

from openmm import LangevinMiddleIntegrator, LocalEnergyMinimizer, Platform
from openmm.app import ForceField, HBonds, Modeller, PDBFile, PME, Simulation
from openmm.unit import kelvin, molar, nanometer, picoseconds

SOLV_PADDING_NM = 0.9

input_pdb = Path(sys.argv[1])
output_pdb = Path(sys.argv[2])
extend_ns = float(sys.argv[3])
equil_steps = int(sys.argv[4])
timestep_ps = float(sys.argv[5])

production_steps = int(round(extend_ns * 1000 / timestep_ps))

pdb = PDBFile(str(input_pdb))
ff = ForceField('amber14-all.xml', 'amber14/tip3p.xml')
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
platform_name = 'CPU'
for name in ('CUDA', 'OpenCL', 'CPU'):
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

SOLVENT = {'HOH', 'WAT', 'TIP3', 'NA', 'CL', 'K', 'MG', 'CA', 'ZN'}
state = sim.context.getState(getPositions=True)
final_positions = state.getPositions()
protein_modeller = Modeller(sim.topology, final_positions)
to_delete = [
    atom for atom in protein_modeller.topology.atoms()
    if atom.residue.name in SOLVENT
]
protein_modeller.delete(to_delete)
output_pdb.parent.mkdir(parents=True, exist_ok=True)
with open(output_pdb, 'w', encoding='utf-8') as fh:
    PDBFile.writeFile(protein_modeller.topology, protein_modeller.positions, fh)

print(json.dumps({
    'status': 'completed',
    'platform': platform_name,
    'extend_ns': extend_ns,
    'production_steps': production_steps,
    'equilibration_steps': equil_steps,
    'output_pdb': str(output_pdb),
    'method': 'OpenMM_explicit_TIP3P_continuation',
}))
