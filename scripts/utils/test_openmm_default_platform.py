"""Verify OpenMM default platform when Simulation() is called without platform."""
from openmm.app import HBonds, Simulation, PDBFile, ForceField, PME
from openmm import LangevinMiddleIntegrator
from openmm.unit import kelvin, picosecond, picoseconds

pdb = PDBFile(
    "/home/vsanker/meningioma_cart_project/data/haddock_runs/SLC7A2/inputs/antigen_epitope.pdb"
)
ff = ForceField("amber14-all.xml", "amber14/tip3p.xml")
system = ff.createSystem(
    pdb.topology, nonbondedMethod=PME, nonbondedCutoff=1.0, constraints=HBonds
)
integrator = LangevinMiddleIntegrator(300 * kelvin, 1 / picosecond, 0.002 * picoseconds)
sim = Simulation(pdb.topology, system, integrator)
print("default platform:", sim.context.getPlatform().getName())
