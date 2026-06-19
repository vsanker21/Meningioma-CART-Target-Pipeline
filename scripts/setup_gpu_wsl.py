"""One-time setup: OpenMM CUDA in WSL + HADDOCK3 GPU platform patch."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
WSL_LINK = '/home/vsanker/meningioma_cart_project'
OPENMM_PY = f'{WSL_LINK}/.venv-haddock/lib/python3.12/site-packages/haddock/modules/refinement/openmm/openmm.py'

HELPER = '''
def _best_openmm_platform():
    """Prefer CUDA/OpenCL over CPU for explicit-solvent MD."""
    from openmm import Platform
    for name in ('CUDA', 'OpenCL'):
        try:
            return Platform.getPlatformByName(name)
        except Exception:
            continue
    return None


def _make_openmm_simulation(topology, system, integrator):
    platform = _best_openmm_platform()
    if platform is not None:
        return Simulation(topology, system, integrator, platform)
    return Simulation(topology, system, integrator)

'''

OLD_INIT = '            simulation = Simulation(\n                system_coordinates.topology,\n                system,\n                integrator,\n                )'
NEW_INIT = '            simulation = _make_openmm_simulation(\n                system_coordinates.topology,\n                system,\n                integrator,\n                )'

OLD_MAIN = '        simulation = Simulation(pdb.topology, system, integrator)'
NEW_MAIN = '        simulation = _make_openmm_simulation(pdb.topology, system, integrator)'


def run_wsl(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(['wsl', 'bash', '-lc', cmd], capture_output=True, text=True)


def install_cuda_openmm() -> None:
    print('Installing openmm[cuda12] in WSL venv...')
    r = run_wsl(
        f'cd {WSL_LINK} && .venv-haddock/bin/pip install -q "openmm[cuda12]" '
        f'&& .venv-haddock/bin/python scripts/utils/test_openmm_cuda.py'
    )
    print(r.stdout or r.stderr)
    r.check_returncode()


def patch_haddock_openmm() -> None:
    print('Patching HADDOCK3 openmm module for CUDA platform...')
    r = run_wsl(f'cat {OPENMM_PY}')
    r.check_returncode()
    text = r.stdout
    if '_make_openmm_simulation' in text:
        print('  Already patched.')
        return
    marker = 'from pdbfixer import PDBFixer\n'
    if marker not in text:
        raise RuntimeError('Unexpected HADDOCK openmm.py layout; patch manually.')
    text = text.replace(marker, marker + HELPER)
    text = text.replace(OLD_INIT, NEW_INIT)
    text = text.replace(OLD_MAIN, NEW_MAIN)
    tmp = project_root / 'data' / 'tmp_haddock_openmm_gpu.py'
    tmp.write_text(text, encoding='utf-8')
    wsl_tmp = f'{WSL_LINK}/data/tmp_haddock_openmm_gpu.py'
    cp = run_wsl(f'cp {wsl_tmp} {OPENMM_PY}')
    cp.check_returncode()
    tmp.unlink(missing_ok=True)
    print('  Patched OK.')


def main():
    install_cuda_openmm()
    patch_haddock_openmm()
    print('GPU setup complete.')


if __name__ == '__main__':
    main()
