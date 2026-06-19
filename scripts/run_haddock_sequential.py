"""Run HADDOCK3+OpenMM sequentially (one target at a time) in WSL."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent


def haddock_running() -> bool:
    r = subprocess.run(
        [
            'wsl', 'bash', '-lc',
            'pgrep -f "/bin/haddock3 .*haddock\\.cfg" >/dev/null 2>&1',
        ],
        capture_output=True,
    )
    return r.returncode == 0


def wait_for_haddock(poll_s: int = 60):
    while haddock_running():
        print(f'{time.strftime("%H:%M:%S")} waiting for active HADDOCK run...')
        time.sleep(poll_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--genes', nargs='+', default=['SLC7A2', 'DCN', 'ITGBL1', 'CD9'])
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Collect scores if run already complete')
    args = parser.parse_args()

    script = project_root / 'scripts' / '18_haddock_openmm_phase3_full.py'
    for gene in args.genes:
        wait_for_haddock()
        cmd = [sys.executable, str(script), '--genes', gene]
        if args.quick:
            cmd.append('--quick')
        if args.resume:
            cmd.append('--resume')
        print(f'\n=== Starting {gene} ===')
        rc = subprocess.call(cmd, cwd=project_root)
        if rc != 0:
            print(f'WARNING: {gene} exited with code {rc}', file=sys.stderr)

    collect = project_root / 'scripts' / 'collect_haddock_results.py'
    subprocess.call([sys.executable, str(collect), '--genes', *args.genes], cwd=project_root)


if __name__ == '__main__':
    main()
