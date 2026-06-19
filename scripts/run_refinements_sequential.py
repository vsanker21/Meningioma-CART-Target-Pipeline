"""Sequential batch runner for extended Phase 3, full Fab, and longer MD."""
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


def wait_for_haddock(poll_s: int = 90):
    while haddock_running():
        print(f'{time.strftime("%H:%M:%S")} waiting for active HADDOCK run...')
        time.sleep(poll_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--phase',
        choices=['extended', 'fullfab', 'longmd', 'all'],
        default='all',
    )
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--mmgbsa-only', action='store_true')
    args = parser.parse_args()

    script21 = project_root / 'scripts' / '21_haddock_refinements.py'

    if args.mmgbsa_only:
        subprocess.check_call([sys.executable, str(script21), '--mmgbsa'], cwd=project_root)
        subprocess.check_call([sys.executable, str(script21), '--collect'], cwd=project_root)
        return

    phases = []
    if args.phase in ('extended', 'all'):
        phases.append(['--extended'])
    if args.phase in ('fullfab', 'all'):
        phases.append(['--full-fab'])
    if args.phase in ('longmd', 'all'):
        phases.append(['--long-md'])

    for phase_args in phases:
        wait_for_haddock()
        cmd = [sys.executable, str(script21), *phase_args]
        if args.resume:
            cmd.append('--resume')
        print(f'\n{"=" * 60}\nStarting: {" ".join(phase_args)}\n{"=" * 60}')
        rc = subprocess.call(cmd, cwd=project_root)
        if rc != 0:
            print(f'WARNING: phase {phase_args} exited {rc}', file=sys.stderr)

    wait_for_haddock()
    subprocess.check_call([sys.executable, str(script21), '--collect'], cwd=project_root)
    subprocess.check_call([sys.executable, str(script21), '--mmgbsa'], cwd=project_root)


if __name__ == '__main__':
    main()
