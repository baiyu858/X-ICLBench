#!/usr/bin/env python3
"""Clone the pinned simulator source; installation/downloads remain explicit."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = json.loads((ROOT / 'requirements/runtime.json').read_text())
COMMIT = VERSIONS['robodojo']['commit']
URL = VERSIONS['robodojo']['repository']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT / 'third_party/RoboDojo')
    parser.add_argument('--native-submodules', action='store_true', help='Fetch the pinned IsaacLab and cuRobo sources')
    args = parser.parse_args()
    destination = args.destination.expanduser().absolute()
    if destination.exists():
        current = subprocess.check_output(['git', '-C', str(destination), 'rev-parse', 'HEAD'], text=True).strip()
        if current != COMMIT:
            parser.error('Existing checkout differs from the pinned commit; choose a new --destination')
        print('Pinned checkout already exists:', destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', URL, str(destination)], check=True)
        subprocess.run(['git', '-C', str(destination), 'fetch', '--depth', '1', 'origin', COMMIT], check=True)
        subprocess.run(['git', '-C', str(destination), 'checkout', '--detach', COMMIT], check=True)
    if args.native_submodules:
        modules = ['third_party/' + name for name in VERSIONS['native_submodules']]
        subprocess.run(['git', '-C', str(destination), 'submodule', 'update', '--init', '--recursive', '--', *modules], check=True)
        for name, commit in VERSIONS['native_submodules'].items():
            folder = destination / 'third_party' / name
            subprocess.run(['git', '-C', str(folder), 'fetch', '--depth', '1', 'origin', commit], check=True)
            subprocess.run(['git', '-C', str(folder), 'checkout', '--detach', commit], check=True)
    print('Source ready:', destination)
    print('Next: follow docs/installation.md to install the simulator and download official assets.')


if __name__ == '__main__':
    main()
