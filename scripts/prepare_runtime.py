#!/usr/bin/env python3
"""Install the native task overlay and render the X5 planner configuration."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from collection_pipeline.resource_paths import configure


def apply_runtime_patch(native):
    """Install the native planner/camera fixes used by the collection source."""
    patch = (ROOT / 'src/core/robodojo_patches/collection_support.patch').read_text()
    sections = re.split(r'(?=^diff --git )', patch, flags=re.MULTILINE)
    for section in filter(str.strip, sections):
        command = ['git', '-C', str(native), 'apply', '--check', '-']
        forward = subprocess.run(command, input=section, text=True, capture_output=True)
        if forward.returncode == 0:
            subprocess.run(['git', '-C', str(native), 'apply', '-'], input=section,
                           text=True, check=True)
            continue
        reverse = subprocess.run(command[:-1] + ['--reverse', '-'], input=section,
                                 text=True, capture_output=True)
        if reverse.returncode:
            raise RuntimeError('Native runtime has incompatible local edits in '
                               + section.splitlines()[0] + '; prepare a fresh pinned checkout')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robodojo-root', type=Path)
    args = parser.parse_args()
    if args.robodojo_root:
        os.environ['ROBODOJO_ROOT'] = str(args.robodojo_root.expanduser().absolute())
    configure('ICL001_pick_place_block')
    native = Path(os.environ['ROBODOJO_ROOT'])
    # The upstream task installer expects Assets under its checkout.
    assets = Path(os.environ['ROBODOJO_ASSET_ROOT'])
    if not (assets / 'Robots/x5/ARX.usd').is_file():
        parser.error('Official X5 assets are missing; run the upstream asset downloader first')
    if (native / 'Assets').resolve() != assets.resolve():
        parser.error('Link the configured asset directory at ROBODOJO_ROOT/Assets before preparing the overlay')
    apply_runtime_patch(native)
    subprocess.run([sys.executable, '-m', 'collection_pipeline.task_worker', '--task', 'ICL001_pick_place_block',
                    '--entry', 'collection_tools/install_to_robodojo.py', '--', str(native)], check=True,
                   env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')})


if __name__ == '__main__':
    main()
