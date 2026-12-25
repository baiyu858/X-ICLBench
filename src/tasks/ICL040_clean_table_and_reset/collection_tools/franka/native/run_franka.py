"""Collect the registered ICL040 scene with the shared Franka hardware."""
import argparse
import hashlib
from pathlib import Path

from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--franka-config', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()

    task = Path(__file__).resolve().parents[3]
    plan, row = load_case(args.plan.resolve(), args.case, task)
    if hashlib.sha256(args.franka_config.read_bytes()).hexdigest() != plan['franka_config_sha256']:
        raise ValueError('Franka hardware differs from the frozen ICL040 sample')
    scene = row['scene']
    for item in scene['objects']:
        item['usd'] = row['assets'][item['name']]

    # Import the public hardware loader before exposing the archived runtime.
    from franka_config import load_config

    if load_config(args.franka_config)['_sha256'] != plan['franka_config_sha256']:
        raise ValueError('The resolved Franka config does not match the registered sample')
    runtime_paths()
    from collect_icl040_demo import main as collect

    render_config = args.plan.resolve().with_name('clean_render.yml')
    mode = ['--prepare-only'] if args.preflight else ['--run', '--formal-collection']
    return collect([
        '--gpu', str(args.gpu), '--out', str(args.out),
        '--episode-id', str(args.case), '--seed', str(scene['seed']),
        '--franka-config', str(args.franka_config),
        '--icl053-config', str(render_config), *mode,
    ], frozen_scene=scene)


if __name__ == '__main__':
    raise SystemExit(main())
