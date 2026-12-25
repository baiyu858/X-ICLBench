"""Run a registered shoe-placement sample with public Franka hardware."""
import argparse
import json
from pathlib import Path
import sys

from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--franka-config', type=Path, required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    task = Path(__file__).resolve().parents[3]
    plan, row = load_case(args.plan.resolve(), args.case, task)
    from franka_config import load_config
    if load_config(args.franka_config)['_sha256'] != plan['franka_config_sha256']:
        raise ValueError('Shoe sample requires its frozen public Franka configuration')
    runtime_paths()
    import yaml
    scene = row['scene']
    scene['sample_source'] = {
        'split': row['split'], 'case_id': row['case_id'],
        'source_episode': row['source_episode'],
        'source_layout_sha256': row['source_layout_sha256'],
    }
    for side in ('left', 'right'):
        scene['objects'][side]['usd'] = row['assets'][side]
    for item in scene.get('distractors', []):
        item['usd'] = row['assets']['distractor_' + item['name']]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = args.out.parent / ('scene_' + str(args.case) + '.yml')
    config.write_text(yaml.safe_dump(scene, sort_keys=False))
    source_args = sys.argv
    sys.argv = [
        str(Path(__file__).with_name('run_icl010.py')),
        '--gpu', str(args.gpu), '--out', str(args.out),
        '--config', str(config), '--franka-config', str(args.franka_config),
        '--episode-id', str(args.case), '--seed', str(row['seed']),
        '--table-style', scene['table_appearance']['style'],
    ]
    if args.preflight:
        sys.argv.append('--preflight')
    try:
        from run_icl010 import main as collect
        code = collect()
    finally:
        sys.argv = source_args
    if args.preflight or code:
        return code
    ready = json.loads((args.out / 'shutdown_ready.json').read_text())
    result_path = args.out / 'result.json'
    result = json.loads(result_path.read_text())
    if not (ready['all_managed_writers_closed'] and result['episode_bundle']['passed']
            and result['independent_storage_validation']['passed']):
        raise RuntimeError('Shoe collection output did not close and validate')
    result['writers_closed'] = True
    result['accepted'] = bool(result['robot_task_success'] and result['independent_task_success'])
    result['source_correspondence'] = row
    result_path.write_text(json.dumps(result, indent=2) + '\n')
    (args.out / 'writers_closed.json').write_text(json.dumps(
        dict(frames=result['frames'], errors=[], all_managed_writers_closed=True)) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
