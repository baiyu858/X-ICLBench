"""Portable task entry for the X-ICLBench collection launcher."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / 'task_manifest.json').read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=MANIFEST['purpose'])
    parser.add_argument('--render-gpu', '--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', '--output', type=Path, default=ROOT / 'outputs' / 'episode_000')
    parser.add_argument('--robodojo-root', default=os.environ.get('ROBODOJO_ROOT', ''))
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--hard-episode-index', type=int, default=0)
    parser.add_argument('--hard-batch-seed', type=int, default=42)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check', action='store_true')
    args, extra = parser.parse_known_args(argv)
    split = 'hard' if args.hard else 'clean'
    command = list(MANIFEST['runner'][split])
    values = {'gpu': args.render_gpu, 'seed': args.seed, 'episode': args.hard_episode_index,
              'batch_seed': args.hard_batch_seed, 'output': str(args.output_dir)}
    command = [str(ROOT / item) if item.startswith('native/') or item.startswith('configs/') else item for item in command]
    command = [item.format(**values) for item in command]
    if command and command[0].endswith('.py'):
        command.insert(0, os.environ.get('ROBODOJO_PYTHON', sys.executable))
    if args.check:
        missing = [item for item in MANIFEST['required_files'] if not (ROOT / item).is_file()]
        report = {'task': MANIFEST['task'], 'split': split, 'ready': not missing, 'missing': missing}
        print(json.dumps(report, indent=2))
        return 0 if not missing else 2
    if args.dry_run:
        print(json.dumps({'task': MANIFEST['task'], 'split': split, 'command': command, 'extra': extra}, indent=2))
        return 0
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault('XICLBENCH_TASK_ROOT', str(ROOT))
    env.setdefault('PYTHONPATH', str(ROOT.parents[2] / 'src'))
    env.setdefault('ROBODOJO_PYTHON', sys.executable)
    env['XICLBENCH_TASK_OUTPUT'] = str(args.output_dir)
    if extra:
        command.extend(extra)
    print('Launching:', ' '.join(command), flush=True)
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
