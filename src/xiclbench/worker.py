"""Execute one native episode with task-specific imports isolated in a process."""
import argparse
import os
from pathlib import Path
import runpy
import sys

from .paths import configure


def run(task, entry, arguments):
    root = configure(task)
    (Path(os.environ['XICLBENCH_CACHE_ROOT']) / task).mkdir(parents=True, exist_ok=True)
    task_root = root / 'src/tasks/robodojo/task_packages' / task
    path = (task_root / entry).resolve()
    if task_root.resolve() not in path.parents or not path.is_file():
        raise ValueError('Entry must be a file in the selected task')
    imports = [str(task_root / 'tools'), str(task_root.parent.parent),
               str(root / 'src'), os.environ['ROBODOJO_ROOT']]
    sys.path[:0] = imports
    # Native teardown supervisors spawn scripts in a fresh interpreter.
    os.environ['PYTHONPATH'] = os.pathsep.join(imports)
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    sys.argv = [str(path), *arguments]
    runpy.run_path(str(path), run_name='__main__')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--entry', required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    run(args.task, args.entry, arguments)


if __name__ == '__main__':
    main()
