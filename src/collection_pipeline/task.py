"""Shared task lifecycle and factory for task-owned collection classes."""
from importlib import import_module
import json
import os
from pathlib import Path
import runpy
import sys

from .resource_paths import configure


class TaskLifecycle:
    """Base lifecycle for one task's Clean and Hard collection entry points."""

    clean_options = ()
    hard_options = ()
    native_options = ()
    pass_robodojo_root = True
    layout_sources = ('source_layout.json',)

    def __init__(self, name, config):
        self.name = name
        self.config = config

    def entry(self, split):
        entries = {'clean': self.config['entry'],
                   'hard': self.config.get('hard_entry', self.config['entry'])}
        try:
            return entries[split]
        except KeyError as exc:
            raise ValueError(f'Unsupported split for {self.name}: {split}') from exc

    def _common_arguments(self, gpu, seed, output):
        args = ['--render-gpu', str(gpu), '--seed', str(seed), '--output-dir', str(output)]
        if self.pass_robodojo_root:
            args += ['--robodojo-root', os.environ['ROBODOJO_ROOT']]
        return args + list(self.native_options)

    def clean_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._common_arguments(gpu, seed, output) + list(self.clean_options)

    def hard_arguments(self, gpu, seed, slot, batch_seed, output):
        return (self._common_arguments(gpu, seed, output)
                + ['--hard', '--hard-episode-index', str(slot),
                   '--hard-batch-seed', str(batch_seed)] + list(self.hard_options))

    def native_arguments(self, split, gpu, seed, slot, batch_seed, output):
        arguments = {'clean': self.clean_arguments, 'hard': self.hard_arguments}
        try:
            build = arguments[split]
        except KeyError as exc:
            raise ValueError(f'Unsupported split for {self.name}: {split}') from exc
        return build(gpu, seed, slot, batch_seed, output)

    def command(self, split, gpu, seed, slot, batch_seed, output, extra):
        args = self.native_arguments(split, gpu, seed, slot, batch_seed, output)
        return [sys.executable, '-m', 'collection_pipeline.task_worker',
                '--task', self.name, '--entry', self.entry(split), '--', *args, *extra]

    def run_native(self, entry, arguments):
        root = configure(self.name)
        (Path(os.environ['XICLBENCH_CACHE_ROOT']) / self.name).mkdir(parents=True, exist_ok=True)
        task_root = root / 'src/tasks' / self.name
        path = (task_root / entry).resolve()
        if task_root.resolve() not in path.parents or not path.is_file():
            raise ValueError('Entry must be a file in the selected task')
        imports = [str(task_root / 'collection_tools'), str(root / 'src'),
                   os.environ['ROBODOJO_ROOT']]
        sys.path[:0] = imports
        # Native teardown supervisors start scripts in a fresh interpreter.
        os.environ['PYTHONPATH'] = os.pathsep.join(imports)
        for name, value in (
            ('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0'),
            ('PYTHONUNBUFFERED', '1'), ('OMP_NUM_THREADS', '4'),
            ('OPENBLAS_NUM_THREADS', '1'), ('MKL_NUM_THREADS', '1'),
        ):
            os.environ.setdefault(name, value)
        sys.argv = [str(path), *arguments]
        runpy.run_path(str(path), run_name='__main__')

    def layout_source(self, directory):
        for filename in self.layout_sources:
            if (directory / filename).is_file():
                return directory / filename
        raise FileNotFoundError(f'{self.name}: no recorded layout in {directory}')

    def finish_episode(self, directory, split, result):
        from core.common.episode_output import EpisodeOutput

        EpisodeOutput(directory).finish(split, result, self.layout_source)


def task_for(name, config):
    module = import_module(f'tasks.{name}.task')
    task_type = getattr(module, 'Task', None)
    if (not isinstance(task_type, type) or task_type is TaskLifecycle
            or not issubclass(task_type, TaskLifecycle)
            or task_type.__module__ != module.__name__):
        raise TypeError(f'{name} must define its own Task subclass of TaskLifecycle')
    return task_type(name, config)


def load_task(name):
    root = configure(name)
    path = root / 'src/tasks' / name / 'configs/collection.json'
    return task_for(name, json.loads(path.read_text()))


def native_arguments(task, split, gpu, seed, episode, batch_seed, output, extra=()):
    native_task = load_task(task)
    return native_task.native_arguments(split, gpu, seed, episode, batch_seed,
                                        Path(output)) + list(extra)
