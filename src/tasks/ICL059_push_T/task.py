"""Collection lifecycle for ICL059."""
import os

from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    layout_sources = ('layout.json', 'source_layout.json')

    def clean_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._push_arguments('clean', gpu, seed, slot, batch_seed, output)

    def hard_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._push_arguments('hard', gpu, seed, slot, batch_seed, output) + [
            '--hard-batch-seed', str(batch_seed)
        ]

    def _push_arguments(self, split, gpu, seed, slot, batch_seed, output):
        args = ['--render-gpu', str(gpu), '--seed', str(seed),
                '--output-dir', str(output), '--robodojo-root',
                os.environ['ROBODOJO_ROOT'], '--split', split, '--layout-episode', str(slot)]
        return args
