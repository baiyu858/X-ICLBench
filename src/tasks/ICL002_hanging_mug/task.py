"""Collection lifecycle for ICL002."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    layout_sources = ('source_layout.json',)

    def hard_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._common_arguments(gpu, seed, output) + [
            '--generated-hard', '--hard-episode-index', str(slot),
            '--hard-batch-seed', str(batch_seed), '--task-time-limit-s', '30',
            '--measured-carry-preflight'
        ]
