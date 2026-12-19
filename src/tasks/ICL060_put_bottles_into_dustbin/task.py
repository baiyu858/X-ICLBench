"""Collection lifecycle for ICL060."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    layout_sources = ('source_layout.json', 'layout.json')

    def hard_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._common_arguments(gpu, seed, output) + [
            '--hard', '--layout-index', str(slot), '--hard-batch-seed', str(batch_seed)
        ]
