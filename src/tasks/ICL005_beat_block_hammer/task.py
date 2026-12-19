"""Collection lifecycle for ICL005."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    pass_robodojo_root = False
    layout_sources = ('official_layout.json', 'source_layout.json')

    def hard_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._common_arguments(gpu, seed, output) + [
            '--hard', '--episode-index', str(slot), '--batch-seed', str(batch_seed)
        ]
