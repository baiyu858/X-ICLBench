"""Collection lifecycle for ICL020."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    layout_sources = ('source_layout.json',)

    pass_robodojo_root = False

    def clean_arguments(self, gpu, seed, slot, batch_seed, output):
        return ['--gpu', str(gpu), '--seed', str(seed), '--output-dir', str(output)]

    def hard_arguments(self, gpu, seed, slot, batch_seed, output):
        return self.clean_arguments(gpu, seed, slot, batch_seed, output) + [
            '--hard', '--hard-episode-index', str(slot), '--hard-batch-seed', str(batch_seed)
        ]
