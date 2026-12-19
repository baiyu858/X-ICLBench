"""Collection lifecycle for ICL001."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    layout_sources = ('source_layout.json',)

    def clean_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._legacy_arguments(gpu, seed, output)

    def hard_arguments(self, gpu, seed, slot, batch_seed, output):
        return self._legacy_arguments(gpu, seed, output) + [
            '--hard', '--hard-episode-index', str(slot), '--hard-batch-seed', str(batch_seed)
        ]

    @staticmethod
    def _legacy_arguments(gpu, seed, output):
        import os
        return [
            os.environ['ROBODOJO_ROOT'], '--device', f'cuda:{gpu}', '--headless',
            '--phase', 'place', '--execution-mode', 'motion-plan', '--seed', str(seed),
            '--layout-id', '0', '--record', str(output / 'video.mp4'), '--record-all-cameras'
        ]
