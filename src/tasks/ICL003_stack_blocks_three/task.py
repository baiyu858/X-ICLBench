"""Collection lifecycle for ICL003."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    layout_sources = ('source_layout.json',)
