"""Collection lifecycle for ICL015."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    layout_sources = ('layout.json', 'source_layout.json')
