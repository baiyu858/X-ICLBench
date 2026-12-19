"""Collection lifecycle for ICL057."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    native_options = ('--mode', 'expert')
    layout_sources = ('layout.json', 'source_layout.json')
