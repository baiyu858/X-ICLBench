"""Collection lifecycle for ICL035."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    native_options = ('--motion-time-scale', '0.75')
    layout_sources = ('runtime_layout.json', 'source_layout.json')
