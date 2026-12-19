"""Collection lifecycle for ICL011."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    native_options = ('--execution-profile', 'fast30', '--isolate-gpu')
    layout_sources = ('source_layout.json',)
