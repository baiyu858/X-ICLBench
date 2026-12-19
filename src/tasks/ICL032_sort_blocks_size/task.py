"""Collection lifecycle for ICL032."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    native_options = ('--run-isaac', '--count', '1', '--max-attempts', '1')
    layout_sources = ('source_layout.json',)
