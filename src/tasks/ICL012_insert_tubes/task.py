"""Collection lifecycle for ICL012."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    native_options = ('--record-video', '--execution-profile', 'fast30')
    layout_sources = ('source_layout.json',)
