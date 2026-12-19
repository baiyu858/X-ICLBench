"""Collection lifecycle for ICL013."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    native_options = ('--layout-source', 'generated', '--record-video', '--execution-profile', 'fast30')
    layout_sources = ('runtime_layout.json', 'source_layout.json')
