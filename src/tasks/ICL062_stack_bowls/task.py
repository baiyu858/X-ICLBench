"""Collection lifecycle for ICL062."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):
    native_options = ('--motion-profile', 'fast', '--joint-speed', '1.5', '--ee-speed', '0.3')
    layout_sources = ('layout.json', 'source_layout.json')
