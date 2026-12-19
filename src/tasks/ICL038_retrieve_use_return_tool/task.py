"""Collection lifecycle for ICL038."""
from collection_pipeline.task import TaskLifecycle


class Task(TaskLifecycle):

    pass_robodojo_root = False
    clean_options = ('--layout-jitter',)
    layout_sources = ('official_layout.json', 'source_layout.json')
