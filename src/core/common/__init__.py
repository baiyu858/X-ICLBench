"""Common robot runtime, with explicitly selected task compatibility modules.

Each worker runs one task. Its manifest chooses the same implementations that
were previously bundled with that task; no planner or physics policy is merged.
"""
from pathlib import Path

from collection_pipeline.module_registry import module_paths

_common = Path(__file__).parent
__path__ = list(dict.fromkeys([str(p.parent) for p in module_paths().values()
                             if p.parent != _common] + [str(_common)]))
