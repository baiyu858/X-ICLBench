"""ICL009 physical toy-camera aiming runtime."""

import os
from pathlib import Path

RESOURCE_ROOT = Path(os.environ.get("ICL009_RESOURCE_ROOT", Path(__file__).resolve().parents[1]))
