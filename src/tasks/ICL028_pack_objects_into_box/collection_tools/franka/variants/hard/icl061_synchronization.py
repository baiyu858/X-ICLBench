"""Compatibility import for the shared Franka collection helper."""
from pathlib import Path
import sys

source_root = str(Path(__file__).resolve().parents[6])
if source_root not in sys.path:
    sys.path.insert(0, source_root)

from core.common.franka.collection_tools.capture import capture_step, pose_matrix, world_tcp
