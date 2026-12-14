"""Compatibility import for the shared Franka collection helper."""
from pathlib import Path
import sys

source_root = str(Path(__file__).resolve().parents[5])
if source_root not in sys.path:
    sys.path.insert(0, source_root)

from core.common.franka.collection_tools.planning import plan_grasp_candidates, top_down_quaternion
