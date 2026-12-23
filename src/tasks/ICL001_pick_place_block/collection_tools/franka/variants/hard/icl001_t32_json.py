"""Compatibility import for the shared Franka T32 JSON adapter."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from franka_config.t32_json import align_episode,read_metadata,validate_json
