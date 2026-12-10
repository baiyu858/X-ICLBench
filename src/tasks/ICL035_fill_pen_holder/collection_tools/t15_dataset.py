"""Compatibility entry for the shared five-camera dataset contract."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from core.common.five_camera_dataset import CAMERAS, export_trajectories, validate_dataset
