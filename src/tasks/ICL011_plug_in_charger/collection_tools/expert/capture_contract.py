"""T11 five-camera RGBD output contract; head uses the shared custom profile."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from core.common.multi_camera_capture import CAMERA_FILES as NATIVE_CAMERA_FILES
from core.common.multi_camera_capture import THIRD_PERSON_CAMERA_FILES
CAMERA_FILES = {**NATIVE_CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
CAMERA_NAMES = tuple(CAMERA_FILES)
CAPTURE_PROFILE = 't11_five_camera_rgbd_v1'
DATASET_SCHEMA = 't11_episode_v3_five_camera'
