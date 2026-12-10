"""CPU-readable official mounts and capture settings; no scene USD templates."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import os
from pathlib import Path

def official_repo(repo=None):
    if repo is not None:
        return Path(repo)
    configured = os.environ.get('ROBODOJO_ROOT')
    if configured:
        return Path(configured)
    for parent in Path(__file__).resolve().parents:
        candidate = parent / 'RoboDojo'
        if (candidate / 'env_cfg/arx_x5.yml').is_file():
            return candidate
    raise FileNotFoundError('Set ROBODOJO_ROOT to the official RoboDojo checkout')

def robot_mounts(repo=None):
    import yaml
    repo = official_repo(repo)
    preset = yaml.safe_load((repo / 'env_cfg/arx_x5.yml').read_text())
    config = repo / 'env_cfg/robot' / (preset['config']['robot'] + '.yml')
    return yaml.safe_load(config.read_text())['robots']

def capture_profile():
    from core.common.camera_profile import OFFICIAL_CAMERA_POSITION, OFFICIAL_CAMERA_QUATERNION, OFFICIAL_RESOLUTION, OFFICIAL_FOCAL_LENGTH, OFFICIAL_HORIZONTAL_APERTURE, OFFICIAL_VERTICAL_APERTURE, RECORDING_FPS
    from core.common.official_environment import CLEAN_TABLE_COLOR_RGB
    return {'camera': {'position': list(OFFICIAL_CAMERA_POSITION), 'quaternion_wxyz': list(OFFICIAL_CAMERA_QUATERNION), 'resolution': list(OFFICIAL_RESOLUTION), 'focal_length_mm': OFFICIAL_FOCAL_LENGTH}, 'horizontal_aperture_mm': OFFICIAL_HORIZONTAL_APERTURE, 'vertical_aperture_mm': OFFICIAL_VERTICAL_APERTURE, 'clean_table_color_rgb': list(CLEAN_TABLE_COLOR_RGB), 'physics_dt_s': 1 / 240, 'video_fps': RECORDING_FPS}
