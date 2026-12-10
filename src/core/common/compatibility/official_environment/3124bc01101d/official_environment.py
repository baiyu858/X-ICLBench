"""Visual-only customization of native RoboDojo environments.

Do not compose the adapted tabletop, move bases/objects, or override physics here.
The task's native loaders and saved layout own all non-camera scene properties.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import math
import copy
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from contextlib import contextmanager
from pathlib import Path
from core.common.camera_profile import OFFICIAL_CAMERA_POSITION, OFFICIAL_CAMERA_QUATERNION, OFFICIAL_FOCAL_LENGTH, OFFICIAL_HORIZONTAL_APERTURE, OFFICIAL_VERTICAL_APERTURE, OFFICIAL_RESOLUTION, OFFICIAL_SENSOR_FPS
CAMERA_TYPE = 'ego2sim_official_visual_only'
CLEAN_TABLE_COLOR_RGB = (0.352332, 0.250585, 0.149786)
CLEAN_TABLE_COLOR_SOURCE = 'ICL011_plug_in_charger/reports/expert/episode002/result.json:visual_overrides.color_rgb'

@dataclass(frozen=True)
class CameraProfile:
    position: tuple = OFFICIAL_CAMERA_POSITION
    quaternion_wxyz: tuple = OFFICIAL_CAMERA_QUATERNION
    resolution: tuple = OFFICIAL_RESOLUTION
    focal_length_mm: float = OFFICIAL_FOCAL_LENGTH
    horizontal_aperture_mm: float = OFFICIAL_HORIZONTAL_APERTURE
    vertical_aperture_mm: float = OFFICIAL_VERTICAL_APERTURE
    clipping_range_m: tuple = (0.03, 10.0)
    fps: int | None = OFFICIAL_SENSOR_FPS
    camera_name: str = 'cam_head'
    native_camera: bool = False

    def __post_init__(self):
        for name in ('position', 'quaternion_wxyz', 'resolution', 'clipping_range_m'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for (value, size) in ((self.position, 3), (self.quaternion_wxyz, 4), (self.clipping_range_m, 2)):
            if len(value) != size or not all((math.isfinite(x) for x in value)):
                raise ValueError('Invalid camera pose or clipping range')
        if sum((x * x for x in self.quaternion_wxyz)) < 1e-12:
            raise ValueError('Camera quaternion must be nonzero')
        if len(self.resolution) != 2 or any((not isinstance(x, int) or x <= 0 for x in self.resolution)):
            raise ValueError('Camera resolution must contain two positive integers')
        if self.fps is not None and (not isinstance(self.fps, int) or self.fps <= 0):
            raise ValueError('Camera FPS must be a positive integer')
        if not 0 < self.clipping_range_m[0] < self.clipping_range_m[1]:
            raise ValueError('Invalid camera clipping range')
        if any((not math.isfinite(x) or x <= 0 for x in (self.focal_length_mm, self.horizontal_aperture_mm, self.vertical_aperture_mm))):
            raise ValueError('Camera optics must be positive finite lengths')
        if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', self.camera_name):
            raise ValueError('Invalid camera name')

    @property
    def camera_type(self):
        if self == DEFAULT_CAMERA_PROFILE:
            return CAMERA_TYPE
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]
        return CAMERA_TYPE + '_' + digest
DEFAULT_CAMERA_PROFILE = CameraProfile()

def configure_cameras(config, profile=DEFAULT_CAMERA_PROFILE):
    """Change only camera settings; keep robot, scene, task and physics configs."""
    if profile.camera_name not in config.camera:
        raise ValueError(f'Official config has no camera {profile.camera_name}')
    head = config.camera[profile.camera_name].camera
    if not profile.native_camera:
        head.type = profile.camera_type
    head.pos = list(profile.position)
    norm = math.sqrt(sum((x * x for x in profile.quaternion_wxyz)))
    head.ori = [x / norm for x in profile.quaternion_wxyz]
    if profile.native_camera:
        if 'default_frequency' not in config.camera:
            config.camera.default_frequency = None
    else:
        config.camera.default_frequency = profile.fps
    return config

def register_camera_type(profile=DEFAULT_CAMERA_PROFILE):
    if profile.native_camera:
        return None
    from env.camera_manager.camera_manager import REAL_MAP
    REAL_MAP[profile.camera_type] = {'resolution': tuple(profile.resolution), 'focal_length': profile.focal_length_mm / 10, 'horizontal_aperture': profile.horizontal_aperture_mm / 10, 'vertical_aperture': profile.vertical_aperture_mm / 10, 'clipping_range': tuple(profile.clipping_range_m)}
    return profile.camera_type

def load_official_config(repo, task_name, gpu, seed, *, embodiment='arx_x5', camera_profile=DEFAULT_CAMERA_PROFILE, enable_scene_query_support=False, capture_depth=False):
    """Load the task's native configs, changing only runtime selection and cameras."""
    import yaml
    from omegaconf import OmegaConf
    if not all((re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', name) for name in (task_name, embodiment))):
        raise ValueError('Invalid task or embodiment name')
    if gpu < 0 or seed < 0:
        raise ValueError('GPU and seed must be nonnegative')
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from core.common.asset_paths import asset_root, curobo_config_path
    import env.global_configs as paths
    root = asset_root(repo)
    paths.ASSETS_PATH = str(root)
    paths.OBJECTS_PATH = str(root / 'Object' / paths.BENCHMARK)
    paths.ROBOTS_PATH = str(root / 'Robots')
    from utils.pipeline_utils import process_config

    def read(path):
        return yaml.safe_load((repo / path).read_text())
    preset = read(Path('env_cfg') / (embodiment + '.yml'))
    cfg = {section: read(Path('env_cfg') / section / (name + '.yml')) for (section, name) in preset['config'].items()}
    cfg.update(task_env=read(Path('task/RoboDojo/config') / (task_name + '.yml')), eval_cfg=preset)
    (cfg, _) = process_config(OmegaConf.create(cfg), task_name)
    cfg.sim.scene.num_envs = 1
    cfg.sim.seed = [seed]
    cfg.sim.enable_scene_query_support = bool(enable_scene_query_support)
    cfg.robot.planner_device = f'cuda:{gpu}'
    cfg.robot.planner_override_path = str(curobo_config_path(repo))
    cfg.camera.annotator.capture_device = f'cuda:{gpu}'
    if capture_depth:
        from omegaconf import OmegaConf
        for camera_name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            OmegaConf.update(cfg, f'camera.annotator.{camera_name}.distance_to_image_plane_capture.type', 'distance_to_image_plane', force_add=True)
            OmegaConf.update(cfg, f'camera.annotator.{camera_name}.distance_to_image_plane_capture.device', 'cpu', force_add=True)
    return configure_cameras(cfg, camera_profile)

@contextmanager
def native_scene_query_support(enabled, task_class=None):
    """Apply the opt-in to IsaacLab's config before the native scene is built.

    RoboDojo BaseEnv converts only selected task sim fields. Its setup hook is
    the last point before gym.make creates the SimulationContext; setting the
    task's OmegaConf field alone does not enable PhysX scene queries.
    """
    if not enabled:
        yield
        return
    from env.environment.base_env import BaseEnv
    classes = []
    for cls in (BaseEnv, task_class):
        if isinstance(cls, type) and cls not in classes and callable(getattr(cls, 'setup_sim_cfg', None)):
            classes.append(cls)
    originals = []
    for cls in classes:
        original = cls.setup_sim_cfg
        had_local = 'setup_sim_cfg' in cls.__dict__
        local_original = cls.__dict__.get('setup_sim_cfg')

        def setup_sim_cfg(env, config, _original=original):
            _original(env, config)
            env.sim_cfg.sim.enable_scene_query_support = True
            if not bool(env.sim_cfg.sim.enable_scene_query_support):
                raise RuntimeError('Scene-query support did not reach the native simulator config')
        originals.append((cls, had_local, local_original))
        cls.setup_sim_cfg = setup_sim_cfg
    try:
        yield
    finally:
        for (cls, had_local, local_original) in reversed(originals):
            if had_local:
                cls.setup_sim_cfg = local_original
            else:
                delattr(cls, 'setup_sim_cfg')

def create_official_environment(repo, task_name, gpu, seed, app, layout, *, table_color=CLEAN_TABLE_COLOR_RGB, camera_profile=DEFAULT_CAMERA_PROFILE, embodiment='arx_x5', enable_scene_query_support=False, capture_depth=False):
    """Create/reset a native task after launch_official_app; return env, cfg, visuals.

    Task-specific planning and reward checks stay with the caller. Reapply table
    color after any later reset because native reset can recreate the table.
    """
    color = validate_table_color(table_color) if table_color is not None else None
    cfg = load_official_config(repo, task_name, gpu, seed, embodiment=embodiment, camera_profile=camera_profile, enable_scene_query_support=enable_scene_query_support, capture_depth=capture_depth)
    register_camera_type(camera_profile)
    from task.RoboDojo import task_registry
    (_, task_class) = task_registry.load_task_class(task_name)
    with native_scene_query_support(enable_scene_query_support, task_class=task_class):
        env = task_class(cfg, app)
    if enable_scene_query_support and (not bool(cfg.sim.enable_scene_query_support)):
        env.close()
        raise RuntimeError('Scene-query support is disabled on the constructed native task environment')
    try:
        with native_scene_query_support(enable_scene_query_support, task_class=task_class):
            visuals = reset_official_environment(env, layout, seed, table_color=color)
        visuals['camera_profile'] = asdict(camera_profile)
        if camera_profile.native_camera:
            visuals['camera_profile'] = {'camera_name': camera_profile.camera_name, 'position': list(camera_profile.position), 'quaternion_wxyz': list(camera_profile.quaternion_wxyz), 'native_camera': True, 'recording_fps': camera_profile.fps, 'type': cfg.camera[camera_profile.camera_name].camera.type, 'sensor_frequency': cfg.camera.default_frequency}
    except BaseException as exc:
        try:
            env.close()
        except Exception as cleanup_error:
            exc.add_note(f'Cleanup also failed: {cleanup_error}')
        raise
    return (env, cfg, visuals)

def complete_native_fixture_layout(layout, scene_config):
    """Keep native fixtures when a caller supplies only task object poses.

    Native saved-layout loading replaces the scene rather than merging it.
    Fill omitted fixtures from the loaded official scene config; an explicit
    entry (including None) remains authoritative. Never synthesize geometry
    or overwrite the caller's object layout.
    """
    from omegaconf import OmegaConf
    if OmegaConf.is_config(scene_config):
        scene_config = OmegaConf.to_container(scene_config, resolve=True)
    completed = copy.deepcopy(layout)
    for name in ('Room', 'Table', 'Ground', 'Light', 'Background'):
        if name not in completed and name in scene_config:
            completed[name] = copy.deepcopy(scene_config[name])
            if name == 'Background' and isinstance(completed[name], dict):
                background = completed[name]
                if 'category_name' not in background and background.get('default'):
                    background['category_name'] = background['default']
    return completed

def reset_official_environment(env, layout, seed, *, table_color=CLEAN_TABLE_COLOR_RGB):
    """Reset through native loaders and reapply only the table's visual color."""
    color = validate_table_color(table_color) if table_color is not None else None
    env.success = [True]
    manager = env.scene_manager.layout_manager
    native_layout = complete_native_fixture_layout(layout, manager.scene_config)
    manager.set_saved_layout(0, native_layout)
    env.reset(seed=[seed])
    env.scene_manager.apply_saved_poses(env_idx_list=[0])
    visuals = {'table_path': None, 'color_rgb': None, 'physics_modified': False}
    if color is not None:
        table = env.scene_manager._tables[0]
        if table is None:
            raise ValueError('Task has no table; use table_color=None to retain native visuals')
        visuals = apply_table_color(env.scene_manager.stage, table.prim_path, color, table_object=table)
    return visuals

def validate_table_color(color):
    color = tuple((float(value) for value in color))
    if len(color) != 3 or any((not math.isfinite(value) or not 0 <= value <= 1 for value in color)):
        raise ValueError('Table color must contain three finite RGB values in [0,1]')
    return color

def apply_table_color(stage, table_path, color, table_object=None):
    """Bind a visual-only PreviewSurface using Isaac's native prim/material APIs."""
    import numpy as np
    from isaacsim.core.api.materials.preview_surface import PreviewSurface
    color = validate_table_color(color)
    if table_object is None:
        raise ValueError('table_object is required to use Isaac Sim native visual material APIs')
    table_path = str(table_path)
    material_path = table_path.rstrip('/') + '/Ego2SimVisualColor'
    material = PreviewSurface(material_path, color=np.asarray(color, dtype=np.float32))
    table_object.apply_visual_material(material, weaker_than_descendants=False)
    return {'table_path': table_path, 'color_rgb': list(color), 'physics_modified': False}
