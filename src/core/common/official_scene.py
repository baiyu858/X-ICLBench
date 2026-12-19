"""Versioned native-scene interface for new collectors; no adapted scene imports."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import colorsys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from core.common.official_environment import CameraProfile, create_official_environment, reset_official_environment, validate_table_color, native_scene_query_support, CLEAN_TABLE_COLOR_RGB, CLEAN_TABLE_COLOR_SOURCE
from core.common.official_launch import launch_official_app, prepare_cuda_launch

def current_camera_profile():
    """Return the shared head profile validated by the T11 successful episodes."""
    from core.common.official_environment import DEFAULT_CAMERA_PROFILE
    return DEFAULT_CAMERA_PROFILE

def neutral_table_color(seed):
    """Match the current deterministic T11 brown/khaki color policy."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    hue = 0.065 + 0.055 * (seed * 0.6180339887498949 % 1.0)
    saturation = 0.35 + 0.25 * (seed * 0.4142135623730951 % 1.0)
    value = 0.32 + 0.26 * (seed * 0.7320508075688772 % 1.0)
    return tuple((round(channel, 6) for channel in colorsys.hsv_to_rgb(hue, saturation, value)))

@dataclass(frozen=True)
class OfficialSceneProfile:
    camera: CameraProfile = field(default_factory=current_camera_profile)
    table_color_mode: str = 'fixed'
    fixed_table_color: tuple = CLEAN_TABLE_COLOR_RGB
    embodiment: str = 'arx_x5'

    def __post_init__(self):
        if not isinstance(self.camera, CameraProfile):
            raise ValueError('Expected a CameraProfile')
        self.camera.require_official()
        if self.table_color_mode not in ('seeded', 'fixed', 'native'):
            raise ValueError('Table color mode must be seeded, fixed or native')
        object.__setattr__(self, 'fixed_table_color', validate_table_color(self.fixed_table_color))

    def table_color(self, seed):
        sampled = neutral_table_color(seed)
        if self.table_color_mode == 'native':
            return None
        return sampled if self.table_color_mode == 'seeded' else self.fixed_table_color

    def metadata(self, seed):
        color = self.table_color(seed)
        policy = 't11_episode002_clean_fixed_v1' if self.table_color_mode == 'fixed' and color == CLEAN_TABLE_COLOR_RGB else self.table_color_mode
        return {'interface_version': 'official_scene_v1', 'profile': asdict(self), 'seed': seed, 'table_color_rgb': color, 'color_policy': policy, 'table_color_source': CLEAN_TABLE_COLOR_SOURCE if policy == 't11_episode002_clean_fixed_v1' else None}
DEFAULT_SCENE_PROFILE = OfficialSceneProfile()

def create_official_scene(repo, task_name, gpu, seed, app, layout, *, profile=DEFAULT_SCENE_PROFILE, native_config=None, task_factory=None, enable_scene_query_support=False, capture_depth=False):
    """Create from an explicit saved layout; return (env, config, visual metadata)."""
    if (native_config is None) != (task_factory is None):
        raise ValueError('Custom tasks require both native_config and task_factory')
    if native_config is None:
        (env, config, visuals) = create_official_environment(repo, task_name, gpu, seed, app, layout, table_color=profile.table_color(seed), camera_profile=profile.camera, embodiment=profile.embodiment, enable_scene_query_support=enable_scene_query_support, capture_depth=capture_depth)
    else:
        from core.common.official_environment import configure_cameras, register_camera_type
        config = configure_cameras(native_config, profile.camera)
        config.sim.enable_scene_query_support = bool(enable_scene_query_support)
        register_camera_type(profile.camera)
        with native_scene_query_support(enable_scene_query_support, task_class=task_factory):
            env = task_factory(config, app)
        if enable_scene_query_support and (not bool(env.sim_cfg.sim.enable_scene_query_support)):
            env.close()
            raise RuntimeError('Scene-query support is disabled on the constructed native task environment')
        try:
            visuals = reset_official_environment(env, layout, seed, table_color=profile.table_color(seed))
            visuals['camera_profile'] = asdict(profile.camera)
        except BaseException:
            env.close()
            raise
    env._official_scene_profile = profile
    visuals['scene_query_support'] = bool(enable_scene_query_support)
    visuals['scene_interface'] = profile.metadata(seed)
    return (env, config, visuals)

def reset_official_scene(env, layout, seed, *, profile=DEFAULT_SCENE_PROFILE):
    """Reset using the same profile as creation, reapplying seed-based table color."""
    if getattr(env, '_official_scene_profile', None) != profile:
        raise ValueError('Reset must use the profile passed to create_official_scene')
    if getattr(env, '_shared_hard_layer', None) is not None:
        from core.common.hard_scene import clear_hard_scene
        clear_hard_scene(env)
    visuals = reset_official_environment(env, layout, seed, table_color=profile.table_color(seed))
    visuals['camera_profile'] = asdict(profile.camera)
    visuals['scene_interface'] = profile.metadata(seed)
    return visuals

@contextmanager
def official_scene(repo, task_name, physical_gpu, seed, layout, *, profile=DEFAULT_SCENE_PROFILE, isolate_cuda=True):
    """Own one app/environment in a fresh process; yield (env, config, metadata)."""
    profile.table_color(seed)
    selection = prepare_cuda_launch(physical_gpu, isolate_cuda=isolate_cuda)
    app = env = None
    try:
        app = launch_official_app(repo, physical_gpu, isolate_cuda=isolate_cuda)
        (env, config, visuals) = create_official_scene(repo, task_name, selection['cuda_gpu'], seed, app, layout, profile=profile)
        visuals['gpu_selection'] = selection
        yield (env, config, visuals)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close(wait_for_replicator=False)
