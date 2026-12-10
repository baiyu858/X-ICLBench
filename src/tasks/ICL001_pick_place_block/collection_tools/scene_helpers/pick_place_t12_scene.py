"""Native official-scene integration for RoboDojo's pick/place lifecycle."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from copy import deepcopy
from pathlib import Path
SUPPORT_SURFACE_Z_M = 0.765
LEGACY_SUPPORT_SURFACE_Z_M = 0.768

def load_profile(repo=None):
    from core.common.official_settings import capture_profile, robot_mounts
    return (capture_profile(), robot_mounts(repo))

def configure_task(config):
    """Configure before RobotManager, camera and render products are created."""
    from omegaconf import OmegaConf
    from core.common.official_environment import configure_cameras, register_camera_type
    from core.common.official_settings import capture_profile
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    profile = capture_profile()
    config.robot.support_surface_z_m = SUPPORT_SURFACE_Z_M
    config.robot.planner_override_path = str(Path(__file__).parent / 't1_curobo.yml')
    config.sim.dt = profile['physics_dt_s']
    state_hz = round(1 / profile['physics_dt_s'])
    video_fps = profile['video_fps']
    if state_hz <= 0 or video_fps <= 0 or state_hz % video_fps:
        raise ValueError('T1 video frequency must divide the physics frequency')
    config.sim.render_interval = state_hz // video_fps
    frequency_settings = dict(OmegaConf.to_container(config.sim.get('frequency_settings', {}), resolve=True) if OmegaConf.is_config(config.sim.get('frequency_settings', {})) else config.sim.get('frequency_settings', {}))
    frequency_settings['/app/runLoops/main/rateLimitFrequency'] = state_hz
    config.sim.frequency_settings = frequency_settings
    config.scene.Background.intensity = 1000
    config.camera.default_frequency = profile['video_fps']
    register_camera_type()
    config = configure_cameras(config)
    return config

def adapt_layout(layout):
    """Move saved objects to the new support height, once, retaining semantics."""
    from omegaconf import OmegaConf
    if layout is None:
        return None
    result = deepcopy(OmegaConf.to_container(layout, resolve=True) if OmegaConf.is_config(layout) else layout)
    table = result.get('Table', {})
    previous = table.get('ego2sim_support_surface_z_m', LEGACY_SUPPORT_SURFACE_Z_M)
    delta = SUPPORT_SURFACE_Z_M - previous
    for object_type in ('Rigid', 'Dynamic', 'Articulation', 'Garment', 'Fluid'):
        for instances in result.get(object_type, {}).values():
            for item in instances:
                if item.get('relative_plane') != 'Table':
                    continue
                if 'default_pos' in item:
                    item['default_pos'][2] += delta
                if 'zlim' in item:
                    item['zlim'] = [z + delta for z in item['zlim']]
    try:
        from .fruit_assets import CATEGORIES, adapt_fruit_instance
    except ImportError:
        from scene_helpers.fruit_assets import CATEGORIES, adapt_fruit_instance
    for (category, instances) in result.get('Rigid', {}).items():
        if category in CATEGORIES:
            for item in instances:
                adapt_fruit_instance(category, item)
    geometry = result.get('Geometry', {})
    table.pop('ego2sim_mat_color', None)
    geometry.pop('ego2sim_tablecloth', None)
    for instances in geometry.values():
        for item in instances:
            if item.get('relative_plane') == 'Table':
                if 'default_pos' in item:
                    item['default_pos'][2] += delta
                if 'zlim' in item:
                    item['zlim'] = [z + delta for z in item['zlim']]
    table['ego2sim_support_surface_z_m'] = SUPPORT_SURFACE_Z_M
    table['default_pos'] = [0.0, -0.05, 0.74]
    table['scale'] = [1.4, 1.1, 0.05]
    result['Table'] = table
    if 'Background' in result:
        result['Background']['intensity'] = 1000
    return result

def disable_fixture(stage, path):
    """Keep native wrapper handles valid while removing duplicate physics."""
    from pxr import Usd, UsdGeom, UsdLux, UsdPhysics
    root = stage.GetPrimAtPath(path)
    if not root.IsValid():
        return
    if root.IsA(UsdGeom.Imageable):
        UsdGeom.Imageable(root).MakeInvisible()
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdLux.LightAPI):
            UsdLux.LightAPI(prim).CreateIntensityAttr(0)

def compose_tabletop(stage, env_root, mat_color=None, background_scene=None):
    """Leave the complete RoboDojo official scene intact."""
    return f'{env_root}/Table'

def validate_interaction_scene(stage, env_root, layout):
    """Reject missing support, disabled object collisions or non-dynamic objects."""
    from pxr import Usd, UsdGeom, UsdPhysics
    table = stage.GetPrimAtPath(f'{env_root}/Table')
    if not table.IsValid():
        raise RuntimeError("T1 must retain RoboDojo's native Table fixture")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
    bounds = cache.ComputeWorldBound(table).ComputeAlignedRange()
    colliders = [prim for prim in Usd.PrimRange(table) if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()]
    if not colliders:
        raise RuntimeError("RoboDojo's native Table must retain an enabled collision shape")
    if abs(float(bounds.GetMax()[2]) - SUPPORT_SURFACE_Z_M) > 0.01:
        raise RuntimeError(f'Native table top {bounds.GetMax()[2]} does not match support z {SUPPORT_SURFACE_Z_M}')
    objects = []
    for instances in layout.get('Rigid', {}).values():
        for item in instances:
            prim = stage.GetPrimAtPath(item['prim_path'])
            descendants = list(Usd.PrimRange(prim)) if prim.IsValid() else []
            colliders = [p for p in descendants if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
            bodies = [p for p in descendants if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() and (not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get())]
            if not colliders or not bodies:
                raise RuntimeError(f"T1 {item.get('label')} requires a dynamic body and enabled colliders")
            objects.append({'label': item.get('label'), 'colliders': len(colliders), 'dynamic_bodies': len(bodies)})
    return {'tabletop': 'RoboDojo native official scene', 'support_top_world_z_m': bounds.GetMax()[2], 'objects': objects}

def bind_scene_lifecycle(task):
    """Apply the adaptation before every spawn/reset, not after settling."""
    manager = task.scene_manager
    load_saved = manager.layout_manager.load_saved_layout
    reload_scene = manager.reload_env_scene

    def load_layout(env_idx):
        return adapt_layout(load_saved(env_idx))

    def reload_env(env_id, object_types=None):
        reload_scene(env_id, object_types)
        env_root = manager.env_roots[env_id]
        compose_tabletop(manager.stage, env_root, background_scene=getattr(task, 'background_scene', None))
        table = manager._tables[env_id]
        if table is None:
            raise RuntimeError('RoboDojo native Table wrapper is unavailable')
        from core.common.official_environment import apply_table_color, CLEAN_TABLE_COLOR_RGB
        task.table_visual_report = apply_table_color(manager.stage, table.prim_path, CLEAN_TABLE_COLOR_RGB, table_object=table)
        task.tabletop_interaction_report = validate_interaction_scene(manager.stage, env_root, manager.config[f'env{env_id}'])
    manager.layout_manager.load_saved_layout = load_layout
    manager.reload_env_scene = reload_env
