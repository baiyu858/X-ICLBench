"""Keep IsaacLab's physics-to-render transport enabled before scene creation."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def configure_render_sync(config):
    """Use PhysX Fabric and IsaacLab.forward() on every camera render.

    Isaac Sim 5 can initialize the GPU physics context (disabling USD pose
    writes) before RoboDojo selects CPU physics. Without a Fabric interface
    neither transport then publishes moving poses to Hydra. Selecting Fabric
    explicitly before constructing the native scene keeps those paths aligned.
    This selects pose transport, not the physics device or camera parameters.
    """
    from omegaconf import OmegaConf
    OmegaConf.update(config, 'sim.use_fabric', True, force_add=True)
    return config

def render_sync_diagnostics(env):
    """Fail before recording if the requested pose transport did not initialize."""
    import carb
    context = env.sim.sim
    enabled = bool(context.is_fabric_enabled())
    report = {'transport': 'physx_fabric', 'fabric_interface_enabled': enabled, 'physics_device': str(context.device), 'render_mode': getattr(context.render_mode, 'name', str(context.render_mode)), 'usd_pose_writes': carb.settings.get_settings().get('/physics/updateToUsd')}
    if not enabled:
        raise RuntimeError(f'Physics-to-render Fabric transport is unavailable: {report}')
    if 'NO_GUI_OR_RENDERING' in report['render_mode'] or 'NO_RENDERING' in report['render_mode']:
        raise RuntimeError(f'Camera rendering is disabled: {report}')
    return report
