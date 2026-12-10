"""Task-local stable PGS integration at the native 250 Hz control/data rate."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import math
SUBSTEPS = 1
NATIVE_SOLVER = 'PGS'

def configure_substeps(cfg, count=SUBSTEPS):
    if type(count) is not int or count < 1:
        raise ValueError('Positive integer substep count required')
    dt = float(cfg.sim.dt)
    decimation = int(cfg.decimation)
    if dt <= 0 or decimation < 1:
        raise ValueError('Invalid native integration configuration')
    cfg.sim.dt = dt / count
    cfg.decimation = decimation * count
    cfg.sim.physx.enable_stabilization = False
    cfg.sim.physx.solver_type = 0
    assert math.isclose(float(cfg.sim.dt) * int(cfg.decimation), dt * decimation, rel_tol=1e-12)

@contextmanager
def dynamic_substeps():
    from env.environment.base_env import BaseEnv
    original = BaseEnv.setup_sim_cfg

    def setup(env, config):
        original(env, config)
        configure_substeps(env.sim_cfg)
    BaseEnv.setup_sim_cfg = setup
    try:
        yield
    finally:
        BaseEnv.setup_sim_cfg = original

def audit_integration(env, logical_dt):
    native = env.sim
    physics_dt = float(native.sim.get_physics_dt())
    control_dt = float(native.step_dt)
    if not math.isclose(control_dt, logical_dt, abs_tol=1e-10):
        raise RuntimeError('Hard control/data clock differs from actual integrated time')
    if not math.isclose(physics_dt * SUBSTEPS, logical_dt, abs_tol=1e-10):
        raise RuntimeError('Hard native physics substeps missing')
    context = native.sim.get_physics_context()
    solver = str(context.get_solver_type()).upper()
    stabilization = bool(context.is_stablization_enabled())
    if solver != NATIVE_SOLVER or stabilization:
        raise RuntimeError('Hard native solver/integration profile mismatch')
    return dict(native_solver_type=solver, physics_dt_s=physics_dt, physics_hz=1 / physics_dt, substeps=SUBSTEPS, control_dt_s=control_dt, recorded_state_hz=1 / logical_dt, stabilization_enabled=stabilization, pose_or_velocity_resets=False)
