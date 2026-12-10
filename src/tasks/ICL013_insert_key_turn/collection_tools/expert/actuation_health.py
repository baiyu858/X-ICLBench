"""Wake sleeping native articulations for motor targets; never move poses directly."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def wake_for_target(arm, joints, grip):
    measured = arm.robot.get_joint_positions()
    moving = np.max(np.abs(np.asarray(joints) - measured[arm.arm])) > 1e-05 or np.max(np.abs(float(grip) - measured[arm.grip])) > 1e-05
    if not moving:
        return
    if not hasattr(arm, '_actuation_sleep_query'):
        from pxr import PhysicsSchemaTools, Sdf, UsdUtils
        import omni.physx
        path = str(arm.robot.key.root_physx_view.prim_paths[0])
        arm._actuation_sleep_query = (omni.physx.get_physx_simulation_interface(), UsdUtils.StageCache.Get().GetId(arm.env.stage).ToLongInt(), PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path)))
    (interface, stage_id, body) = arm._actuation_sleep_query
    record = arm.env.result.setdefault('actuation_sleep', {}).setdefault(str(arm.index), dict(checks=0, wakeups=0, policy='wake only on measured sleeping state and nontrivial motor target; no state reset'))
    record['checks'] += 1
    if interface.is_sleeping(stage_id, body):
        interface.wake_up(stage_id, body)
        record['wakeups'] += 1
