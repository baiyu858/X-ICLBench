"""Task-local rubber-pad contact material and measured grasp diagnostics."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def configure_bowls(episode):
    from pxr import Usd, UsdPhysics, PhysxSchema
    report = {}
    for (label, obj) in episode.native_objects.items():
        prim = episode.stage.GetPrimAtPath(obj.prim_path)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSolverPositionIterationCountAttr(32)
        body.CreateSolverVelocityIterationCountAttr(8)
        colliders = []
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                contact = PhysxSchema.PhysxCollisionAPI.Apply(child)
                contact.CreateContactOffsetAttr(0.001)
                contact.CreateRestOffsetAttr(0.0)
                colliders.append(str(child.GetPath()))
        if not colliders:
            raise RuntimeError(f'{label}: no live bowl collider')
        report[label] = dict(solver_position_iterations=32, solver_velocity_iterations=8, contact_offset_m=0.001, rest_offset_m=0.0, colliders=colliders, mass_and_friction_preserved=True, forced_sleep=False)
    episode.result['bowl_contact_numerics'] = report

def configure_pads(episode):
    from pxr import UsdShade, UsdPhysics, PhysxSchema
    path = '/World/ICL062RubberPads'
    mat = UsdShade.Material.Define(episode.stage, path)
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(1.6)
    physics.CreateDynamicFrictionAttr(1.4)
    physics.CreateRestitutionAttr(0)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr('max')
    for arm in episode.arms:
        for link in ('link7', 'link8'):
            prim = episode.stage.GetPrimAtPath(arm.root_path + '/' + link)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose='physics')
    episode.result['finger_pad_material'] = dict(static_friction=1.6, dynamic_friction=1.4, friction_combine_mode='max', restitution=0.0, scope='task_local_rubber_pad_material_only')

def diagnostics(episode, arm, label, phase):
    from core.common.native_x5 import numpy_value
    (p, r) = arm.pose()
    (obj_p, obj_r) = episode.pose(label)
    report = dict(phase=phase, label=label, step=episode.step_count, link6_position_m=p.tolist(), object_position_m=obj_p.tolist(), object_up_dot=float(obj_r[2, 2]), finger_joints_m=arm.robot.get_joint_positions()[arm.grip].tolist(), fingers={})
    for (name, view) in arm.finger_views.items():
        (position, quat) = view.get_world_poses()
        report['fingers'][name] = dict(position_m=numpy_value(position).reshape(3).tolist(), quaternion_wxyz=numpy_value(quat).reshape(4).tolist())
    episode.result.setdefault('grasp_measurements', []).append(report)
    return report
