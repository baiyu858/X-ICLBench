"""Explicit task-local rubber-pad contact; no attachment/pose constraints."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def attained_grasp_targets(choice, position, quaternion):
    import numpy as np
    from .geometry import quaternion_matrix_wxyz
    if 'object_rotation' not in choice:
        return (choice['approach_position'], choice['grasp_position'], choice['rotation'])
    delta = quaternion_matrix_wxyz(quaternion) @ choice['object_rotation'].T

    def moved(p):
        return np.asarray(position) + delta @ (p - choice['object_position'])
    return (moved(choice['approach_position']), moved(choice['grasp_position']), delta @ choice['rotation'])

def wait_grip_convergence(env, arm, label, contact_grip, timeout=1.6):
    """Measured finger convergence, followed by the existing physical trial lift."""
    import numpy as np
    stable = 0.0
    previous = None
    fingers = np.array([])
    speed = float('inf')
    for _ in range(int(timeout / 0.02)):
        env.wait(0.02)
        fingers = np.asarray(arm.robot.get_joint_positions()[arm.grip], float)
        speed = np.inf if previous is None else float(np.max(np.abs(fingers - previous)) / 0.02)
        previous = fingers.copy()
        aperture_ok = bool(np.isfinite(fingers).all() and np.max(np.abs(fingers - contact_grip)) < 0.004)
        stable = stable + 0.02 if aperture_ok and speed < 0.003 else 0.0
        if stable >= 0.1 - 1e-09:
            env.result.setdefault('grip_convergence', []).append(dict(object=label, arm=arm.index, passed=True, expected_contact_grip_m=float(contact_grip), stable_seconds=stable, finger_positions_m=fingers.tolist(), speed_m_s=speed, evidence='measured aperture and convergence; physical trial lift still required'))
            return
    env.result.setdefault('grip_convergence', []).append(dict(object=label, arm=arm.index, passed=False, expected_contact_grip_m=float(contact_grip), stable_seconds=stable, finger_positions_m=fingers.tolist(), speed_m_s=speed if np.isfinite(speed) else None))
    raise RuntimeError(f'{label}: fingers did not converge on the expected two-sided contact aperture')

def diverse_grasp_order(candidates):
    """Cover both pinch directions and flipped wrists before repeating them."""
    from collections import deque
    import re
    groups = {}
    for candidate in candidates:
        name = candidate[0]
        if name.startswith('lock_side_'):
            sign = re.search('lock_side_(-?1)(?:_|$)', name).group(1)
            flip = re.search('lock_side_-?1_([01])_', name)
            family = ('side', sign, flip.group(1) if flip else '0')
        elif name.startswith('lock_balanced_'):
            family = ('balanced', name.split('_')[2])
        elif name.startswith('lock_upper_face_') or name.startswith('lock_adaptive_'):
            match = re.search('lock_upper_face_(-?1)_', name)
            family = ('upper_face', match.group(1) if match else 'unknown', 'adaptive' in name)
        elif name.startswith('key_upper_handle_'):
            sign = re.search('key_upper_handle_(-?1)', name).group(1)
            family = ('key', sign, 'tilted' if '_tilt_' in name else 'straight')
        else:
            family = ('other', name)
        groups.setdefault(family, deque()).append(candidate)
    ordered = []
    while any(groups.values()):
        for values in groups.values():
            if values:
                ordered.append(values.popleft())
    return ordered

def configure_stage_contact(stage):
    from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema
    material = UsdShade.Material.Define(stage, '/World/T13GripperContact')
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.9)
    physics.CreateDynamicFrictionAttr(0.8)
    physics.CreateRestitutionAttr(0.0)
    count = 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        path = str(prim.GetPath())
        if '/robot' not in path or not any(('/' + link + '/' in path for link in ('link7', 'link8'))):
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose='physics')
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateTorsionalPatchRadiusAttr(0.006)
        api.CreateMinTorsionalPatchRadiusAttr(0.003)
        count += 1
    if count < 4:
        raise RuntimeError('Missing native gripper collision shapes')
    return dict(static_friction=0.9, dynamic_friction=0.8, torsional_patch_radius_m=0.006, min_torsional_patch_radius_m=0.003, native_colliders=count, scope='task-local instantiated finger collision shapes', attachment_constraints=0, mass_and_actuator_limits_unchanged=True)

def configure_gripper_contact(env):
    import torch
    record = configure_stage_contact(env.stage)
    applied = []
    for arm in env.arms:
        asset = arm.robot.key
        view = asset.root_physx_view
        counts = [asset._physics_sim_view.create_rigid_body_view(path).max_shapes for path in view.link_paths[0]]
        if sum(counts) != view.max_shapes:
            raise RuntimeError('Native shape indexing mismatch')
        materials = view.get_material_properties().clone()
        offset = 0
        indices = []
        for (path, count) in zip(view.link_paths[0], counts):
            if path.rsplit('/', 1)[-1] in ('link7', 'link8'):
                indices.extend(range(offset, offset + count))
            offset += count
        if not indices:
            raise RuntimeError('No runtime finger material shapes')
        before = materials[0, indices].tolist()
        materials[:, indices, 0] = 0.9
        materials[:, indices, 1] = 0.8
        materials[:, indices, 2] = 0.0
        view.set_material_properties(materials, torch.arange(view.count, device='cpu'))
        actual = view.get_material_properties()[0, indices].clone()
        target = torch.tensor([0.9, 0.8, 0.0], dtype=actual.dtype).expand_as(actual)
        if not torch.allclose(actual, target, atol=1e-06):
            raise RuntimeError('Runtime friction did not apply')
        applied.append(dict(arm=arm.index, shape_indices=indices, before=before, after=actual.tolist()))
    record.update(runtime_material_verified=True, runtime_materials=applied, torsion_authored_before_physics=bool(env.result.get('gripper_contact_before_physics')))
    env.result['gripper_contact'] = record
