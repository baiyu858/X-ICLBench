"""Episode-local contact convergence and gripper holding; no pose/attachment tricks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath

def configure(episode):
    from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema, Sdf
    report = {}
    for (label, obj) in episode.native_objects.items():
        prim = episode.stage.GetPrimAtPath(obj.prim_path)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSolverPositionIterationCountAttr(32)
        body.CreateSolverVelocityIterationCountAttr(8)
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                with Sdf.ChangeBlock():
                    c = PhysxSchema.PhysxCollisionAPI.Apply(child)
                    c.CreateRestOffsetAttr(0.0)
                    c.CreateContactOffsetAttr(0.0005)
        report[label] = {'solver_position_iterations': 32, 'solver_velocity_iterations': 8, 'contact_offset_m': 0.0005, 'rest_offset_m': 0.0}
    pad = UsdShade.Material.Define(episode.stage, '/World/ICL015RubberPads')
    mat = UsdPhysics.MaterialAPI.Apply(pad.GetPrim())
    mat.CreateStaticFrictionAttr(1.2)
    mat.CreateDynamicFrictionAttr(1.0)
    mat.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(pad.GetPrim()).CreateFrictionCombineModeAttr('average')
    pad_paths = []
    for arm in episode.arms:
        for link in ['link7', 'link8']:
            prim = episode.stage.GetPrimAtPath(arm.root_path + '/' + link)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(pad, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose='physics')
            for child in Usd.PrimRange(prim):
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    contact = PhysxSchema.PhysxCollisionAPI.Apply(child)
                    contact.CreateTorsionalPatchRadiusAttr(0.008)
                    contact.CreateMinTorsionalPatchRadiusAttr(0.002)
                    pad_paths.append(str(child.GetPath()))
        arm.robot.key.write_joint_stiffness_to_sim(8000.0, joint_ids=arm.grip)
        arm.robot.key.write_joint_damping_to_sim(180.0, joint_ids=arm.grip)
    episode.result.update(contact_numerics=report, gripper_hold={'stiffness_n_m': 8000.0, 'damping_n_s_m': 180.0, 'effort_limit_n': 100.0, 'scope': 'episode-local', 'object_mass_and_friction_preserved': True, 'finger_material_overridden': True})
    if not pad_paths:
        raise RuntimeError('No physical finger colliders available for rubber pads')
    episode.result['finger_pad_material'] = {'static_friction': 1.2, 'dynamic_friction': 1.0, 'combine_mode': 'average', 'torsional_patch_radius_m': 0.008, 'minimum_torsional_patch_radius_m': 0.002, 'colliders': pad_paths, 'scope': 'episode-local finger pads only'}

def arch_solid(points, dimensions):
    """Solid region of the approved scaled arch, including its open semicircle."""
    import numpy as np
    p = np.asarray(points)
    d = np.asarray(dimensions)
    inside = (np.abs(p) < d / 2).all(axis=-1)
    rx = d[0] * 0.0165 / 0.07
    rz = d[2] * 0.0165 / 0.035
    ellipse = (p[..., 0] / rx) ** 2 + ((p[..., 2] + d[2] / 2) / rz) ** 2
    cavity = (ellipse < 1) & (p[..., 2] < -d[2] / 2 + rz)
    return inside & ~cavity

def check_open_arch(episode, tool, rotation, opening, center, object_rotation, dimensions):
    import numpy as np
    for (name, tri) in episode.gripper_geometry.meshes(opening).items():
        world = tri @ rotation.T + tool
        local = (world - center) @ object_rotation
        samples = np.concatenate([local.reshape(-1, 3), local.mean(axis=1), ((local + np.roll(local, 1, axis=1)) / 2).reshape(-1, 3)])
        if arch_solid(samples, dimensions).any():
            raise RuntimeError('Open finger mesh intersects target arch: ' + name)
