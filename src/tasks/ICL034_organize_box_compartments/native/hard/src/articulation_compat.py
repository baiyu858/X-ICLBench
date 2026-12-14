"""Task-scoped compatibility for native fixed-root loading of PartNet USDs."""
from contextlib import contextmanager


@contextmanager
def native_fixed_root_compatibility():
    """Keep native fixed-joint creation but do not assign unset USD attributes.

    The native loader copies every articulation schema field from the first
    rigid child, including fields which that child never authored. USD rejects
    Set(None) for typed fields. Preserve the existing parent/default value in
    that case. The public framework class is restored after this task loads.
    """
    from env.scene_manager.objects.articulation import ArticulationObject
    from isaaclab.sim.utils import find_global_fixed_joint_prim
    from isaacsim.core.utils.stage import get_current_stage
    import omni.physx.scripts.utils as physx_utils
    from pxr import PhysxSchema, UsdPhysics

    original = ArticulationObject.fix_root_link

    def fix_root_link(self):
        stage = get_current_stage()
        root = stage.GetPrimAtPath(self._prim_path)
        if not UsdPhysics.ArticulationRootAPI(root):
            return
        target = next((child for child in root.GetChildren()
                       if child.GetTypeName() == 'Xform'
                       and child.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        if target is None:
            raise RuntimeError('No rigid root link beneath ' + self._prim_path)
        existing = find_global_fixed_joint_prim(str(target.GetPath()))
        if existing is not None:
            existing.GetJointEnabledAttr().Set(True)
            return
        physx_utils.createJoint(stage=stage, joint_type='Fixed', from_prim=None, to_prim=target)
        parent = target.GetParent()
        UsdPhysics.ArticulationRootAPI.Apply(parent)
        PhysxSchema.PhysxArticulationAPI.Apply(parent)
        for schema in (UsdPhysics.ArticulationRootAPI, PhysxSchema.PhysxArticulationAPI):
            for name in schema(target).GetSchemaAttributeNames():
                attribute = target.GetAttribute(name)
                value = attribute.Get() if attribute else None
                if value is not None:
                    parent.GetAttribute(name).Set(value)
        target.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        target.RemoveAPI(PhysxSchema.PhysxArticulationAPI)

    ArticulationObject.fix_root_link = fix_root_link
    try:
        yield
    finally:
        ArticulationObject.fix_root_link = original
