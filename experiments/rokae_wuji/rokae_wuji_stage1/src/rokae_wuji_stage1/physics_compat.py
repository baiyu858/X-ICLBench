"""Pre-play overrides for the extra world weld authored by the Sim 5.1 importer."""
from pxr import UsdPhysics
from handson.sim.isaaclab import bimanual_assembly_scene as official
from handson.sim.isaaclab.compat import mjcf_robot_root_link_path


def fix_bases_before_play(stage, robot_prim_paths):
    """Retain the official correctly placed anchor, disable only duplicate importer welds.

    Applied to the local stage before sim.reset(). Source MJCF/USD files are untouched.
    It never changes a robot pose, and it never creates an object-grasp constraint.
    """
    overrides = []
    root_links = []
    for side, prefix in robot_prim_paths.items():
        root = mjcf_robot_root_link_path(prefix, side)
        root_links.append(root)
        path = f"{prefix}/joints/rootJoint_base_{side}"
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            if not prim.IsA(UsdPhysics.FixedJoint):
                raise RuntimeError(f"Unexpected importer joint type: {path}")
            joint = UsdPhysics.FixedJoint(prim)
            if list(map(str, joint.GetBody1Rel().GetTargets())) != [root] or joint.GetBody0Rel().GetTargets():
                raise RuntimeError(f"Unexpected importer weld endpoints: {path}")
            overrides.append({"path": path, "enabled_before": joint.GetJointEnabledAttr().Get(),
                              "local_pos0_before": list(joint.GetLocalPos0Attr().Get()),
                              "local_pos1_before": list(joint.GetLocalPos1Attr().Get()),
                              "action": "disable duplicate importer world weld before physics startup"})
            joint.GetJointEnabledAttr().Set(False)
    official.fix_robot_base_paths(tuple(root_links))
    return tuple(root_links), overrides
