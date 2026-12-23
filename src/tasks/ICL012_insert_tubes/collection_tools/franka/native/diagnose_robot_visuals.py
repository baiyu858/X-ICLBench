"""Read-only audit of Franka USD geometry and articulation state in the resident stage."""
import json
import time
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdShade
from isaacsim.core.prims import XFormPrim

controller = globals().get("replay") or globals().get("c")
assert controller is not None, "No initialized ICL012 controller in resident globals"
stage = controller.stage
time_code = Usd.TimeCode.Default()
bounds = UsdGeom.BBoxCache(time_code, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
report = {"pid": __import__("os").getpid(), "time": time.time(), "robots": {}}
stage_rows = []
for prim in stage.TraverseAll():
    path = str(prim.GetPath())
    if any(token in path.lower() for token in ("panda_link", "franka", "visual", "visuals")):
        row = {"path": path, "type": prim.GetTypeName(), "active": prim.IsActive()}
        if prim.IsA(UsdGeom.Imageable):
            row["visibility"] = str(UsdGeom.Imageable(prim).ComputeVisibility(time_code))
            row["purpose"] = str(UsdGeom.Imageable(prim).ComputePurpose())
        stage_rows.append(row)
report["stage_robot_visual_paths"] = stage_rows

for side, robot in controller.robots.items():
    index = ("left", "right").index(side)
    root_path = f"/World/envs/env_0/robot{index}"
    root = stage.GetPrimAtPath(root_path)
    asset = controller.rm.robot_key[controller.rm.robot_list.index(robot)]
    joints = np.asarray(asset.data.joint_pos[0].detach().cpu())
    links = np.asarray(asset.data.body_link_pos_w[0].detach().cpu())
    mesh_rows = []
    proxy_mesh_rows = []
    prim_counts = {}
    for prim in Usd.PrimRange(root):
        prim_counts[prim.GetTypeName()] = prim_counts.get(prim.GetTypeName(), 0) + 1
        if prim.GetTypeName() not in ("Mesh", "Capsule", "Cylinder", "Sphere", "Cube"):
            continue
        imageable = UsdGeom.Imageable(prim)
        try:
            visibility = str(imageable.ComputeVisibility(time_code))
            world_range = bounds.ComputeWorldBound(prim).GetRange()
            low, high = list(world_range.GetMin()), list(world_range.GetMax())
        except Exception as exc:
            visibility, low, high = "error:" + repr(exc), None, None
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        mesh_rows.append({
            "path": str(prim.GetPath()),
            "visibility": visibility,
            "world_min": low,
            "world_max": high,
            "material": str(material.GetPath()) if material else None,
        })
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() not in ("Mesh", "Capsule", "Cylinder", "Sphere", "Cube"):
            continue
        proxy_mesh_rows.append({"path": str(prim.GetPath()), "instance_proxy": bool(prim.IsInstanceProxy())})
    report["robots"][side] = {
        "root_exists": bool(root and root.IsValid()),
        "root_active": bool(root and root.IsActive()),
        "root_type": root.GetTypeName() if root else None,
        "prim_counts": prim_counts,
        "mesh_count": len(mesh_rows),
        "instance_proxy_mesh_count": len(proxy_mesh_rows),
        "instance_proxy_mesh_samples": proxy_mesh_rows[:80],
        "mesh_samples": mesh_rows[:24],
        "all_mesh_paths": [row["path"] for row in mesh_rows],
        "articulation_joint_count": int(len(joints)),
        "articulation_joint_positions": joints.tolist(),
        "body_link_count": int(len(links)),
        "body_link_positions_w": links.tolist(),
        "entity_origin_pose": list(robot.entity_origin_pose),
    }
    hand_index = asset.body_names.index("panda_hand")
    raw = asset.root_physx_view.get_link_transforms()[0, hand_index].detach().cpu().numpy()
    raw_position = raw[:3]
    raw_quaternion = np.r_[raw[6], raw[3:6]]
    hand_path = f"{root_path}/panda_hand"
    hand_prim = stage.GetPrimAtPath(hand_path)
    usd_matrix = np.asarray(UsdGeom.Xformable(hand_prim).ComputeLocalToWorldTransform(time_code)).T
    view = XFormPrim(prim_paths_expr=[hand_path], name=f"visual_audit_{side}", reset_xform_properties=False)
    render_position, render_quaternion = view.get_world_poses(usd=not bool(controller.cfg.sim.use_fabric))
    render_position = np.asarray(render_position.detach().cpu() if hasattr(render_position, "detach") else render_position)[0]
    render_quaternion = np.asarray(render_quaternion.detach().cpu() if hasattr(render_quaternion, "detach") else render_quaternion)[0]
    report["robots"][side]["render_sync"] = {
        "fabric_enabled": bool(controller.cfg.sim.use_fabric),
        "physics_hand_position": raw_position.tolist(),
        "fabric_or_usd_render_hand_position": render_position.tolist(),
        "render_position_error_m": float(np.linalg.norm(render_position - raw_position)),
        "usd_static_hand_position": usd_matrix[:3, 3].tolist(),
        "usd_static_position_error_m": float(np.linalg.norm(usd_matrix[:3, 3] - raw_position)),
        "physics_hand_quaternion_wxyz": raw_quaternion.tolist(),
        "render_hand_quaternion": render_quaternion.tolist(),
        "usd_static_hand_matrix": usd_matrix.tolist(),
    }

out = Path(TASK) / "runtime" / "robot_visual_diagnostic.json"
out.write_text(json.dumps(report, indent=2) + "\n")
print("ROBOT_VISUAL_DIAGNOSTIC", out, flush=True)
