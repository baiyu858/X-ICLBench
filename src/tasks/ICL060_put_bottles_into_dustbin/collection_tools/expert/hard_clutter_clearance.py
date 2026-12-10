"""Make Hard distractors explicit obstacles for planning and jaw checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
ROOTS = ('/World/ICL060ReferenceClutter', '/World/SharedHardDistractors')
MARGIN_M = 0.006

def clutter_records(env):
    from core.common.hard_scene_usd import world_bounds
    if hasattr(env.native_env, 'quality_dynamic_clutter'):
        from .dynamic_clutter import measured_records
        return measured_records(env.native_env)
    stage = env.native_env.scene_manager.stage
    records = []
    for path in ROOTS:
        root = stage.GetPrimAtPath(path)
        if not root:
            continue
        for prim in root.GetChildren():
            (low, high) = world_bounds(stage, str(prim.GetPath()))
            records.append(dict(name=str(prim.GetPath()), world_bounds_m=[low.tolist(), high.tolist()]))
    return records

def obstacle_parts(records):
    parts = []
    for record in records:
        if 'center_m' in record:
            parts.append((np.asarray(record['center_m']), np.asarray(record['rotation']), np.asarray(record['half_extents_m'])))
        else:
            (low, high) = np.asarray(record['world_bounds_m'])
            parts.append(((low + high) / 2, np.eye(3), (high - low) / 2))
    return parts

def append_planner_clutter(model, env, index, records=None):
    records = clutter_records(env) if records is None else records
    base = env.arms[index].kine.base
    for (number, (center, rotation, half)) in enumerate(obstacle_parts(records)):
        local = base[:3, :3].T @ (center - base[:3, 3])
        orientation = np.roll(Rotation.from_matrix(base[:3, :3].T @ rotation).as_quat(), 1).tolist()
        model.setdefault('cuboid', {})[f'hard_clutter_{number:03d}'] = dict(dims=(2 * (half + MARGIN_M)).tolist(), pose=local.tolist() + orientation)
    env.result.setdefault('hard_clutter_planning', {})[str(index)] = dict(obstacle_count=len(records), margin_m=MARGIN_M, objects=records, policy='complete_visible_mesh_native_pose_OBBs_all_motion_phases_v2')
    return model

def complete_robot_model(ep):
    """Include visible wrist camera housings absent from URDF collision tags."""
    cached = getattr(ep, '_hard_clutter_robot_model', None)
    if cached is not None:
        return cached
    import copy, xml.etree.ElementTree as ET
    from pathlib import Path
    import trimesh
    from core.common.asset_paths import asset_root
    from .open_hand_clearance import transform
    urdf = asset_root(ep.repo) / 'Robots/x5/X5A.urdf'
    root = ET.parse(urdf).getroot()
    model = copy.copy(ep.open_hand_clearance)
    model.boxes = list(model.boxes)
    assets = []
    for name in ('camera_base', 'camera'):
        visuals = root.findall(f"link[@name='{name}']/visual")
        if not visuals:
            raise RuntimeError('Missing visible wrist housing ' + name)
        for visual in visuals:
            mesh = visual.find('geometry/mesh')
            if mesh is None:
                raise RuntimeError('Unsupported wrist housing ' + name)
            source = urdf.parent / mesh.get('filename')
            scene = trimesh.load(source, force='scene')
            (low, high) = np.asarray(scene.bounds, float)
            scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            (low, high) = (low * scale, high * scale)
            if not np.isfinite([low, high]).all() or np.any(high <= low):
                raise RuntimeError('Invalid wrist housing bounds')
            frame = transform(visual.find('origin'))
            center = frame[:3, :3] @ ((low + high) / 2) + frame[:3, 3]
            model.boxes.append((name, center, frame[:3, :3], (high - low) / 2))
            assets.append(str(source))
    model.reach += 0.15
    ep._hard_clutter_robot_model = model
    ep.result['hard_complete_robot_geometry'] = dict(collision_links=[b[0] for b in model.boxes], visible_housing_sources=assets, geometry='complete_native_collision_mesh_bounds_and_visible_camera_housings', margin_m=MARGIN_M)
    return model

def verify_tool_pose(ep, tool, phase):
    """Reject obstructed tool/camera endpoints before expensive IK searches."""
    from .open_hand_clearance import boxes_overlap
    records = getattr(ep, '_grasp_clutter_snapshot', None)
    if records is None:
        records = clutter_records(ep)
    if not records:
        return
    model = complete_robot_model(ep)
    frames = model.frames(np.zeros(6), np.eye(4))
    inverse = np.linalg.inv(frames['link6'])
    obstacles = obstacle_parts(records)
    for (name, local, local_r, half) in model.boxes:
        if name not in ('link6', 'link7', 'link8', 'camera_base', 'camera'):
            continue
        frame = tool @ inverse @ frames[name]
        center = frame[:3, :3] @ local + frame[:3, 3]
        axes = frame[:3, :3] @ local_r
        for (record, (other, rotation, size)) in zip(records, obstacles):
            if boxes_overlap(center, axes, half, other, rotation, size, MARGIN_M):
                key = phase + ': ' + name + ' -> ' + record['name']
                counts = ep.result.setdefault('hard_grasp_endpoint_rejections', {})
                counts[key] = counts.get(key, 0) + 1
                raise RuntimeError('Hard ' + key + ' has no tool/camera clearance')

def verify_path(ep, arm, path, phase):
    records = clutter_records(ep)
    if not records:
        return
    current = arm.robot.get_joint_positions()[arm.arm]
    (p, r) = arm.pose()
    actual = np.eye(4)
    actual[:3, 3] = p
    actual[:3, :3] = r
    correction = actual @ np.linalg.inv(arm.kine.fk(current))
    count = complete_robot_model(ep).check_path_many(np.asarray(path), arm.kine, obstacle_parts(records), ep.check_time_budget, correction)
    ep.result.setdefault('hard_clutter_path_checks', []).append(dict(arm=arm.index, phase=phase, obstacle_count=len(records), samples=count, passed=True))

def scale_grasp_contact_shifts(ep, label, choices):
    """Source-fitted Hard bottles keep Clean's contacts in asset-relative bands."""
    scale = float(np.asarray(ep.native_objects[label].scale)[2])
    ep.result.setdefault('hard_grasp_contact_scales', {})[label] = scale
    return [tuple(choice[:3]) + (np.asarray(choice[3]) * scale,) + tuple(choice[4:]) if len(choice) > 3 else choice for choice in choices]

def verify_carried_clutter(ep, arm, label, path, offset, relative, phase):
    """Check the measured-scale carried bottle, not only the robot, against clutter."""
    from .open_hand_clearance import boxes_overlap
    records = clutter_records(ep)
    if not records:
        return
    obstacles = obstacle_parts(records)
    envelope = ep.target_collision_envelopes[label]
    local = np.array([0.0, 0.0, (envelope['z_low_m'] + envelope['z_high_m']) / 2])
    half = np.array([envelope['radius_m'], envelope['radius_m'], (envelope['z_high_m'] - envelope['z_low_m']) / 2])
    current = arm.robot.get_joint_positions()[arm.arm]
    (p, r) = arm.pose()
    actual = np.eye(4)
    actual[:3, 3] = p
    actual[:3, :3] = r
    correction = actual @ np.linalg.inv(arm.kine.fk(current))
    reach = ep.open_hand_clearance.reach + np.linalg.norm(offset) + np.linalg.norm(half) + np.linalg.norm(local)
    stride = MARGIN_M / (2 * max(reach, 1.0))
    rows = np.asarray(path)
    previous = rows[0]
    samples = 0
    for current in rows:
        ticks = max(1, int(np.ceil(np.abs(current - previous).sum() / stride)))
        for fraction in np.arange(1, ticks + 1) / ticks:
            samples += 1
            if samples % 32 == 0:
                ep.check_time_budget()
            tool = correction @ arm.kine.fk(previous + fraction * (current - previous))
            rotation = tool[:3, :3] @ relative
            center = tool[:3, 3] + tool[:3, :3] @ offset + rotation @ local
            for (record, (other, other_r, other_half)) in zip(records, obstacles):
                if boxes_overlap(center, rotation, half, other, other_r, other_half, MARGIN_M):
                    raise RuntimeError(f"{phase}: carried {label} intersects Hard clutter {record['name']}")
        previous = current
    ep.result.setdefault('hard_carried_clutter_checks', []).append(dict(label=label, phase=phase, samples=samples, obstacle_count=len(records), passed=True, measured_payload_scale=True))
