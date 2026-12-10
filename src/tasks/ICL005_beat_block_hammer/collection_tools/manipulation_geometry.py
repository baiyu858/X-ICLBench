"""T05 grasp/transport geometry and CPU reachability screening (no simulator)."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .strike_contract import FACE_CENTER, BLOCK_HALF_HEIGHT
from .t05_assets import HAMMER_EXTENTS_M, HAMMER_VARIANT_DIR, HAMMER_SCALE
TABLE_Z = 0.765
GRASP_LOCAL_M = np.array([0.0, -0.025 * HAMMER_SCALE / 1.3, 0.0])
TCP_LINK6_M = np.array([0.151, 0.0, -0.000244])
LIFT_M = 0.18
MAX_HELD_GRIP_M = 0.024
GRIP_ANGLES_DEG = (70.0, 65.0, 75.0)

def rotation_z(degrees):
    return Rotation.from_euler('z', degrees, degrees=True).as_matrix()

def grasp_target(position, rotation, grip_angle_deg=70.0):
    a = np.deg2rad(grip_angle_deg)
    local = np.column_stack(([0.0, 0.0, -1.0], [np.cos(a), np.sin(a), 0.0], [np.sin(a), -np.cos(a), 0.0]))
    er = np.asarray(rotation) @ local
    ep = np.asarray(position) + np.asarray(rotation) @ GRASP_LOCAL_M - er @ TCP_LINK6_M
    return (ep, er)

def top_grasp_target(position, rotation, *, flip=False):
    """Grasp the horizontal handle from above with a world-vertical approach."""
    rotation = np.asarray(rotation)
    approach = np.array([0.0, 0.0, -1.0])
    handle_axis = rotation[:, 1]
    closing = np.cross(approach, handle_axis)
    closing /= np.linalg.norm(closing)
    if flip:
        closing = -closing
    third = np.cross(approach, closing)
    er = np.column_stack((approach, closing, third))
    ep = np.asarray(position) + rotation @ GRASP_LOCAL_M - er @ TCP_LINK6_M
    return (ep, er)

def attachment_from_grasp(hp, hr, ep, er):
    return (er.T @ (hp - ep), er.T @ hr)

def hammer_rotation_for_heading(heading_deg):
    along = rotation_z(heading_deg)[:, 0]
    down = np.array([0.0, 0.0, -1.0])
    return np.column_stack([down, along, np.cross(down, along)])

def strike_targets(bp, br, relative, heading_deg=90.0, approach_height_m=0.08, strike_depth_m=0.001):
    (rp, rr) = relative
    normal = np.asarray(br)[:, 2]
    hr = np.asarray(br) @ hammer_rotation_for_heading(heading_deg)
    er = hr @ rr.T
    surface = np.asarray(bp) + normal * BLOCK_HALF_HEIGHT
    return {name: (surface + normal * height - hr @ FACE_CENTER - er @ rp, er) for (name, height) in [('approach', approach_height_m), ('contact', -strike_depth_m), ('retreat', approach_height_m * 0.65)]}

def strike_approach_height(policy):
    height = float(policy.get('strike_approach_height_m', 0.08))
    if not np.isfinite(height) or not 0.04 <= height <= 0.08:
        raise ValueError('Strike approach height must be within 4–8 cm')
    return height

def transport_targets(hp, hr, relative, targets, lift_m=LIFT_M, *, transport_xy=None):
    (rp, rr) = relative
    er = hr @ rr.T
    lift_center = np.asarray(hp) + [0.0, 0.0, lift_m]
    final_er = targets['approach'][1]
    final_hr = final_er @ rr
    poses = [('lift_hammer', lift_center - er @ rp, er)]
    if transport_xy is not None:
        xy = np.asarray(transport_xy, float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('Invalid intermediate hammer transport center')
        lift_center = np.r_[xy, lift_center[2]]
        poses.append(('transfer_hammer', lift_center - er @ rp, er))
    poses.append(('reorient_hammer', lift_center - final_er @ rp, final_er))
    return poses

def table_placement_targets(policy, relative):
    """Return the hammer to a mesh-supported pose while preserving the grasp."""
    hr = Rotation.from_quat(np.roll(policy['place_orientation_wxyz'], -1)).as_matrix() if 'place_orientation_wxyz' in policy else rotation_z(policy.get('place_yaw_deg', 0.0))
    hr = rotation_z(policy.get('place_yaw_offset_deg', 0.0)) @ hr
    er = hr @ relative[1].T
    support_z = TABLE_Z - float((hammer_collision_vertices() @ hr.T)[:, 2].min()) + 0.001
    release_offset = np.asarray(policy.get('release_xy_offset_m', [0.0, 0.0]), float)
    if release_offset.shape != (2,) or not np.isfinite(release_offset).all() or np.linalg.norm(release_offset) > 0.08:
        raise ValueError('Invalid tabletop release compensation; maximum is 8 cm')
    center = np.r_[np.asarray(policy['place_xy']) + release_offset, support_z]
    return [(phase, center + [0.0, 0.0, height] - er @ relative[0], er) for (phase, height) in [('approach_table_place', 0.1), ('place_hammer_on_table', 0.0)]]

def table_return_targets(start_position, start_rotation, targets, relative, *, max_segment_m=0.025, max_rotation_deg=8.0, max_lift_m=0.025):
    """Break table return into low, short hammer-pose segments.

    Interpolate the carried hammer pose rather than asking cuRobo to find one
    long joint-space route. The bounded vertical arc leaves collision
    clearance to the planner while preventing an unnecessary high transfer.
    """
    if max_segment_m <= 0 or max_rotation_deg <= 0 or max_lift_m < 0:
        raise ValueError('Table-return segment bounds must be positive and lift nonnegative')
    start_position = np.asarray(start_position, float)
    start_rotation = np.asarray(start_rotation, float)
    (rp, rr) = relative
    result = []
    (current_position, current_rotation) = (start_position, start_rotation)
    for (phase, target_tool_position, target_tool_rotation) in targets:
        target_rotation = np.asarray(target_tool_rotation) @ rr
        target_position = np.asarray(target_tool_position) + np.asarray(target_tool_rotation) @ rp
        distance = float(np.linalg.norm(target_position - current_position))
        angle = np.degrees(Rotation.from_matrix(target_rotation @ current_rotation.T).magnitude())
        steps = max(1, int(np.ceil(distance / max_segment_m)), int(np.ceil(angle / max_rotation_deg)))
        from scipy.spatial.transform import Slerp
        interpolate_rotation = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack((current_rotation, target_rotation))))
        lift = min(max_lift_m, distance * 0.08)
        for index in range(1, steps + 1):
            fraction = index / steps
            center = current_position * (1 - fraction) + target_position * fraction
            center[2] += lift * np.sin(np.pi * fraction)
            hammer_rotation = interpolate_rotation([fraction]).as_matrix()[0]
            tool_rotation = hammer_rotation @ rr.T
            tool_position = center - tool_rotation @ rp
            result.append((f'{phase}_{index:02d}_of_{steps:02d}', tool_position, tool_rotation))
        (current_position, current_rotation) = (target_position, target_rotation)
    return result

@lru_cache(maxsize=8)
def tool_vertices(asset_root, grip):
    import trimesh
    mesh_root = Path(asset_root) / 'Robots/x5/meshes'
    result = [np.asarray(trimesh.load(mesh_root / 'link6.STL').vertices)]
    for (name, side) in [('link7', 1), ('link8', -1)]:
        vertices = np.asarray(trimesh.load(mesh_root / (name + '.STL')).vertices)
        result.append(vertices + [0.08657, (0.024896 if side == 1 else -0.0249) + side * grip, -0.0002436])
    from scipy.spatial import ConvexHull
    return np.concatenate([v[ConvexHull(v).vertices] for v in result])

def hammer_corners():
    half = np.asarray(HAMMER_EXTENTS_M) / 2 + 0.0001
    return np.array(list(product(*[(-v, v) for v in half])))

@lru_cache(maxsize=1)
def hammer_collision_vertices():
    """Hull of authored collision mesh; exact support height in any rotation."""
    import json, hashlib
    root = Path(__file__).resolve().parents[1]
    folder = HAMMER_VARIANT_DIR
    hull = _public_loads((folder / 'collision_hull.json').read_text())
    if hashlib.sha256((folder / 'object.usdz').read_bytes()).hexdigest() != hull['asset_sha256']:
        raise RuntimeError('Hammer collision hull is stale relative to asset')
    return np.asarray(hull['vertices_m'], float)

def clearance_at_pose(ep, er, tool, relative=None):
    bottom = float(np.min((tool @ er.T + ep)[:, 2]))
    if relative is not None:
        (rp, rr) = relative
        hammer_bottom = float(np.min((hammer_collision_vertices() @ (er @ rr).T + ep + er @ rp)[:, 2]))
        return (bottom, hammer_bottom)
    return (bottom, None)

class LayoutReachabilityScreen:
    """Reject unreachable endpoint poses using official mounts and URDF limits.

    This CPU filter is not a motion planner or proof of collision-free routes.
    Actual native cuRobo paths are required before the first arm command.
    """

    def __init__(self, repo):
        import yaml
        from core.common.asset_paths import asset_root
        from core.common.x5_kinematics import X5Kinematics
        repo = Path(repo)
        self.assets = asset_root(repo)
        preset = yaml.safe_load((repo / 'env_cfg/arx_x5.yml').read_text())
        robot_file = repo / 'env_cfg/robot' / (preset['config']['robot'] + '.yml')
        self.configs = yaml.safe_load(robot_file.read_text())['robots']
        self.kines = [X5Kinematics(self.assets / 'Robots/x5/X5A.urdf', cfg['default_root_pos'], cfg['default_root_rot']) for cfg in self.configs]

    def __call__(self, layout):
        arm_index = layout['manipulation']['arm_index']
        kine = self.kines[arm_index]
        hp = np.r_[layout['hammer']['initial_xy'], layout['hammer'].get('initial_z', TABLE_Z + HAMMER_EXTENTS_M[2] / 2)]
        hr = rotation_z(layout['hammer']['yaw_deg'])
        rack_mode = layout['manipulation'].get('mode') in ('upright_rack', 'head_cradle')
        upright = rack_mode and layout['manipulation'].get('grasp_style') != 'top'
        if rack_mode:
            hr = Rotation.from_quat(np.roll(layout['hammer']['orientation_wxyz'], -1)).as_matrix()
        if upright:
            from .design_upright_rack import side_grasp
        bp = np.r_[layout['block']['initial_xy'], TABLE_Z + BLOCK_HALF_HEIGHT]
        br = rotation_z(layout['block']['yaw_deg'])
        errors = []
        angles = (0.0,) if layout['manipulation'].get('grasp_style') == 'top' else (layout['manipulation'].get('grip_angle_deg', -25.0), -15.0, -35.0) if upright and layout['manipulation'].get('mode') == 'head_cradle' else (15.0, 10.0, 20.0) if upright else GRIP_ANGLES_DEG
        for angle in angles:
            if upright:
                (ep, er) = side_grasp(hp, hr, angle)
            elif layout['manipulation'].get('grasp_style') == 'top':
                (ep, er) = top_grasp_target(hp, hr, flip=layout['manipulation'].get('top_grasp_flip', False))
            else:
                (ep, er) = grasp_target(hp, hr, angle)
            relative = attachment_from_grasp(hp, hr, ep, er)
            heading = layout['manipulation']['strike_heading_world_deg'] - layout['block']['yaw_deg']
            targets = strike_targets(bp, br, relative, heading, approach_height_m=strike_approach_height(layout['manipulation']))
            approach = ep - er[:, 0] * 0.07 if upright else ep + [0, 0, 0.07]
            poses = [('approach_hammer_grasp', approach, er), ('grasp_hammer', ep, er)]
            poses += transport_targets(hp, hr, relative, targets, layout['manipulation']['lift_height_m'], transport_xy=layout['manipulation'].get('transport_center_xy'))
            poses += [(phase, *targets[key]) for (phase, key) in [('approach_block', 'approach'), ('strike_block', 'contact'), ('retreat_block', 'retreat')]]
            if 'place_xy' in layout['manipulation']:
                poses += table_placement_targets(layout['manipulation'], relative)
            q = np.zeros(6)
            solved = []
            try:
                for (phase, p, r) in poses:
                    tool = tool_vertices(str(self.assets), 0.044 if phase in ('approach_hammer_grasp', 'grasp_hammer') else MAX_HELD_GRIP_M)
                    (bottom, hammer_bottom) = clearance_at_pose(p, r, tool, relative if phase not in ('approach_hammer_grasp', 'grasp_hammer') else None)
                    if bottom < TABLE_Z + 0.001:
                        raise ValueError(phase + ': tool/table clearance')
                    if hammer_bottom is not None and hammer_bottom < TABLE_Z - 0.001:
                        raise ValueError(phase + ': hammer/table clearance')
                    q = kine.solve(p, r, q)
                    actual = kine.fk(q)
                    position_error = float(np.linalg.norm(actual[:3, 3] - p))
                    angle_error = float(Rotation.from_matrix(r @ actual[:3, :3].T).magnitude())
                    if position_error > 0.0005 or angle_error > 0.0035:
                        raise ValueError(phase + ': IK endpoint accuracy')
                    solved.append(dict(phase=phase, joints_rad=q.tolist(), position_error_m=position_error, tool_bottom_m=bottom))
            except (RuntimeError, ValueError) as exc:
                errors.append(phase + ': ' + str(exc))
                continue
            return dict(passed=True, arm_index=arm_index, grip_angle_deg=angle, endpoint_checks=solved, max_held_grip_m=MAX_HELD_GRIP_M, scope='CPU endpoint IK and tool/table bounds; native route preflight required')
        return dict(passed=False, reasons=errors, failed_phases=[reason.split(':', 1)[0] for reason in errors])
