import json
import math
import re
from pathlib import Path
from . import RESOURCE_ROOT

import numpy as np
from scipy.spatial.transform import Rotation


def collision_boxes(source, scale):
    boxes = []
    for match in re.finditer(r'def Cube "(CollisionProxy[^\"]*)"[^\{]*\{([^}]*)\}', source, re.S):
        name, body = match.groups()
        if 'physics:collisionEnabled = false' in body or re.search(r'xformOp:(rotate|transform)', body):
            raise ValueError('Unexpected disabled or rotated collider: ' + name)
        vectors = []
        for operation in ('translate', 'scale'):
            vector = re.search(r'xformOp:' + operation + r'\s*=\s*\(([^)]+)\)', body)
            if vector is None:
                raise ValueError('Missing collider transform: ' + name)
            values = np.fromstring(vector.group(1), sep=',')
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError('Invalid collider transform: ' + name)
            vectors.append(values * scale)
        if np.any(vectors[1] <= 0):
            raise ValueError('Collider dimensions must be positive')
        boxes.append({'name': name, 'center_m': vectors[0].tolist(), 'size_m': vectors[1].tolist()})
    if len(boxes) != 486 or not any(box['name'] == 'CollisionProxy_Body' for box in boxes):
        raise ValueError('Expected the 82 calibrated camera colliders')
    return boxes


def make_profile(source, scale=1.0, mass_kg=0.07, arm=0, tilt_deg=45.0, height_m=0.030):
    numbers = (scale, mass_kg, tilt_deg, height_m)
    if not all(math.isfinite(value) for value in numbers):
        raise ValueError('Profile values must be finite')
    if not 0.9 <= scale <= 1.4 or not 0.04 <= mass_kg <= 0.12:
        raise ValueError('Experimental profile restricted to scale 0.9..1.4 and mass 40..120 g')
    if type(arm) is not int or arm not in (0, 1) or not 20 <= tilt_deg <= 75:
        raise ValueError('Choose arm 0/1 and a rear approach tilt of 20..75 degrees')
    if not 0.024 <= height_m <= 0.036:
        raise ValueError('Base grasp height must be 24..36 mm')
    boxes = collision_boxes(source, scale)
    lows = np.array([np.array(box['center_m']) - np.array(box['size_m']) / 2 for box in boxes])
    highs = np.array([np.array(box['center_m']) + np.array(box['size_m']) / 2 for box in boxes])
    visual_low = np.array([-0.0247191011, -0.03, 0.0]) * scale
    visual_high = np.array([0.0247191011, 0.03, 0.0405243446]) * scale
    low = np.minimum(lows.min(axis=0), visual_low)
    high = np.maximum(highs.max(axis=0), visual_high)
    return {
        'schema_version': 1, 'mode': 'single_camera_rear_oblique',
        'active_arm': arm, 'reserved_arm': 1 - arm,
        'scale': scale, 'mass_kg': mass_kg, 'approach_tilt_deg': tilt_deg,
        'grasp_local_m': [0.0, 0.014 * scale, height_m * scale],
        'shutter_local_m': [0.0046 * scale, 0.022 * scale, 0.0405 * scale],
        'shutter_press_depth_m': 0.002,
        'shutter_finger_offsets_m': [
            [0.15757, 0.0144, -0.00514],
            [0.15757, -0.0144, -0.00514],
        ],
        'shutter_clearance_m': 0.07,
        'lens_center_local_m': [0.0, -0.03 * scale, 0.0202621723 * scale],
        'lens_forward_local': [0.0, -1.0, 0.0],
        'extents_m': (high - low).tolist(),
        'visual_extents_m': (visual_high - visual_low).tolist(),
        'collision_boxes': boxes,
        'top_access_reservation': {
            'center_local_m': [0.0046 * scale, 0.022 * scale, 0.0405 * scale],
            'size_m': [0.012 * scale, 0.012 * scale, 0.006],
            'status': 'mesh_top_cluster_shutter_location_selected',
        },
        'button_press_implemented': True, 'physics_validated': False,
    }


def tool_rotation(camera_rotation, tilt_deg):
    profile=load_profile()
    if profile.get('mode')=='single_camera_lateral_body_pinch':
        return camera_rotation @ np.diag([-1.,-1.,1.]) @ Rotation.from_euler('x',profile['side_roll_deg'],degrees=True).as_matrix()
    tilt = math.radians(tilt_deg)
    approach = camera_rotation @ np.array([0.0, -math.cos(tilt), -math.sin(tilt)])
    closing = camera_rotation @ np.array([1.0, 0.0, 0.0])
    return np.column_stack((approach, closing, np.cross(approach, closing)))


def load_profile():
    import os
    path = Path(os.environ['ICL009_SINGLE_PROFILE'])
    return json.loads(path.read_text())


def contact_report(meshes, boxes):
    body_boxes = [box for box in boxes if 'Lens' not in box['name']]
    reports = {}
    for name, mesh in meshes.items():
        points = np.asarray(mesh).reshape(-1, 3)
        distances = []
        for box in body_boxes:
            outside = np.maximum(np.abs(points - box['center_m']) - np.array(box['size_m']) / 2, 0.0)
            distances.append(np.linalg.norm(outside, axis=1))
        minimum = np.min(distances, axis=0)
        side_counts = {}
        for side in (-1, 1):
            outer = max(side * box['center_m'][0] + box['size_m'][0] / 2 for box in body_boxes)
            touching = np.zeros(len(points), dtype=bool)
            for box in body_boxes:
                center, half = np.array(box['center_m']), np.array(box['size_m']) / 2
                face = center[0] + side * half[0]
                if side * face < outer - 0.002:
                    continue
                touching |= ((np.abs(points[:, 0] - face) <= 0.002)
                             & np.all(np.abs(points[:, 1:] - center[1:]) <= half[1:] + 0.002, axis=1))
            side_counts[side] = int(touching.sum())
        side = max(side_counts, key=side_counts.get) if max(side_counts.values()) else 0
        reports[name] = {'minimum_distance_m': float(minimum.min()),
                         'touch_point_count': side_counts.get(side, 0), 'side': side,
                         'outer_side_point_counts': side_counts}
    sides = {report['side'] for report in reports.values() if report['touch_point_count'] > 0}
    return {'passed': len(reports) == 2 and sides == {-1, 1},
            'fingers': reports, 'measurement': 'mesh_vertices_to_compound_body_boxes_not_force'}


def before_close(episode, position, rotation):
    actual_position, actual_rotation = episode.active_arm.pose()
    error = float(np.linalg.norm(actual_position - position))
    angle = math.degrees(Rotation.from_matrix(rotation @ actual_rotation.T).magnitude())
    report = {'position_error_m': error, 'angle_error_deg': angle,
              'passed': error <= 0.005 and angle <= 3.0}
    episode.result['single_before_close_tracking'] = report
    if not report['passed']:
        raise RuntimeError('Refusing single-arm closure before accurate tracking: ' + str(report))


def verify_contact(episode, profile):
    from core.common.x5_grasp_geometry import triangles_intersect_box
    state = episode.states()['toy_camera']
    object_position = np.asarray(state['position_m'])
    object_rotation = Rotation.from_quat(np.roll(state['quaternion_wxyz'], -1)).as_matrix()
    arm = episode.active_arm
    position, rotation = arm.pose()
    grip = np.asarray(arm.robot.get_joint_positions()[arm.grip])
    meshes = {name: (mesh @ rotation.T + position - object_position) @ object_rotation
              for name, mesh in episode.gripper_geometry.meshes(grip).items()}
    axis=int(profile.get('grasp_closing_axis',0))
    if axis==1:
        order=[1,0,2]
        checked_meshes={name:mesh[...,order] for name,mesh in meshes.items()}
        checked_boxes=[dict(box,center_m=np.asarray(box['center_m'])[order].tolist(),size_m=np.asarray(box['size_m'])[order].tolist()) for box in profile['collision_boxes']]
    elif axis==0:checked_meshes,checked_boxes=meshes,profile['collision_boxes']
    else:raise ValueError('Unsupported grasp closing axis')
    import trimesh
    patches=np.load(RESOURCE_ROOT/'visual_grasp_patches.npz')
    fingers={}
    for name in ['link7','link8']:
        tri=np.asarray(meshes[name]);mesh=trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=False)
        points=patches[name];best=None;touch=0
        for offset in range(0,len(points),64):
            query=points[offset:offset+64];nearest,distance,_=trimesh.proximity.closest_point_naive(mesh,query);i=int(np.argmin(distance));touch+=int(np.sum(distance<=profile['visual_contact_max_distance_m']))
            if best is None or distance[i]<best[0]:best=(float(distance[i]),query[i].tolist(),nearest[i].tolist())
        fingers[name]=dict(distance_m=best[0],camera_visual_point_local_m=best[1],nearest_finger_local_m=best[2],touch_point_count=touch,patch_vertices=len(points))
    report=dict(passed=all(v['distance_m']<=profile['visual_contact_max_distance_m'] for v in fingers.values()),fingers=fingers,measurement='actual_finger_triangles_to_original_visual_mesh_patch_vertices')
    report['closing_axis_camera_local']=axis
    report['measured_relative_tool_rotation']=(object_rotation.T@rotation).tolist()
    report['approach_angle_from_horizontal_deg']=math.degrees(math.asin(min(1.,abs(float(rotation[2,0])))))
    if profile.get('mode')=='single_camera_lateral_body_pinch' and report['approach_angle_from_horizontal_deg']>10.:
        raise ValueError('Measured side grasp is not horizontal')

    volume = profile['top_access_reservation']
    report['top_access_clear'] = not any(np.any(triangles_intersect_box(
        mesh - volume['center_local_m'], np.array(volume['size_m']) / 2)) for mesh in meshes.values())
    report['measured_gripper_positions_m'] = grip.tolist()
    report['passed'] = report['passed'] and report['top_access_clear']
    episode.result['single_contact_checks'] = report
    if not report['passed']:
        raise RuntimeError('Single-arm bilateral contact/top clearance failed: ' + str(report))


def check_lift(episode, initial_z, requested_height):
    translation, angle = episode._grasp_drift()
    measured = float(episode.states()['toy_camera']['position_m'][2] - initial_z)
    reserved = episode.arms[1 - episode.active_arm.index]
    reserved_error = float(np.max(np.abs(reserved.robot.get_joint_positions()[reserved.arm]
                                         - episode.parking[reserved.index])))
    report = {'requested_m': requested_height, 'measured_m': measured,
              'translation_drift_m': translation, 'rotation_drift_deg': angle,
              'reserved_arm_joint_error_rad': reserved_error,
              'passed': measured >= max(0.004, requested_height * 0.6)
                        and translation <= 0.01 and angle <= 8.0 and reserved_error <= 0.07}
    episode.result.setdefault('single_lift_stages', []).append(report)
    if not report['passed']:
        raise RuntimeError('Measured single-arm staged lift failed: ' + str(report))
