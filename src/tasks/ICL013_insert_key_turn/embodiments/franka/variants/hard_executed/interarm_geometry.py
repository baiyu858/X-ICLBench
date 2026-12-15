"""Measured URDF FK and native sphere screening for a stationary other arm.

This supplements the stock single-arm planner. Physics contacts remain the
authoritative collision evidence; spheres are not a full mesh proof.
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


class PairModel:
    def __init__(self, task):
        cfg = yaml.safe_load((Path(task) / 'runtime/franka_curobo.yml').read_text())['robot_cfg']['kinematics']
        root = ET.parse(cfg['urdf_path']).getroot()
        self.joints = []
        for joint in root.findall('joint'):
            origin = joint.find('origin')
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            axis = joint.find('axis')
            self.joints.append((joint.get('name'), joint.get('type'), joint.find('parent').get('link'),
                                joint.find('child').get('link'), transform,
                                np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.array([0., 0., 1.])))
        self.sphere_groups = []
        self.names = []
        for link, values in cfg['collision_spheres'].items():
            if link == 'attached_object':
                continue
            valid = [value for value in values if value['radius'] > 0]
            if valid:
                self.sphere_groups.append((link, np.array([value['center'] for value in valid]),
                                           np.array([value['radius'] for value in valid])))
                self.names.extend([link] * len(valid))
        self.bases = {}
        for side, x in [('left', -.35), ('right', .35)]:
            base = np.eye(4)
            base[:3, :3] = Rotation.from_euler('z', math.pi / 2).as_matrix()
            base[:3, 3] = [x, -.45, .765]
            self.bases[side] = base

    def fk(self, side, q, fingers=None):
        q = np.atleast_2d(q)
        count = len(q)
        values = {'panda_joint' + str(i + 1): q[:, i] for i in range(7)}
        fingers = np.broadcast_to(np.array([.04, .04]) if fingers is None else fingers, (count, 2))
        values.update(panda_finger_joint1=fingers[:, 0], panda_finger_joint2=fingers[:, 1])
        transforms = {'panda_link0': np.broadcast_to(self.bases[side], (count, 4, 4)).copy()}
        pending = list(self.joints)
        while pending:
            previous = len(pending)
            for item in pending[:]:
                name, kind, parent, child, origin, axis = item
                if parent not in transforms:
                    continue
                motion = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
                joint = values.get(name, np.zeros(count))
                if kind in ['revolute', 'continuous']:
                    motion[:, :3, :3] = Rotation.from_rotvec(joint[:, None] * axis).as_matrix()
                elif kind == 'prismatic':
                    motion[:, :3, 3] = joint[:, None] * axis
                transforms[child] = transforms[parent] @ origin @ motion
                pending.remove(item)
            if len(pending) == previous:
                raise RuntimeError('Disconnected Franka URDF joints')
        centers, radii = [], []
        for link, points, values in self.sphere_groups:
            transform = transforms[link]
            centers.append(np.einsum('nij,sj->nsi', transform[:, :3, :3], points) + transform[:, None, :3, 3])
            radii.extend(values)
        return np.concatenate(centers, axis=1), np.array(radii), transforms

    def pairs(self, left, right):
        left_centers, left_radii, _ = self.fk('left', left)
        right_centers, right_radii, _ = self.fk('right', right)
        gaps = (np.linalg.norm(left_centers[:, :, None, :] - right_centers[:, None, :, :], axis=-1)
                - left_radii[None, :, None] - right_radii[None, None, :])
        flat = gaps.reshape(len(gaps), -1)
        index = flat.argmin(axis=1)
        return flat.min(axis=1), [(self.names[i // len(right_radii)], self.names[i % len(right_radii)]) for i in index]


def sweep(control, side, path, other_joints=None):
    """Measure conservative inter-arm spacing along every native path segment."""
    if path.get('status') != 'Success':
        return dict(passed=False, error='native path failed')
    model = getattr(control, 'interarm_geometry_model', None)
    if model is None:
        model = PairModel(control.TASK)
        errors = {}
        for arm in ['left', 'right']:
            joints = control.rm.get_joint(control.robots[arm])[0]
            _, _, transforms = model.fk(arm, joints)
            errors[arm] = float(np.linalg.norm(transforms['panda_hand'][0, :3, 3] - control.hand(arm)[0]))
        if max(errors.values()) > .002:
            raise RuntimeError('Other-arm route FK calibration mismatch: ' + str(errors))
        control.interarm_geometry_model = model
        control.report['interarm_fk_readback_max_error_m'] = errors
    other = 'right' if side == 'left' else 'left'
    fixed = np.asarray(control.rm.get_joint(control.robots[other])[0] if other_joints is None else other_joints)
    points = np.asarray(path['position'])
    dense = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(end - start)) / .02)))
        dense.extend(start + (end - start) * u for u in np.linspace(0, 1, count + 1)[1:])
    points = np.asarray(dense)
    minimum, closest, index = 1., None, None
    for offset in range(0, len(points), 128):
        active = points[offset:offset + 128]
        stationary = np.broadcast_to(fixed, active.shape)
        gaps, pairs = model.pairs(active if side == 'left' else stationary,
                                  stationary if side == 'left' else active)
        local = int(gaps.argmin())
        if float(gaps[local]) < minimum:
            minimum, closest, index = float(gaps[local]), pairs[local], offset + local
    return dict(passed=minimum >= 0., minimum_sphere_gap_m=minimum, closest_link_pair=closest,
                minimum_index=index, samples=len(points),
                scope='moving-arm full path against stationary other-arm native collision spheres; no full mesh proof')


def obb_separating_gap(centers, rotations, half_sizes, other_center, other_rotation, other_half_sizes):
    """Signed separating-axis gap for batches of oriented bounding boxes."""
    local_axes = np.swapaxes(rotations, 1, 2)
    fixed_axes = np.broadcast_to(np.asarray(other_rotation).T, local_axes.shape)
    cross_axes = np.cross(local_axes[:, :, None, :], fixed_axes[:, None, :, :]).reshape(len(centers), 9, 3)
    axes = np.concatenate([local_axes, fixed_axes, cross_axes], axis=1)
    lengths = np.linalg.norm(axes, axis=2)
    axes = axes / np.maximum(lengths[:, :, None], 1e-12)
    moving_radius = np.sum(np.abs(np.einsum('nai,nij->naj', axes, rotations)) * half_sizes, axis=-1)
    stationary_radius = np.sum(np.abs(axes @ other_rotation) * other_half_sizes, axis=-1)
    gaps = np.abs(np.einsum('nai,ni->na', axes, centers - other_center)) - moving_radius - stationary_radius
    gaps[lengths < 1e-8] = -np.inf
    return gaps.max(axis=1)


def _distal_collision_boxes(control, side, links=None):
    """Read actual USD collider mesh extents in their native link frames."""
    from pxr import Usd, UsdGeom, UsdPhysics
    links = links or ['panda_link6', 'panda_link7', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger']
    cache = getattr(control, 'held_key_collision_boxes', {})
    cache_key = (side, tuple(links))
    if cache_key in cache:
        return cache[cache_key]
    robot = control.robots[side]
    articulation = control.rm.robot_key[control.rm.robot_list.index(robot)]
    base = str(articulation.root_physx_view.prim_paths[0])
    transforms = UsdGeom.XformCache()
    boxes = []
    for link in links:
        root = control.stage.GetPrimAtPath(base + '/' + link)
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            mesh = UsdGeom.Mesh(prim)
            vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) if mesh else np.zeros((0, 3))
            if not vertices.size:
                raise RuntimeError('Missing distal collider mesh geometry: ' + str(prim.GetPath()))
            transform, _ = transforms.ComputeRelativeTransform(prim, root)
            points = np.c_[vertices, np.ones(len(vertices))] @ np.asarray(transform)
            low, high = points[:, :3].min(axis=0), points[:, :3].max(axis=0)
            boxes.append(dict(link=link, prim=str(prim.GetPath()), center=(low + high) / 2., half_sizes=(high - low) / 2.))
    if not all(any(box['link'] == name for box in boxes) for name in links):
        raise RuntimeError('No actual palm collider geometry for held-key route screening')
    cache[cache_key] = boxes
    control.held_key_collision_boxes = cache
    return boxes


def carried_key_sweep(control, side, path, other_joints=None, relative_pose=None, minimum_support_clearance_m=None):
    """Screen held-key OBB against actual stationary wrist/palm/finger collider bounds."""
    if path.get('status') != 'Success':
        return dict(passed=False, error='native path failed')
    required_gap = float(control.recipe.get('carried_key_auxiliary_gap_by_source_m', {}).get(control.source_case, .005))
    assert .002 <= required_gap <= .005
    robot_clearance = sweep(control, side, path, other_joints)
    model = control.interarm_geometry_model
    other = 'right' if side == 'left' else 'left'
    robot = control.robots[other]
    art = control.rm.robot_key[control.rm.robot_list.index(robot)]
    fingers = art.data.joint_pos[0, robot.gripper_joint_indices].detach().cpu().numpy().copy()
    fixed = np.asarray(control.rm.get_joint(robot)[0] if other_joints is None else other_joints)
    _, _, other_transforms = model.fk(other, fixed, fingers=fingers)
    boxes = _distal_collision_boxes(control, other,
                                    ['panda_link1', 'panda_link2', 'panda_link3', 'panda_link4',
                                     'panda_link5', 'panda_link6', 'panda_link7', 'panda_hand',
                                     'panda_leftfinger', 'panda_rightfinger'])
    points = np.asarray(path['position'])
    dense = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(end - start)) / .02)))
        dense.extend(start + (end - start) * fraction for fraction in np.linspace(0., 1., count + 1)[1:])
    points = np.asarray(dense)
    relative_position, relative_rotation = control.relative(side, 'key') if relative_pose is None else relative_pose
    bounds = np.asarray(control.key_bbox)
    center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2.
    half_sizes = (bounds.max(axis=0) - bounds.min(axis=0)) / 2.
    minimum, closest, at = 1., None, None
    support_minimum, support_at = float('inf'), None
    for offset in range(0, len(points), 128):
        _, _, transforms = model.fk(side, points[offset:offset + 128])
        hand = transforms[control.r['tcp_parent_link']]
        key_rotation = hand[:, :3, :3] @ relative_rotation
        key_position = np.einsum('nij,j->ni', hand[:, :3, :3], relative_position) + hand[:, :3, 3]
        if minimum_support_clearance_m is not None:
            corners = np.einsum('nij,sj->nsi', key_rotation, bounds) + key_position[:, None, :]
            heights = corners[:, :, 2].min(axis=1) - float(control.initial_low['key'])
            index = int(heights.argmin())
            if float(heights[index]) < support_minimum:
                support_minimum, support_at = float(heights[index]), offset + index
        key_center = key_position + np.einsum('nij,j->ni', key_rotation, center)
        for box in boxes:
            transform = other_transforms[box['link']][0]
            other_center = transform[:3, :3] @ box['center'] + transform[:3, 3]
            gaps = obb_separating_gap(key_center, key_rotation, half_sizes, other_center, transform[:3, :3], box['half_sizes'])
            index = int(gaps.argmin())
            if float(gaps[index]) < minimum:
                minimum, closest, at = float(gaps[index]), box['link'], offset + index
    support = (dict(passed=support_minimum >= minimum_support_clearance_m,
                    minimum_lift_clearance_m=support_minimum, required_lift_clearance_m=minimum_support_clearance_m,
                    minimum_index=support_at, basis='Held-key bounds through native FK relative to original support height')
               if minimum_support_clearance_m is not None else None)
    return dict(passed=minimum >= required_gap and (support is None or support['passed']), minimum_key_collider_box_axis_gap_m=minimum, required_gap_m=required_gap,
                closest_stationary_link=closest, minimum_index=at, samples=len(points),
                collider_box_count=len(boxes), robot_clearance=robot_clearance, support_clearance=support,
                scope='held-key OBB against actual opposite link1..7/hand/finger collider mesh bounds; conservative boxes, physical contacts authoritative')


def _arm_box_sweep(control, side, path, other_joints, links):
    """Compare actual collider boxes along a moving arm's native path."""
    if path.get('status') != 'Success':
        return dict(passed=False, error='native path failed')
    sweep(control, side, path, other_joints)  # Initialize and validate native FK.
    model = control.interarm_geometry_model
    other = 'right' if side == 'left' else 'left'
    active_boxes = _distal_collision_boxes(control, side, links)
    fixed_boxes = _distal_collision_boxes(control, other, links)
    fixed = np.asarray(control.rm.get_joint(control.robots[other])[0] if other_joints is None else other_joints)
    _, _, fixed_transforms = model.fk(other, fixed)
    points = np.asarray(path['position'])
    dense = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(end - start)) / .02)))
        dense.extend(start + (end - start) * fraction for fraction in np.linspace(0., 1., count + 1)[1:])
    points = np.asarray(dense)
    minimum, closest, at = 1., None, None
    for offset in range(0, len(points), 128):
        _, _, active_transforms = model.fk(side, points[offset:offset + 128])
        for active_box in active_boxes:
            active_transform = active_transforms[active_box['link']]
            active_rotation = active_transform[:, :3, :3]
            active_center = np.einsum('nij,j->ni', active_rotation, active_box['center']) + active_transform[:, :3, 3]
            for fixed_box in fixed_boxes:
                fixed_transform = fixed_transforms[fixed_box['link']][0]
                fixed_center = fixed_transform[:3, :3] @ fixed_box['center'] + fixed_transform[:3, 3]
                gaps = obb_separating_gap(active_center, active_rotation, active_box['half_sizes'], fixed_center, fixed_transform[:3, :3], fixed_box['half_sizes'])
                index = int(gaps.argmin())
                if float(gaps[index]) < minimum:
                    minimum, closest, at = float(gaps[index]), [active_box['link'], fixed_box['link']], offset + index
    return dict(passed=minimum >= .003, minimum_collider_box_axis_gap_m=minimum,
                required_gap_m=.003, closest_link_pair=closest, minimum_index=at, samples=len(points))


def proximal_arm_sweep(control, side, path, other_joints=None):
    """Screen actual collider bounds for the two proximal arm chains."""
    result = _arm_box_sweep(control, side, path, other_joints,
                            ['panda_link3', 'panda_link4', 'panda_link5', 'panda_link6'])
    if 'minimum_collider_box_axis_gap_m' in result:
        result['minimum_proximal_collider_box_axis_gap_m'] = result.pop('minimum_collider_box_axis_gap_m')
    result['scope'] = 'actual link3..6 collider mesh bounds on both arms; conservative OBBs, physical contacts authoritative'
    return result


def hand_collider_sweep(control, side, path, other_joints=None):
    """Screen the diagnosed opposite palm contact missed by native spheres."""
    result = _arm_box_sweep(control, side, path, other_joints, ['panda_hand'])
    result['scope'] = 'Actual opposite palm collider boxes along native path; physical contacts authoritative'
    return result


def distal_arm_sweep(control, side, path, other_joints=None):
    """Include cross-link pairs such as the elbow against the opposite palm."""
    result = _arm_box_sweep(control, side, path, other_joints,
                            ['panda_link3', 'panda_link4', 'panda_link5',
                             'panda_link6', 'panda_link7', 'panda_hand'])
    result['scope'] = 'All cross-pairs of actual link3..7/palm collider bounds; physical contacts authoritative'
    return result


def forearm_self_sweep(control, side, path):
    """Screen the diagnosed nonadjacent link2/link5 physical self contact."""
    if path.get('status') != 'Success':
        return dict(passed=False, error='native path failed')
    sweep(control, side, path)
    boxes = _distal_collision_boxes(control, side, ['panda_link2', 'panda_link5'])
    first = [box for box in boxes if box['link'] == 'panda_link2']
    second = [box for box in boxes if box['link'] == 'panda_link5']
    points = np.asarray(path['position'])
    dense = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(end - start)) / .02)))
        dense.extend(start + (end - start) * u for u in np.linspace(0., 1., count + 1)[1:])
    minimum, index = 1., None
    for offset in range(0, len(dense), 128):
        _, _, transforms = control.interarm_geometry_model.fk(side, np.asarray(dense[offset:offset + 128]))
        for a in first:
            ta = transforms[a['link']]
            ca = np.einsum('nij,j->ni', ta[:, :3, :3], a['center']) + ta[:, :3, 3]
            for b in second:
                tb = transforms[b['link']]
                cb = np.einsum('nij,j->ni', tb[:, :3, :3], b['center']) + tb[:, :3, 3]
                inverse = np.swapaxes(tb[:, :3, :3], 1, 2)
                relative_center = np.einsum('nij,nj->ni', inverse, ca - cb)
                relative_rotation = inverse @ ta[:, :3, :3]
                gaps = obb_separating_gap(relative_center, relative_rotation, a['half_sizes'],
                                          np.zeros(3), np.eye(3), b['half_sizes'])
                local = int(gaps.argmin())
                if float(gaps[local]) < minimum:
                    minimum, index = float(gaps[local]), offset + local
    return dict(passed=minimum >= .003, minimum_forearm_box_axis_gap_m=minimum,
                required_gap_m=.003, minimum_index=index, samples=len(dense),
                link_pair=['panda_link2', 'panda_link5'],
                scope='Diagnosed self-contact pair actual collider bounds; conservative boxes, physical contacts authoritative')


def palm_turn_clearance(control, body_position, body_rotation):
    """Screen the held-grasp geometry over insertion and a full clockwise turn."""
    from key_control import padlock_insertion_goal, quat
    key_side, holder = control.assignment['key'], control.assignment['slot']
    key_relative_position, key_relative_rotation = control.relative(key_side, 'key')
    slot_relative_position, slot_relative_rotation = control.relative(holder, 'slot')
    key_box = _distal_collision_boxes(control, key_side, ['panda_hand'])[0]
    slot_box = _distal_collision_boxes(control, holder, ['panda_hand'])[0]
    holder_rotation = body_rotation @ slot_relative_rotation.T
    holder_position = body_position - holder_rotation @ slot_relative_position
    holder_center = holder_position + holder_rotation @ slot_box['center']
    centers, rotations, stages = [], [], []
    commands = [(float(depth), 0.) for depth in np.linspace(-.025, control.recipe['insertion_depth_m'], 15)]
    commands += [(control.recipe['insertion_depth_m'], float(angle)) for angle in np.arange(2.5, 65.1, 2.5)]
    for depth, angle in commands:
        position, rotation = padlock_insertion_goal(body_position, quat(body_rotation), control.key_bbox, target_depth_m=depth)
        rotation = rotation @ Rotation.from_euler('z', -angle, degrees=True).as_matrix()
        hand_rotation = rotation @ key_relative_rotation.T
        hand_position = position - hand_rotation @ key_relative_position
        centers.append(hand_position + hand_rotation @ key_box['center'])
        rotations.append(hand_rotation)
        stages.append(dict(depth_m=depth, angle_deg=angle))
    gaps = obb_separating_gap(np.asarray(centers), np.asarray(rotations), key_box['half_sizes'],
                              holder_center, holder_rotation, slot_box['half_sizes'])
    index = int(gaps.argmin())
    return dict(passed=float(gaps[index]) >= 0., minimum_palm_box_axis_gap_m=float(gaps[index]),
                required_gap_m=0., closest_stage=stages[index], samples=len(stages),
                scope='Measured held transforms and actual palm collider bounds through insertion/0..65deg; conservative boxes, physical contacts authoritative')


def opposite_held_lock_sweep(control, side, path):
    """Screen a moving key arm against the actual stationary held lock body."""
    if path.get('status') != 'Success':
        return dict(passed=False, error='native path failed')
    sweep(control, side, path)
    model = control.interarm_geometry_model
    boxes = _distal_collision_boxes(control, side, ['panda_link3', 'panda_link4', 'panda_link5', 'panda_link6', 'panda_link7', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger'])
    body_position, body_rotation = control.pose('slot')
    vertices = np.asarray(control.slot_vertices)
    body_center = body_position + body_rotation @ ((vertices.min(axis=0) + vertices.max(axis=0)) / 2.)
    body_half = (vertices.max(axis=0) - vertices.min(axis=0)) / 2.
    robot = control.robots[side]
    art = control.rm.robot_key[control.rm.robot_list.index(robot)]
    fingers = art.data.joint_pos[0, robot.gripper_joint_indices].detach().cpu().numpy().copy()
    points = np.asarray(path['position'])
    dense = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.max(np.abs(end - start)) / .02)))
        dense.extend(start + (end - start) * u for u in np.linspace(0., 1., count + 1)[1:])
    points = np.asarray(dense)
    minimum, closest, at = 1., None, None
    for offset in range(0, len(points), 128):
        _, _, transforms = model.fk(side, points[offset:offset + 128], fingers=fingers)
        for box in boxes:
            transform = transforms[box['link']]
            rotations = transform[:, :3, :3]
            centers = np.einsum('nij,j->ni', rotations, box['center']) + transform[:, :3, 3]
            gaps = obb_separating_gap(centers, rotations, box['half_sizes'], body_center, body_rotation, body_half)
            index = int(gaps.argmin())
            if float(gaps[index]) < minimum:
                minimum, closest, at = float(gaps[index]), box['link'], offset + index
    return dict(passed=minimum >= .003, minimum_held_lock_body_box_gap_m=minimum, required_gap_m=.003,
                closest_moving_link=closest, minimum_index=at, samples=len(points),
                scope='Actual stationary lock body OBB versus moving key-arm actual collider bounds; native samples, physical contacts authoritative')
