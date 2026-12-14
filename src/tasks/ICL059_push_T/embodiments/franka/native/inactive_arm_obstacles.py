"""CPU-only conservative fixed-arm planner obstacles; never move the arm."""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def fixed_arm_scene(scene, kinematics, arms, active_side, margin_m=.003):
    assert active_side in ('left', 'right') and 0. <= margin_m <= .005
    other = 'left' if active_side == 'right' else 'right'
    inactive = arms[other]
    urdf = Path(kinematics['urdf_path'])
    def matrix(position, quaternion):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).as_matrix()
        m[:3, 3] = position
        return m
    active = arms[active_side]
    relative = np.linalg.inv(matrix(active['base_pos'], active['base_quat_wxyz'])) @ matrix(inactive['base_pos'], inactive['base_quat_wxyz'])
    values = dict(zip([f'panda_joint{i}' for i in range(1, 8)], inactive['initial_joint_pos']))
    values.update(panda_finger_joint1=0., panda_finger_joint2=0.)
    poses = {'panda_link0': relative}
    joints = ET.parse(urdf).getroot().findall('joint')
    pending = list(joints)
    while pending:
        remaining = []
        for joint in pending:
            parent = joint.find('parent').get('link')
            if parent not in poses:
                remaining.append(joint)
                continue
            origin = joint.find('origin')
            xyz = [float(x) for x in origin.get('xyz', '0 0 0').split()] if origin is not None else [0.] * 3
            rpy = [float(x) for x in origin.get('rpy', '0 0 0').split()] if origin is not None else [0.] * 3
            local = np.eye(4)
            local[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
            local[:3, 3] = xyz
            node = joint.find('axis')
            axis = np.asarray([float(x) for x in node.get('xyz').split()] if node is not None else [1., 0., 0.])
            motion = np.eye(4)
            amount = values.get(joint.get('name'), 0.)
            if joint.get('type') in ('revolute', 'continuous'):
                motion[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * amount).as_matrix()
            elif joint.get('type') == 'prismatic':
                motion[:3, 3] = axis * amount
            poses[joint.find('child').get('link')] = poses[parent] @ local @ motion
        assert len(remaining) < len(pending), 'Unresolved URDF links'
        pending = remaining
    boxes = dict(scene['cuboid'])
    records = []
    for link, spheres in kinematics['collision_spheres'].items():
        assert link in poses
        for index, sphere in enumerate(spheres):
            radius = float(sphere['radius'])
            if radius <= 0.:
                continue
            center = (poses[link] @ np.r_[sphere['center'], 1.])[:3]
            # An axis-aligned cube encloses the original planning sphere. It
            # adds conservative volume, never removes collision geometry.
            half = np.full(3, radius + margin_m)
            if link in ('panda_leftfinger', 'panda_rightfinger'):
                joint = next(j for j in joints if j.find('child').get('link') == link)
                travel = float(joint.find('limit').get('upper'))
                axis = np.asarray([float(x) for x in joint.find('axis').get('xyz').split()])
                shift = poses[link][:3, :3] @ axis * travel / 2
                center += shift
                half += np.abs(shift)
            name = f'inactive_{other}_{link}_{index}'
            boxes[name] = dict(dims=(2 * half).tolist(), pose=center.tolist() + [1., 0., 0., 0.])
            records.append(dict(name=name, link=link, center_active_base_m=center.tolist(), original_radius_m=radius, box_halfwidth_m=half.tolist()))
    evidence = dict(active_arm=active_side, inactive_arm=other, urdf=str(urdf), urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(), inactive_home=inactive, margin_m=margin_m, obstacles=records, frame='active arm base', physical_scene_changed=False, interpretation='Each box encloses one fixed-home planning collision sphere, plus margin. Conservative planning aid, not proof of simulator contact or reachability.')
    return dict(scene, cuboid=boxes), evidence
