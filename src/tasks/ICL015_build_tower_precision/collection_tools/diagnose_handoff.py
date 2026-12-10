"""Replay saved handoff endpoints against the recorded planner proxies (CPU only)."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse, json, sys, xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import yaml, trimesh
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from core.common.asset_paths import asset_root
from core.common.x5_kinematics import X5Kinematics

@lru_cache(maxsize=8)
def _joint_tree(path, mtime_ns):
    return tuple(ET.parse(path).getroot().findall('joint'))

def link_transforms(urdf, base, q, *, joints=None):
    urdf = Path(urdf)
    out = {'base_link': base}
    pending = list(_joint_tree(str(urdf), urdf.stat().st_mtime_ns) if joints is None else joints)
    while pending:
        progress = False
        for j in list(pending):
            parent = j.find('parent').get('link')
            child = j.find('child').get('link')
            if parent not in out:
                continue
            origin = j.find('origin')
            t = np.eye(4)
            if origin is not None:
                t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            name = j.get('name')
            ids = {f'joint{i}': i - 1 for i in range(1, 9)}
            if name in ids:
                axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
                v = np.eye(4)
                value = q[ids[name]]
                if j.get('type') == 'prismatic':
                    v[:3, 3] = axis * value
                else:
                    v[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                t = t @ v
            out[child] = out[parent] @ t
            pending.remove(j)
            progress = True
        if not progress:
            raise RuntimeError('Disconnected robot tree')
    return out

def collision_mesh(urdf, name, transform):
    link = next((v for v in ET.parse(urdf).getroot().findall('link') if v.get('name') == name))
    meshes = []
    for collision in link.findall('collision'):
        mesh = collision.find('geometry/mesh')
        if mesh is None:
            continue
        m = trimesh.load_mesh(urdf.parent / mesh.get('filename'), process=False)
        m.apply_scale(np.fromstring(mesh.get('scale', '1 1 1'), sep=' '))
        t = np.eye(4)
        o = collision.find('origin')
        if o is not None:
            t[:3, 3] = np.fromstring(o.get('xyz', '0 0 0'), sep=' ')
            t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(o.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        m.apply_transform(transform @ t)
        meshes.append(m)
    return trimesh.util.concatenate(meshes)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    result = _public_loads((a.directory / 'result.json').read_text())
    calls = [_public_loads(s) for s in (a.directory / 'curobo_planner_calls.jsonl').read_text().splitlines()]
    last = _public_loads((a.directory / 'trajectory.jsonl').read_text().splitlines()[-1])
    urdf = asset_root(Path(_public_path('${ROBODOJO_ROOT}'))) / 'Robots/x5/X5A.urdf'
    scene = _public_loads((a.directory / 'official_scene.json').read_text())
    cfg_path = scene['config']['robot']['planner_override_path']
    cfg = yaml.safe_load(Path(cfg_path).read_text())['robot_cfg']['kinematics']
    receiver = 1
    donor = 0
    kines = []
    for rc in result['robot_configs']:
        kines.append(X5Kinematics(urdf, rc['default_root_pos'], rc['default_root_rot']))

    def measured_q(i):
        robot = last['robots'][i]
        return np.array([robot['positions'][robot['joint_names'].index(f'joint{k}')] for k in range(1, 9)])
    donor_t = link_transforms(urdf, kines[donor].base, measured_q(donor))
    donor_mesh = collision_mesh(urdf, 'link6', donor_t['link6'])
    donor_hull = donor_mesh.convex_hull
    proxies = result['native_collision_proxies'][str(receiver)]
    records = []
    for call in calls:
        if call['phase'] != 'grasp_handoff_contact':
            continue
        goal = call['goal_pose_wxyz']
        rr = Rotation.from_quat(np.roll(goal[3:], -1)).as_matrix()
        q = kines[receiver].solve(np.array(goal[:3]), rr, measured_q(receiver)[:6])
        trans = link_transforms(urdf, kines[receiver].base, np.r_[q, measured_q(receiver)[6:]])
        overlaps = []
        for (link, spheres) in cfg['collision_spheres'].items():
            for (sid, sphere) in enumerate(spheres):
                c = trans[link][:3, :3] @ sphere['center'] + trans[link][:3, 3]
                radius = sphere['radius']
                for (key, proxy) in proxies.items():
                    if not proxy['object'].startswith('other_arm/'):
                        continue
                    low = np.array(proxy['world_low_m'])
                    high = np.array(proxy['world_high_m'])
                    gap = float(np.linalg.norm(np.maximum(0, np.maximum(low - c, c - high))) - radius)
                    if gap >= 0:
                        continue
                    entry = {'receiver_link': link, 'sphere_index': sid, 'sphere_radius_m': radius, 'donor_proxy': proxy['object'], 'sphere_to_box_signed_gap_m': gap}
                    if proxy['object'] == 'other_arm/link6':
                        (_, distance, _) = trimesh.proximity.closest_point(donor_mesh, [c])
                        inside = bool(donor_mesh.contains([c])[0]) if donor_mesh.is_watertight else None
                        (_, hull_distance, _) = trimesh.proximity.closest_point(donor_hull, [c])
                        hull_inside = bool(donor_hull.contains([c])[0])
                        entry.update(sphere_to_donor_urdf_mesh_surface_gap_m=float(distance[0] - radius), sphere_center_inside_donor_mesh=inside, sphere_to_donor_convex_hull_signed_gap_m=float((-hull_distance[0] if hull_inside else hull_distance[0]) - radius), sphere_center_inside_donor_hull=hull_inside)
                    overlaps.append(entry)
        records.append({'goal_world_xyz_m': goal[:3], 'cpu_ik_passed': True, 'ik_solution_rad': q.tolist(), 'planner_status': call['status'], 'overlaps_at_one_cpu_ik_solution': overlaps})
    report = {'source_directory': str(a.directory), 'approach_successes': sum((c['phase'] == 'handoff_receiver_approach' and c['status'] == 'Success' for c in calls)), 'contact_failures': sum((c['phase'] == 'grasp_handoff_contact' and c['status'] == 'Fail' for c in calls)), 'actual_receiver_motion_started': any((e['arm'] == receiver for e in result['events'])), 'donor_grasp_rise_m': result.get('physical_grasps', []), 'records': records, 'scope': 'Endpoint proxy replay for one IK branch per goal; not a full mesh collision proof or exhaustive IK infeasibility proof', 'code_preflight_issue': 'Donor route is executed before receiver handoff contact is collision-checked; target yaw search does not alter the fixed handoff pose.'}
    out = a.output or a.directory / 'handoff_diagnosis.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
if __name__ == '__main__':
    main()
