"""Independent USD surface intersection audit; no planner exemptions.

Surface intersection is a finding, not a PhysX penetration-depth measurement.
Reports preserve collision and visible meshes separately and never label missing
trajectory coverage collision-free. Run with the RoboDojo Python environment.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from copy import deepcopy
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

def bootstrap_usd():
    try:
        from pxr import Usd
        return
    except ImportError:
        if os.environ.get('T02_AUDIT_USD_BOOTSTRAPPED'):
            raise
    base = Path(sys.prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages/isaacsim'
    libraries = sorted(base.glob('extscache/omni.usd.libs-*'))
    if not libraries:
        raise RuntimeError('Run in an environment containing Isaac Sim USD libraries')
    env = dict(os.environ, T02_AUDIT_USD_BOOTSTRAPPED='1')
    env['PYTHONPATH'] = os.pathsep.join([str(libraries[0]), env.get('PYTHONPATH', '')])
    env['LD_LIBRARY_PATH'] = os.pathsep.join([str(Path(sys.prefix) / 'lib'), str(libraries[0] / 'bin'), str(base / 'kit'), env.get('LD_LIBRARY_PATH', '')])
    os.execve(sys.executable, [sys.executable, *sys.argv], env)

def matrix(position, quaternion):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()
    t[:3, 3] = position
    return t

@lru_cache(maxsize=256)
def usd_mesh(path, kind):
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    root = stage.GetDefaultPrim()
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    parts = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        parent = prim
        collision = 'collision' in str(prim.GetPath()).lower()
        while parent and parent != stage.GetPseudoRoot():
            collision |= parent.HasAPI(UsdPhysics.CollisionAPI)
            parent = parent.GetParent()
        if kind == 'collision' and (not collision):
            continue
        if kind == 'visual' and (collision or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible'):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), float)
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        points = (np.c_[points, np.ones(len(points))] @ transform)[:, :3]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
        (faces, offset) = ([], 0)
        for count in mesh.GetFaceVertexCountsAttr().Get():
            polygon = indices[offset:offset + count]
            faces.extend(([polygon[0], polygon[i], polygon[i + 1]] for i in range(1, count - 1)))
            offset += count
        if faces:
            part = trimesh.Trimesh(points, faces, process=False)
            if kind == 'collision' and prim.GetAttribute('physics:approximation').Get() == 'convexHull':
                part = part.convex_hull
            parts.append(part)
    if not parts:
        raise ValueError(f'No {kind} mesh: {path}')
    result = trimesh.util.concatenate(parts)
    result.merge_vertices()
    return result

def instance_mesh(obj, root, kind):
    if kind == 'collision' and obj.get('physics_mode') == 'static_visual_with_planner_avoidance':
        certificate = obj.get('quality_certificate', {})
        if certificate.get('static_support_passed') is not True:
            raise ValueError('Static clutter has no support evidence')
        mesh = usd_mesh(str((root / obj['asset_path']).resolve()), 'visual').convex_hull.copy()
    else:
        mesh = usd_mesh(str((root / obj['asset_path']).resolve()), kind).copy()
    mesh.apply_scale(obj['scale_xyz'])
    return mesh

def winding_inside(mesh, points):
    """Closed-solid containment preserving holes without ray-edge ambiguity."""
    triangles = mesh.triangles
    values = []
    for point in points:
        (a, b, c) = np.moveaxis(triangles - point, 1, 0)
        (la, lb, lc) = (np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1), np.linalg.norm(c, axis=1))
        numerator = np.einsum('ij,ij->i', a, np.cross(b, c))
        denominator = la * lb * lc + np.einsum('ij,ij->i', a, b) * lc + np.einsum('ij,ij->i', b, c) * la + np.einsum('ij,ij->i', c, a) * lb
        values.append(abs(np.arctan2(numerator, denominator).sum() / (2 * np.pi)) > 0.5)
    return np.asarray(values)

def pair_finding(first, second, tolerance_m=0.0005):
    """Flag surface crossings and fully contained solids, preserving evidence."""
    if np.any(first.bounds[0] > second.bounds[1]) or np.any(second.bounds[0] > first.bounds[1]):
        return None
    import fcl
    result = fcl.CollisionResult()
    fcl.collide(fcl.CollisionObject(fcl_geometry(first)), fcl.CollisionObject(fcl_geometry(second)), fcl.CollisionRequest(num_max_contacts=8, enable_contact=True), result)
    (hit, contacts) = (result.is_collision, result.contacts)
    containment = []
    if not hit:
        for (name, outer, inner) in [('first', first, second), ('second', second, first)]:
            if outer.is_watertight:
                vertices = inner.vertices
                samples = vertices[np.linspace(0, len(vertices) - 1, min(64, len(vertices)), dtype=int)]
                inside = winding_inside(outer, samples)
                if np.any(inside):
                    distance = np.abs(trimesh.proximity.signed_distance(outer, samples[inside]))
                    if np.any(distance > tolerance_m):
                        containment.append(dict(outer=name, sampled_depth_m=float(distance.max())))
    if not hit and (not containment):
        return None
    return dict(surface_intersection=bool(hit), containment=containment, contact_points_m=[c.pos.tolist() for c in contacts[:8]], reported_contact_depths_m=[float(c.penetration_depth) for c in contacts[:8]], depth_is_physx_measurement=False, watertight=[bool(first.is_watertight), bool(second.is_watertight)])

def audit_layout(path):
    data = _public_loads(path.read_text())
    root = path.parent.parent
    output = dict(session=data['session'], source=str(path), findings=[], errors=[], object_count=len(data['objects']), kinds_checked=['visual', 'collision'], collision_geometry_policy='authored_convexHull_materialized; raw_mesh_for_convexDecomposition')
    for kind in output['kinds_checked']:
        meshes = {}
        for obj in data['objects']:
            name = obj['instance_id']
            try:
                mesh = instance_mesh(obj, root, kind)
                mesh.apply_transform(matrix(obj['position_m'], obj['quaternion_wxyz']))
                meshes[name] = mesh
                depth = data['table']['surface_z_m'] - mesh.bounds[0, 2]
                if depth > 0.0005:
                    output['findings'].append(dict(kind=kind, pair=[name, 'table'], type='below_table_plane', depth_m=float(depth)))
            except Exception as exc:
                output['errors'].append(dict(kind=kind, object=name, error=str(exc)))
        for (first, second) in itertools.combinations(meshes, 2):
            finding = pair_finding(meshes[first], meshes[second])
            if finding:
                output['findings'].append(dict(kind=kind, pair=[first, second], type='mesh_intersection_or_containment', **finding))
    output['status'] = 'incomplete' if output['errors'] else 'findings_require_review' if output['findings'] else 'no_initial_mesh_intersections_found'
    return output

def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)

def repair_layout(path, output, max_shift_m=0.1):
    """Move distractors only; preserve native task poses, scale and inventory."""
    from t02_camera_layout import object_view, camera_for_layout
    original = _public_loads(path.read_text())
    data = deepcopy(original)
    root = path.parent.parent
    changes = []
    for _ in range(20):
        world = {}
        local = {}
        for kind in ('visual', 'collision'):
            for obj in data['objects']:
                key = (kind, obj['instance_id'])
                local[key] = instance_mesh(obj, root, kind)
                world[key] = local[key].copy()
                world[key].apply_transform(matrix(obj['position_m'], obj['quaternion_wxyz']))
        conflicts = []
        for (a, b) in itertools.combinations(data['objects'], 2):
            if any((pair_finding(world[kind, a['instance_id']], world[kind, b['instance_id']]) for kind in ('visual', 'collision'))):
                conflicts.append((a['instance_id'], b['instance_id']))
        if not conflicts:
            data['penetration_repair'] = dict(source=str(path), changes=changes, max_shift_m=max_shift_m, minimum_pair_clearance_m=0.001, task_poses_scales_yaws_unchanged=True, original_layout_retained=True)
            output.parent.mkdir(parents=True, exist_ok=True)
            write_json(output, data)
            return data['penetration_repair']
        degrees = {obj['instance_id']: sum((obj['instance_id'] in pair for pair in conflicts)) for obj in data['objects'] if obj['role'] == 'distractor'}
        choices = sorted((obj for obj in data['objects'] if degrees.get(obj['instance_id'], 0)), key=lambda obj: -degrees[obj['instance_id']])
        moved = False
        for obj in choices:
            name = obj['instance_id']
            origin = next((o for o in original['objects'] if o['instance_id'] == name))
            center = np.asarray(origin['position_m'])
            (managers, moving) = ({}, {})
            for kind in ('visual', 'collision'):
                managers[kind] = trimesh.collision.CollisionManager()
                moving[kind] = trimesh.collision.CollisionManager()
                moving[kind].add_object(name, local[kind, name])
                for other in data['objects']:
                    if other['instance_id'] != name:
                        managers[kind].add_object(other['instance_id'], world[kind, other['instance_id']])
            for radius in np.arange(0.002, max_shift_m + 1e-09, 0.002):
                for angle in np.linspace(0, 2 * np.pi, 48, endpoint=False):
                    candidate = center + np.array([radius * np.cos(angle), radius * np.sin(angle), 0.0])
                    transform = matrix(candidate, obj['quaternion_wxyz'])
                    import fcl
                    blocked = False
                    for k in managers:
                        moving[k].set_transform(name, transform)
                        if managers[k].in_collision_other(moving[k]):
                            blocked = True
                            break
                        distances = fcl.DistanceData(fcl.DistanceRequest(enable_signed_distance=False))
                        managers[k]._manager.distance(moving[k]._manager, distances, fcl.defaultDistanceCallback)
                        if distances.result.min_distance < 0.001:
                            blocked = True
                            break
                    if blocked:
                        continue
                    trial = dict(obj, position_m=candidate.tolist())
                    if not object_view(trial, root, profile=camera_for_layout(data))['passed']:
                        continue
                    contained = False
                    for kind in managers:
                        probe = local[kind, name].copy()
                        probe.apply_transform(transform)
                        if any((pair_finding(probe, world[kind, other['instance_id']]) for other in data['objects'] if other['instance_id'] != name)):
                            contained = True
                            break
                    if contained:
                        continue
                    old = list(obj['position_m'])
                    obj['position_m'] = candidate.tolist()
                    changes.append(dict(object=name, previous_position_m=old, new_position_m=candidate.tolist(), translation_m=(candidate - old).tolist(), total_shift_from_source_m=float(np.linalg.norm(candidate - center))))
                    print('[layout repair]', path.stem, name, radius, flush=True)
                    moved = True
                    break
                if moved:
                    break
            if moved:
                break
        if not moved:
            raise RuntimeError(f'No bounded camera-visible distractor repair for {path.name}: {conflicts}')
    raise RuntimeError('Repair iteration budget exhausted: ' + str(path))

def urdf_origin(element):
    t = np.eye(4)
    if element is not None:
        t[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return t

class RobotMeshes:

    def __init__(self, path):
        root = ET.parse(path).getroot()
        (self.meshes, self.joints) = ({}, [])
        self.parents = set()
        for link in root.findall('link'):
            parts = []
            entries = link.findall('collision') or link.findall('visual')
            for entry in entries:
                geometry = entry.find('geometry/mesh')
                if geometry is None:
                    continue
                mesh = trimesh.load(path.parent / geometry.get('filename'), force='mesh')
                mesh.apply_scale(np.fromstring(geometry.get('scale', '1 1 1'), sep=' '))
                mesh.apply_transform(urdf_origin(entry.find('origin')))
                parts.append(mesh)
            if parts:
                self.meshes[link.get('name')] = trimesh.util.concatenate(parts)
        for joint in root.findall('joint'):
            (parent, child) = (joint.find('parent').get('link'), joint.find('child').get('link'))
            axis = joint.find('axis')
            self.joints.append((joint.get('name'), joint.get('type'), parent, child, urdf_origin(joint.find('origin')), np.fromstring(axis.get('xyz') if axis is not None else '0 0 1', sep=' ')))
            self.parents.add(frozenset((parent, child)))

    def poses(self, config, robot):
        poses = {'base_link': matrix(config['default_root_pos'], config['default_root_rot'])}
        values = dict(zip(robot['joint_names'], robot['positions']))
        remaining = list(self.joints)
        while remaining:
            progress = False
            for item in list(remaining):
                (name, kind, parent, child, origin, axis) = item
                if parent not in poses:
                    continue
                motion = np.eye(4)
                if kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis * values[name]).as_matrix()
                elif kind == 'prismatic':
                    motion[:3, 3] = axis * values[name]
                poses[child] = poses[parent] @ origin @ motion
                remaining.remove(item)
                progress = True
            if not progress:
                raise ValueError('Disconnected URDF joints')
        return poses

def fcl_geometry(mesh):
    import fcl
    cached = mesh._cache['t02_audit_fcl_bvh']
    if cached is not None:
        return cached
    result = fcl.BVHModel()
    result.beginModel(len(mesh.vertices), len(mesh.faces))
    result.addSubModel(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32))
    result.endModel()
    mesh._cache['t02_audit_fcl_bvh'] = result
    return result

def transformed_bounds(mesh, transform):
    corners = np.array(list(itertools.product(*zip(mesh.bounds[0], mesh.bounds[1]))))
    world = corners @ transform[:3, :3].T + transform[:3, 3]
    return np.array([world.min(0), world.max(0)])

@lru_cache(maxsize=4)
def robot_meshes(path):
    return RobotMeshes(path)

def audit_trajectory(episode, output, urdf, initial_layout=None, self_only=False):
    """Check every recorded physics sample with full surfaces, without planner exemptions."""
    import fcl
    layout = _public_loads((initial_layout or episode / 'hard_layout.json').read_text())
    metadata = _public_loads((episode / 'scene_metadata.json').read_text())
    root = initial_layout.parent.parent if initial_layout else episode
    robot_model = robot_meshes(urdf)
    meshes = {o['instance_id']: instance_mesh(o, root, 'collision') for o in layout['objects']}
    poses = {o['instance_id']: matrix(o['position_m'], o['quaternion_wxyz']) for o in layout['objects']}
    table = trimesh.creation.box(extents=[1.36, 1.06, 0.04])
    meshes['table'] = table
    poses['table'] = matrix([0.0, -0.05, layout['table']['surface_z_m'] - 0.02], [1, 0, 0, 0])
    geometries = {name: fcl_geometry(mesh) for (name, mesh) in {**meshes, **{'robot/' + k: v for (k, v) in robot_model.meshes.items()}}.items()}
    (events, samples, maximum_fk_error) = ({}, 0, 0.0)

    def compare(first, a, ta, second, b, tb, row, phase, classification):
        (ba, bb) = (transformed_bounds(a, ta), transformed_bounds(b, tb))
        if np.any(ba[0] > bb[1]) or np.any(bb[0] > ba[1]):
            return
        ga = geometries['robot/' + first.split('/')[-1]] if first.startswith('arm') else geometries[first]
        gb = geometries['robot/' + second.split('/')[-1]] if second.startswith('arm') else geometries[second]
        oa = fcl.CollisionObject(ga, fcl.Transform(ta[:3, :3], ta[:3, 3]))
        ob = fcl.CollisionObject(gb, fcl.Transform(tb[:3, :3], tb[:3, 3]))
        result = fcl.CollisionResult()
        fcl.collide(oa, ob, fcl.CollisionRequest(num_max_contacts=4, enable_contact=True), result)
        if not result.is_collision:
            return
        key = (first, second, phase, classification)
        event = events.setdefault(key, dict(pair=[first, second], phase=phase, classification=classification, first_step=row['step'], last_step=row['step'], samples_with_surface_intersection=0, example_points_m=[c.pos.tolist() for c in result.contacts], maximum_fcl_triangle_contact_depth_m=0.0, depth_is_physx_measurement=False))
        event['last_step'] = row['step']
        event['samples_with_surface_intersection'] += 1
        event['maximum_fcl_triangle_contact_depth_m'] = max(event['maximum_fcl_triangle_contact_depth_m'], *(float(c.penetration_depth) for c in result.contacts))
    with (episode / 'trajectory.jsonl').open() as recorded:
        if initial_layout:
            first = _public_loads(recorded.readline())
            first['objects'] = {obj['instance_id']: dict(position_m=obj['position_m'], quaternion_wxyz=obj['quaternion_wxyz']) for obj in layout['objects'] if obj['role'] == 'target'}
            stream = [json.dumps(first)]
        else:
            stream = recorded
        for line in stream:
            row = _public_loads(line)
            samples += 1
            task_phase = next((robot['phase'] for robot in row['robots'] if robot['phase'] != 'outside_frame'), 'outside_frame')
            for (name, state) in row['objects'].items():
                poses[name] = matrix(state['position_m'], state['quaternion_wxyz'])
            for name in [] if self_only else row['objects']:
                for other in meshes:
                    if other != name:
                        compare(name, meshes[name], poses[name], other, meshes[other], poses[other], row, task_phase, 'task_object_contact_requires_review')
            arms = []
            for (arm, (config, robot)) in enumerate(zip(metadata['robot_configs'], row['robots'])):
                transforms = robot_model.poses(config, robot)
                observed = robot.get('ee_pose_world_xyz_wxyz')
                if observed:
                    maximum_fk_error = max(maximum_fk_error, float(np.linalg.norm(transforms['link6'][:3, 3] - observed[:3])))
                arms.append(transforms)
                for (link, mesh) in robot_model.meshes.items():
                    for other in [] if self_only else meshes:
                        classification = 'robot_support_contact' if link == 'base_link' and other == 'table' else 'grasp_contact_requires_review' if link in ('link7', 'link8') and other == 'mug0' else 'robot_scene_surface_intersection'
                        compare(f'arm{arm}/{link}', mesh, transforms[link], other, meshes[other], poses[other], row, robot['phase'], classification)
                for (first, second) in itertools.combinations(robot_model.meshes, 2):
                    classification = 'joint_connected_contact_requires_review' if frozenset((first, second)) in robot_model.parents else 'same_arm_surface_intersection_requires_review'
                    compare(f'arm{arm}/{first}', robot_model.meshes[first], transforms[first], f'arm{arm}/{second}', robot_model.meshes[second], transforms[second], row, robot['phase'], classification)
            for (a, ma) in [] if self_only else robot_model.meshes.items():
                for (b, mb) in robot_model.meshes.items():
                    compare('arm0/' + a, ma, arms[0][a], 'arm1/' + b, mb, arms[1][b], row, task_phase, 'inter_arm_surface_intersection')
            if samples % 250 == 0:
                print('[trajectory audit]', episode.name, samples, 'samples', len(events), 'contact groups', flush=True)
    report = dict(episode=str(episode), recorded_samples_checked=0 if initial_layout else samples, initial_layout=str(initial_layout) if initial_layout else None, initial_robot_configurations_checked=1 if initial_layout else 0, stride=1, self_only=self_only, fcl_contacts_per_pair_limit=4, contact_depth_scope='sampled_triangle_contacts_not_global_penetration_depth', maximum_link6_fk_position_error_m=maximum_fk_error, robot_fk_position_consistent=maximum_fk_error <= 0.004, findings=list(events.values()), status='findings_require_review' if events else 'no_recorded_surface_intersections_found', limitations=['Recorded samples only; no continuous-time collision certification.', 'USD/URDF surfaces do not reproduce PhysX cooked convex hulls.', 'Contact groups include intended grasp, table support and peg contact; require penetration-depth review.', 'Joint-connected CAD contacts require assembly review; fully-contained robot solids are not certified.', 'Only the recorded target moves; static fixtures and distractors use the saved layout poses.'])
    write_json(output, report)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layouts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repair-to', type=Path, help='Write separate repaired layouts; never overwrite the source')
    parser.add_argument('--trajectory', type=Path)
    parser.add_argument('--urdf', type=Path)
    parser.add_argument('--self-only', action='store_true')
    parser.add_argument('--initial-robots-from', type=Path, help='Use the initial joint configuration from this recorded episode on every supplied layout')
    args = parser.parse_args()
    bootstrap_usd()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.trajectory:
        if not args.urdf:
            parser.error('--trajectory requires --urdf')
        audit_trajectory(args.trajectory, args.output / 'trajectory_audit.json', args.urdf, self_only=args.self_only)
        return
    if args.initial_robots_from:
        if not args.urdf:
            parser.error('--initial-robots-from requires --urdf')
        rows = []
        for path in sorted(args.layouts.glob('session_*.json')):
            row = audit_trajectory(args.initial_robots_from, args.output / (path.stem + '.json'), args.urdf, path)
            rows.append(row)
            print('[initial robots]', path.stem, len(row['findings']), 'contact groups', flush=True)
            write_json(args.output / 'summary.json', dict(layouts_checked=len(rows), all_initial_layouts_checked=len(rows) == 75, dynamic_trajectories_checked=False, layouts=rows))
        return
    rows = []
    for path in sorted(args.layouts.glob('session_*.json')):
        if args.repair_to:
            if not (args.repair_to / path.name).exists() or audit_layout(args.repair_to / path.name)['status'] != 'no_initial_mesh_intersections_found':
                repair_layout(path, args.repair_to / path.name)
            path = args.repair_to / path.name
        row = audit_layout(path)
        rows.append(row)
        write_json(args.output / (path.stem + '.json'), row)
        print(row['session'], row['status'], 'findings', len(row['findings']), 'errors', len(row['errors']), flush=True)
        write_json(args.output / 'summary.json', dict(layouts_checked=len(rows), expected_layouts=75, all_initial_layouts_checked=len(rows) == 75, dynamic_trajectories_checked=False, statuses={status: sum((r['status'] == status for r in rows)) for status in set((r['status'] for r in rows))}, limitations=['Mesh surface tests do not reproduce PhysX convex cooking or contact offsets.', 'No continuous-time robot or object trajectory certification.'], layouts=rows))
if __name__ == '__main__':
    main()
