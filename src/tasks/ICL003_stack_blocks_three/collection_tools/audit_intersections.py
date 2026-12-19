"""Read-only layout and recorded-pose intersection audit; never runs a simulator.

Disjoint enclosing boxes prove separation. An overlapping robot envelope is
reported for mesh-level review, not silently called a mesh collision.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from datetime import datetime, timezone
from functools import lru_cache
import itertools
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
from scene import REPO, load_layout, prepare_runtime_layout, RUNTIME_LAYOUT_POLICY
from core.common.asset_paths import asset_root, official_object_paths

def rotation(q):
    return Rotation.from_quat(np.roll(np.asarray(q), -1, axis=-1)).as_matrix()

def box_gap(a, b):
    """Normalized separating-axis gap for two boxes; negative means overlap."""
    (pa, ra, sa) = a
    (pb, rb, sb) = b
    ra = np.asarray(ra)
    rb = np.asarray(rb)
    axes = [ra[..., :, i] for i in range(3)] + [rb[..., :, i] for i in range(3)]
    axes += [np.cross(ra[..., :, i], rb[..., :, j]) for i in range(3) for j in range(3)]
    gaps = []
    for axis in axes:
        length = np.linalg.norm(axis, axis=-1)
        axis = axis / np.maximum(length[..., None], 1e-15)
        radius_a = np.sum(np.abs(np.einsum('...ji,...j->...i', ra, axis)) * np.asarray(sa) / 2, axis=-1)
        radius_b = np.sum(np.abs(np.einsum('...ji,...j->...i', rb, axis)) * np.asarray(sb) / 2, axis=-1)
        gap = np.abs(np.sum((np.asarray(pb) - pa) * axis, axis=-1)) - radius_a - radius_b
        gaps.append(np.where(length > 1e-08, gap, -np.inf))
    return np.max(np.asarray(gaps), axis=0)

def aabb(low, high):
    (low, high) = (np.asarray(low), np.asarray(high))
    return ((low + high) / 2, np.eye(3), high - low)

def bounds(box):
    (p, r, s) = box
    half = np.abs(r) @ (np.asarray(s) / 2)
    return (p - half, p + half)

@lru_cache(None)
def asset_bounds(index):
    from pxr import Usd, UsdGeom
    path = official_object_paths(REPO, 'block', index)['usd']
    stage = Usd.Stage.Open(str(path))
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
    return (np.asarray(bound.GetMin()), np.asarray(bound.GetMax()))

def source_boxes(layout):
    boxes = {}
    for item in layout['Rigid']['block']:
        (low, high) = asset_bounds(item['category_idx'])
        local = (low + high) / 2 * np.asarray(item['scale'])
        r = rotation(item['default_ori'])
        boxes[item['label']] = (np.asarray(item['default_pos']) + r @ local, r, (high - low) * np.asarray(item['scale']))
    return boxes

def validate_live_initial_scene(episode, tolerance=0.001):
    """Fail before task motion when actual initialized layout envelopes overlap."""
    from core.common.native_curobo import geometry_collision_paths
    from core.common.hard_scene_usd import world_bounds
    boxes = {}
    for (name, obj) in episode.native_objects.items():
        (low, high) = asset_bounds(int(obj.instance_config['category_idx']))
        scale = np.asarray(obj.instance_config['scale'])
        (p, r) = episode.pose(name)
        boxes[name] = (p + r @ ((low + high) / 2 * scale), r, (high - low) * scale)
    hard = episode.result.get('hard_scene') or {'distractors': []}
    if getattr(episode.args, 'reference_session', None) is not None:
        from pxr import Usd, UsdGeom
        from core.common.native_x5 import numpy_value
        clutter = []
        for obj in episode.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values():
            if obj.instance_config.get('category') != 'reference_clutter':
                continue
            source = Usd.Stage.Open(obj.usd_path)
            bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy']).ComputeWorldBound(source.GetDefaultPrim()).ComputeAlignedRange()
            (low, high) = (np.array(bound.GetMin()), np.array(bound.GetMax()))
            (p, q) = obj.get_world_pose()
            r = rotation(numpy_value(q).reshape(4))
            scale = np.asarray(obj.instance_config['scale'])
            clutter.append((str(obj.instance_config['label']), (numpy_value(p).reshape(3) + r @ ((low + high) / 2 * scale), r, (high - low) * scale)))
    else:
        clutter = [(x['asset']['id'], aabb(*world_bounds(episode.stage, x['prim_path']))) for x in hard['distractors']]
    fixed = []
    for (name, obj) in episode.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').items():
        if obj.instance_config.get('category') == 'reference_clutter':
            continue
        for path in geometry_collision_paths(episode.stage, obj.prim_path):
            fixed.append((path, aabb(*world_bounds(episode.stage, path))))
    table_depth = max((float(episode.tabletop_z - bounds(b)[0][2]) for b in boxes.values()))
    block_gap = min((float(box_gap(a, b)) for (a, b) in itertools.combinations(boxes.values(), 2)))
    clutter_gap = min((float(box_gap(a, b)) for ((_, a), (_, b)) in itertools.combinations(clutter, 2)), default=None)
    task_clutter = min((float(box_gap(a, b)) for a in boxes.values() for (_, b) in clutter), default=None)
    fixed_gap = min((float(box_gap(a, b)) for a in list(boxes.values()) + [b for (_, b) in clutter] for (_, b) in fixed), default=None)
    contact_checks = []
    if getattr(episode.args, 'reference_session', None) is not None:
        from reference_support import visible_world_z
        for obj in episode.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values():
            if obj.instance_config.get('category') != 'reference_clutter':
                continue
            check = visible_world_z(episode.stage, obj.prim_path)
            check.update(label=str(obj.instance_config['label']), support_gap_m=check['minimum_z_m'] - episode.tabletop_z)
            contact_checks.append(check)
        clutter_depth = max((float(episode.tabletop_z - x['minimum_z_m']) for x in contact_checks), default=0.0)
        clutter_support_gap = max((float(x['support_gap_m']) for x in contact_checks), default=0.0)
    else:
        clutter_depth = max((float(episode.tabletop_z - bounds(b)[0][2]) for (_, b) in clutter), default=0.0)
        clutter_support_gap = 0.0
    mesh_checks = []
    clutter_separated = clutter_gap is None or clutter_gap >= 0
    if getattr(episode.args, 'reference_session', None) is not None and not clutter_separated:
        from reference_mesh_contact import meshes, check_pair
        objects = {str(obj.instance_config['label']): obj for obj in episode.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').values() if obj.instance_config.get('category') == 'reference_clutter'}
        mesh_cache = {}
        for ((left, a), (right, b)) in itertools.combinations(clutter, 2):
            if box_gap(a, b) >= 0:
                continue
            for name in (left, right):
                if name not in mesh_cache:
                    mesh_cache[name] = meshes(episode.stage, objects[name].prim_path)
            mesh_checks.append(dict(objects=[left, right], **check_pair(mesh_cache[left], mesh_cache[right])))
        clutter_separated = bool(mesh_checks) and all((x['passed'] for x in mesh_checks))
    passed = max(table_depth, clutter_depth, clutter_support_gap) <= tolerance and block_gap >= -tolerance and clutter_separated and all(gap is None or gap >= 0 for gap in (task_clutter, fixed_gap))
    report = dict(passed=bool(passed), policy='reference_oriented_separation_actual_visible_surface_support_v3' if getattr(episode.args, 'reference_session', None) is not None else 'actual_initialized_scene_enclosing_geometry_v1', contact_tolerance_m=tolerance, maximum_block_table_overlap_m=max(0.0, table_depth), maximum_clutter_table_overlap_m=max(0.0, clutter_depth), maximum_clutter_support_gap_m=max(0.0, clutter_support_gap), clutter_contact_checks=contact_checks, minimum_block_pair_gap_m=block_gap, minimum_clutter_gap_m=clutter_gap, minimum_task_clutter_gap_m=task_clutter, minimum_fixed_geometry_gap_m=fixed_gap, clutter_mesh_narrow_phase=mesh_checks)
    (episode.args.output_dir / 'layout_intersection_check.json').write_text(json.dumps(report, indent=2) + '\n')
    if not passed:
        raise RuntimeError('Actual initialized layout failed the nonintersection check: ' + str(report))
    return report

class RobotEnvelopes:

    def __init__(self):
        import trimesh
        self.urdf = asset_root(REPO) / 'Robots/x5/X5A.urdf'
        tree = ET.parse(self.urdf).getroot()
        self.joints = list(tree.findall('joint'))
        self.meshes = []
        for link in tree.findall('link'):
            entries = list(link.findall('collision')) or list(link.findall('visual'))
            for (number, item) in enumerate(entries):
                mesh = item.find('geometry/mesh')
                if mesh is None:
                    raise ValueError('Unhandled URDF geometry')
                scene = trimesh.load(self.urdf.parent / mesh.attrib['filename'], force='scene')
                (low, high) = np.asarray(scene.bounds)
                scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                origin = self.origin(item.find('origin'))
                self.meshes.append((link.attrib['name'], number, (low + high) / 2 * scale, (high - low) * scale, origin))

    @staticmethod
    def origin(element):
        t = np.eye(4)
        if element is not None:
            t[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
            t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        return t

    def poses(self, robot_rows, config):
        q = np.asarray([x['positions'] for x in robot_rows])
        names = robot_rows[0]['joint_names']
        n = len(q)
        base = np.eye(4)
        base[:3, :3] = rotation(config['default_root_rot'])
        base[:3, 3] = config['default_root_pos']
        transforms = {'base_link': np.broadcast_to(base, (n, 4, 4)).copy()}
        pending = self.joints.copy()
        while pending:
            previous = len(pending)
            for joint in pending.copy():
                parent = joint.find('parent').attrib['link']
                child = joint.find('child').attrib['link']
                if parent not in transforms:
                    continue
                motion = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
                kind = joint.attrib['type']
                if kind != 'fixed':
                    axis = np.fromstring(joint.find('axis').attrib['xyz'], sep=' ')
                    value = q[:, names.index(joint.attrib['name'])]
                    if kind in ('revolute', 'continuous'):
                        motion[:, :3, :3] = Rotation.from_rotvec(value[:, None] * axis).as_matrix()
                    elif kind == 'prismatic':
                        motion[:, :3, 3] = value[:, None] * axis
                    else:
                        raise ValueError('Unhandled joint ' + kind)
                transforms[child] = transforms[parent] @ self.origin(joint.find('origin')) @ motion
                pending.remove(joint)
            if len(pending) == previous:
                raise ValueError('URDF chain cannot be resolved')
        return transforms

    def boxes(self, transforms):
        for (link, number, center, size, origin) in self.meshes:
            t = transforms[link] @ origin
            yield (link + ':' + str(number), (t[:, :3, 3] + np.einsum('nij,j->ni', t[:, :3, :3], center), t[:, :3, :3], size))

def audit(batch, tolerance):
    from pxr import Usd
    state = _public_loads((batch / 'batch_result.json').read_text())
    accepted = [batch / name for name in state['accepted'].values()]
    if not accepted:
        raise ValueError('A completed native scene is needed for fixed-geometry evidence')
    reference = _public_loads((accepted[0] / 'result.json').read_text())
    reference_layout = _public_loads((accepted[0] / 'layout.json').read_text())
    fixed = [(p['prim_path'], aabb(p['world_low_m'], p['world_high_m'])) for p in reference['native_collision_proxies']['0'].values() if 'camera_stand' in p['prim_path']]
    robot = RobotEnvelopes()
    first = _public_loads(next((accepted[0] / 'trajectory.jsonl').open()))
    parked = []
    for (index, config) in enumerate(reference['robot_configs']):
        transforms = robot.poses([first['robots'][index]], config)
        parked += [(f'arm{index}/{name}', (box[0][0], box[1][0], box[2])) for (name, box) in robot.boxes(transforms)]
    layouts = []
    violations = []
    candidates = []
    source_violations = []
    corrections = []
    for slot in range(75):
        (layout, meta) = load_layout(REPO, slot % 55, slot // 55)
        if layout['Geometry']['camera_stand'] != reference_layout['Geometry']['camera_stand']:
            raise ValueError('Stand transform differs; reference fixed bounds cannot be reused')
        z = layout['Table']['default_pos'][2] + layout['Table']['scale'][2] / 2
        original_boxes = source_boxes(layout)
        original_depth = max((float(z - bounds(b)[0][2]) for b in original_boxes.values()))
        if original_depth > tolerance:
            source_violations.append(dict(slot=slot, layout_index=slot % 55, variant=slot // 55, maximum_original_table_overlap_m=original_depth))
        (runtime, changes) = prepare_runtime_layout(layout, meta['dimensions_m'])
        if changes:
            corrections.append(dict(slot=slot, changes=changes))
        boxes = source_boxes(runtime)
        table_depth = max((float(z - bounds(b)[0][2]) for b in boxes.values()))
        gaps = [float(box_gap(a, b)) for (a, b) in itertools.combinations(boxes.values(), 2)]
        fixed_gap = min((float(box_gap(b, f)) for b in boxes.values() for (_, f) in fixed + parked))
        row = dict(slot=slot, layout_index=slot % 55, variant=slot // 55, original_table_overlap_m=max(0.0, original_depth), runtime_corrections=changes, maximum_table_overlap_m=max(0.0, table_depth), minimum_block_pair_gap_m=min(gaps), minimum_fixed_or_parked_envelope_gap_m=fixed_gap)
        if table_depth > tolerance or min(gaps) < -tolerance:
            violations.append(dict(scope='official_layout', **row))
        if fixed_gap < 0:
            candidates.append(dict(scope='official_layout_vs_fixed_envelopes', **row))
        layouts.append(row)
    cases = []
    directories = accepted.copy()
    running = [batch / x['directory'] for x in state['attempts'] if x['status'] == 'running']
    for directory in running:
        if (directory / 'hard_scene.json').exists():
            directories.append(directory)
    for directory in directories:
        hard = _public_loads((directory / 'hard_scene.json').read_text())
        layout = _public_loads((directory / 'layout.json').read_text())
        items = hard['distractors']
        table_z = hard['placement']['tabletop_z']
        clutter = [(x['asset']['id'], aabb(*x['actual_bounds_world_m'])) for x in items]
        circle_gaps = [np.linalg.norm(np.asarray(a['position_xyz_m'][:2]) - b['position_xyz_m'][:2]) - a['footprint_radius_m'] - b['footprint_radius_m'] for (a, b) in itertools.combinations(items, 2)]
        actual_gap = min((float(box_gap(a, b)) for ((_, a), (_, b)) in itertools.combinations(clutter, 2)))
        clutter_fixed_gap = min((float(box_gap(b, f)) for (_, b) in clutter for (_, f) in fixed + parked))
        clutter_depth = max((float(table_z - np.asarray(x['actual_bounds_world_m'])[0, 2]) for x in items))
        task_clutter_gap = min((float(box_gap(a, b)) for a in source_boxes(layout).values() for (_, b) in clutter))
        row = dict(directory=directory.name, accepted=directory in accepted, distractor_count=len(items), minimum_clutter_footprint_clearance_m=float(min(circle_gaps)), minimum_actual_clutter_aabb_gap_m=actual_gap, minimum_clutter_fixed_or_parked_gap_m=clutter_fixed_gap, minimum_initial_task_clutter_gap_m=task_clutter_gap, maximum_clutter_table_overlap_m=max(0.0, clutter_depth))
        if min(circle_gaps) < 0.04 - 1e-08 or actual_gap < 0 or task_clutter_gap < 0 or (clutter_depth > tolerance):
            violations.append(dict(scope='applied_clutter', **row))
        if clutter_fixed_gap < 0:
            candidates.append(dict(scope='clutter_vs_fixed_envelopes', **row))
        rows = []
        with (directory / 'trajectory.jsonl').open() as stream:
            for line in stream:
                try:
                    rows.append(_public_loads(line))
                except json.JSONDecodeError:
                    break
        if rows:
            result = _public_loads((directory / 'result.json').read_text())
            dimensions = _public_loads((directory / 'layout_provenance.json').read_text())['dimensions_m']
            track_boxes = {name: (np.asarray([x['objects'][name]['position_m'] for x in rows]), rotation([x['objects'][name]['quaternion_wxyz'] for x in rows]), np.asarray(size)) for (name, size) in dimensions.items()}
            worst_table = max((float(np.max(table_z - (p[:, 2] - np.einsum('nij,j->ni', np.abs(r), size / 2)[:, 2]))) for (p, r, size) in track_boxes.values()))
            worst_pair = max((float(np.max(-box_gap(a, b))) for (a, b) in itertools.combinations(track_boxes.values(), 2)))
            row.update(recorded_physics_samples=len(rows), maximum_recorded_block_table_overlap_m=max(0.0, worst_table), maximum_recorded_block_pair_overlap_m=max(0.0, worst_pair))
            if worst_table > tolerance or worst_pair > tolerance:
                violations.append(dict(scope='recorded_block_poses', directory=directory.name, maximum_table_overlap_m=worst_table, maximum_block_overlap_m=worst_pair))
            motion_clutter = min((float(np.min(box_gap(a, b))) for a in track_boxes.values() for (_, b) in clutter))
            row['minimum_recorded_task_clutter_gap_m'] = motion_clutter
            if motion_clutter < 0:
                violations.append(dict(scope='recorded_blocks_vs_clutter', directory=directory.name, gap_m=motion_clutter))
            config = result.get('robot_configs', reference['robot_configs'])
            for index in range(2):
                transforms = robot.poses([x['robots'][index] for x in rows], config[index])
                ee = np.asarray([x['robots'][index]['ee_pose_world_xyz_wxyz'][:3] for x in rows])
                error = float(np.max(np.linalg.norm(transforms['link6'][:, :3, 3] - ee, axis=1)))
                row[f'arm{index}_maximum_fk_crosscheck_error_m'] = error
                if error > 0.001:
                    raise ValueError('URDF/native measured poses disagree; no robot separation conclusion')
                minimum = np.inf
                for (name, box) in robot.boxes(transforms):
                    for (clutter_name, other) in clutter:
                        gaps = box_gap(box, other)
                        gap = float(np.min(gaps))
                        minimum = min(minimum, gap)
                        if gap < 0:
                            at = int(np.argmin(gaps))
                            candidates.append(dict(scope='recorded_robot_envelope_vs_clutter', directory=directory.name, arm=index, link=name, clutter=clutter_name, step=rows[at]['step'], gap_m=gap))
                row[f'arm{index}_minimum_recorded_clutter_envelope_gap_m'] = minimum
        cases.append(row)
    return dict(audited_at=datetime.now(timezone.utc).isoformat(), policy='source_and_recorded_enclosing_geometry_v1', usd_version=list(Usd.GetVersion()), contact_tolerance_m=tolerance, official_layout_count=len(layouts), runtime_layout_policy=RUNTIME_LAYOUT_POLICY, source_layout_violations=source_violations, corrected_layout_count=len(corrections), runtime_layout_corrections=corrections, accepted_episodes_checked=len(accepted), applied_cases_checked=len(cases), layouts=layouts, cases=cases, violations=violations, unresolved_envelope_candidates=candidates, passed=not violations and (not candidates), limitations=['No claim of mathematical zero overlap below the explicit numerical contact tolerance.', 'Recorded robot checks cover observed physics samples, not continuous swept volumes.', 'Future Hard seeds need their own runtime check; future 75 scenes are not yet physically instantiated.', 'Intentional mounts and gripper-object contact are not classified as layout defects.'])
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--contact-tolerance', type=float, default=0.001)
    args = parser.parse_args()
    report = audit(args.batch.resolve(), args.contact_tolerance)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for (k, v) in report.items() if k not in ('layouts', 'cases')}, indent=2), flush=True)
