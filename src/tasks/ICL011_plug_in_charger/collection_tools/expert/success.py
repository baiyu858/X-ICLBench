"""Official task geometry plus both-blade alignment, release and settling checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, Point, Polygon
VERSION = 't11_physical_plug_in_charger_v1'

def rotation(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()

def box_corners(bounds):
    return np.array(list(itertools.product(*zip(*np.asarray(bounds)))))

def blade_sections(vertices, z):
    points = []
    for (i, j) in itertools.combinations(range(8), 2):
        if np.count_nonzero(np.abs(vertices[i] - vertices[j]) > 1e-10) == 0:
            continue
        (a, b) = (vertices[i], vertices[j])
        if abs(b[2] - a[2]) < 1e-12:
            if abs(a[2] - z) < 1e-08:
                points.extend([a[:2], b[:2]])
        elif min(a[2], b[2]) - 1e-10 <= z <= max(a[2], b[2]) + 1e-10:
            points.append((a + (b - a) * ((z - a[2]) / (b[2] - a[2])))[:2])
    return MultiPoint(points).convex_hull if points else None

def insertion_metrics(states, geometry, pair, native_boxes):
    (charger, socket) = (states['charger'], states['socket'])
    (cp, cr) = (np.asarray(charger['position_m']), rotation(charger['quaternion_wxyz']))
    (sp, sr) = (np.asarray(socket['position_m']), rotation(socket['quaternion_wxyz']))
    relative_r = sr.T @ cr
    relative_p = sr.T @ (cp - sp)
    (top, floor) = (geometry['socket_surface_z_m'], geometry['socket_floor_z_m'])
    blade_records = []
    for blade in geometry['blades']:
        vertices = box_corners(blade['bounds_m']) @ relative_r.T + relative_p
        center = vertices.mean(0)
        reference = geometry['slot_profiles'][2]
        slot_index = min(pair['slot_indices'], key=lambda i: Polygon(reference['slots_xy_m'][i]).distance(Point(center[:2])))
        containment = []
        for profile in geometry['slot_profiles']:
            section = blade_sections(vertices, profile['z_m'])
            if section is not None and (not section.is_empty):
                aperture = Polygon(profile['slots_xy_m'][slot_index])
                containment.append(bool(aperture.buffer(0.0001).covers(section)))
        tip = np.asarray(blade['tip_local_m']) @ relative_r.T + relative_p
        blade_records.append({'slot_index': slot_index, 'tip_socket_local_m': tip.tolist(), 'depth_m': float(top - tip[2]), 'floor_clearance_m': float(tip[2] - floor), 'sections_checked': len(containment), 'sections_inside': bool(containment and all(containment)), 'passed': bool(top - tip[2] > 0.0135 and tip[2] > floor + 0.0005 and (len(containment) >= 2) and all(containment))})
    cb = np.asarray(native_boxes['charger']) @ cr.T + cp
    sb = np.asarray(native_boxes['socket']) @ sr.T + sp
    native_depth = float(sb[:, 2].max() - cb[:, 2].min())
    native_xy = bool(MultiPoint(sb[:, :2]).convex_hull.contains(Point(cp[:2])) and cp[2] > sb[:, 2].min())
    up_angle = float(np.degrees(np.arccos(np.clip(cr[:, 1] @ [0, 0, 1], -1, 1))))
    native = bool(native_depth > 0.015 and native_xy and (up_angle < 10.0))
    body = box_corners(geometry['body_bounds_m']) @ relative_r.T + relative_p
    shell_penetration = max(0.0, float(top - body[:, 2].min()))
    distinct = len({b['slot_index'] for b in blade_records}) == 2
    passed = native and distinct and all((b['passed'] for b in blade_records)) and (shell_penetration < 0.0007)
    return {'passed': bool(passed), 'official_geometry_passed': native, 'official_bbox_depth_m': native_depth, 'official_xy_inside': native_xy, 'charger_up_angle_deg': up_angle, 'blades': blade_records, 'body_shell_penetration_proxy_m': shell_penetration, 'distinct_slots': distinct}

def evaluate(window, geometry, pair, native_boxes, grippers_open, parked, retreated, measured_lift, physics_dt=1 / 240):
    failures = []
    if not np.isfinite(physics_dt) or physics_dt <= 0:
        raise ValueError('Invalid physics dt')
    required = int(np.ceil(0.5 / physics_dt))
    if len(window) < required:
        failures.append(f'Need at least {required} final samples (0.5 seconds)')
    if not grippers_open:
        failures.append('Grippers not released')
    if not parked:
        failures.append('Arms not parked')
    if not retreated:
        failures.append('Fingers not clear of charger')
    if measured_lift < 0.04:
        failures.append('No sustained measured charger lift')
    window = window[-required:]
    records = []
    for states in window:
        if not all((np.isfinite(np.r_[s['position_m'], s['quaternion_wxyz'], s['speed'], s['angular_speed']]).all() for s in states.values())):
            failures.append('Nonfinite measured object state')
            continue
        records.append(insertion_metrics(states, geometry, pair, native_boxes))
    if len(records) != required or not all((r['passed'] for r in records)):
        failures.append('Official geometry or both-blade physical insertion checks failed')
    spans = {}
    for name in ('charger', 'socket'):
        rows = [states[name] for states in window]
        span = float(np.linalg.norm(np.ptp([s['position_m'] for s in rows], axis=0))) if rows else float('inf')
        spans[name] = span
        if not rows or span > 0.0015 or max((s['speed'] for s in rows)) > 0.015 or (max((s['angular_speed'] for s in rows)) > 0.2):
            failures.append(name + ' not stable after release')
    return {'success': not failures, 'score': 100 if not failures else 0, 'contract_version': VERSION, 'failure_reasons': sorted(set(failures)), 'socket_pair': pair['name'], 'stable_window_s': 0.5, 'position_spans_m': spans, 'last': records[-1] if records else None, 'scope': 'official bbox predicates plus sampled blade cross-sections and body-shell proxy; no electrical verification or full contact-force proof'}
