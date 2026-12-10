"""Versioned construction/workpiece separation used by every official entrypoint."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
VERSION = 'icl015_forward_workspace_v9_pickup'
SOURCE_SHIFT = np.array([0.1, 0.18, 0.0])
TOWER_CENTER = np.array([0.0, -0.185])
ARCH_DONOR_HORIZONTAL_RADIUS = 0.465
TOP_PICK_HORIZONTAL_RADIUS = 0.5
RED_TOP_PICK_CENTER_GAP = 0.1
LOCAL_PICKUP_ADJUSTMENTS = {41: {'support_b': np.array([0.024901033518625715, -0.054588813228575284, 0.0])}}

def apply_forward_workspace(layout, metadata):
    from tower_collision import oriented_box_separation
    (layout, metadata) = (copy.deepcopy(layout), copy.deepcopy(metadata))
    if metadata.get('forward_workspace'):
        raise ValueError('Forward workspace must be applied exactly once')
    objects = {o['label']: o for group in layout['Rigid'].values() for o in group}
    dimensions = {k: np.asarray(v) for (k, v) in metadata['object_dimensions_m'].items()}
    before = {k: list(o['default_pos']) for (k, o) in objects.items()}
    for obj in objects.values():
        obj['default_pos'] = (np.asarray(obj['default_pos']) + SOURCE_SHIFT).tolist()
    blue = objects['arch_blue']
    rotation = Rotation.from_quat(np.roll(blue['default_ori'], -1)).as_matrix()
    candidates = [[-0.16, -0.075]]
    candidates += [[x, y] for y in (-0.1, -0.05, 0.0, 0.05, 0.1, 0.15) for x in (-0.24, -0.2, -0.16, -0.12, -0.08)]
    tested = []
    for xy in candidates:
        center = np.r_[xy, blue['default_pos'][2]]
        gaps = []
        for (label, obj) in objects.items():
            if label == 'arch_blue':
                continue
            other = Rotation.from_quat(np.roll(obj['default_ori'], -1)).as_matrix()
            gaps.append(oriented_box_separation(center, rotation, dimensions['arch_blue'], np.asarray(obj['default_pos']), other, dimensions[label]))
        tested.append(dict(xy_m=xy, minimum_object_gap_m=float(min(gaps))))
        if min(gaps) >= 0.008:
            blue['default_pos'] = center.tolist()
            break
    else:
        raise ValueError('No nonoverlapping left-arm blue-arch pickup location')
    from arch_edge_grasp import edge_offsets
    red = objects['arch_red']
    red_rotation = Rotation.from_quat(np.roll(red['default_ori'], -1)).as_matrix()
    donor = np.asarray(metadata['arch_donor_base_position_m'])[:2]
    red_original = np.asarray(red['default_pos']).copy()
    offsets = edge_offsets(red_rotation, donor[0], dimensions['arch_red'][0])

    def donor_radius(center):
        return min((float(np.linalg.norm((center + red_rotation[:, 0] * offset)[:2] - donor)) for offset in offsets))
    red_tested = []
    red_candidates = [red_original[:2].tolist()]
    if donor_radius(red_original) > ARCH_DONOR_HORIZONTAL_RADIUS:
        grid = [[x, y] for x in (-0.32, -0.28, -0.24, -0.2, -0.16, -0.12, -0.08, -0.04) for y in (-0.095, -0.075, -0.05, -0.025, 0.0, 0.025, 0.05)]
        red_candidates += sorted(grid, key=lambda xy: np.linalg.norm(np.asarray(xy) - red_original[:2]))
    for xy in red_candidates:
        center = np.r_[xy, red_original[2]]
        radius = donor_radius(center)
        gaps = []
        for (label, obj) in objects.items():
            if label == 'arch_red':
                continue
            other = Rotation.from_quat(np.roll(obj['default_ori'], -1)).as_matrix()
            gaps.append(oriented_box_separation(center, red_rotation, dimensions['arch_red'], np.asarray(obj['default_pos']), other, dimensions[label]))
        unchanged = np.allclose(center, red_original, atol=1e-12, rtol=0)
        passed = radius <= ARCH_DONOR_HORIZONTAL_RADIUS and (unchanged or min(gaps) >= 0.008)
        red_tested.append(dict(xy_m=xy, minimum_object_gap_m=float(min(gaps)), horizontal_grasp_radius_m=radius, passed=passed))
        if passed:
            red['default_pos'] = center.tolist()
            break
    else:
        raise ValueError('No clear red-arch pickup location in left-donor workspace')
    top = objects['top']
    top_rotation = Rotation.from_quat(np.roll(top['default_ori'], -1)).as_matrix()
    top_original = np.asarray(top['default_pos']).copy()
    red_center = np.asarray(red['default_pos']).copy()
    bases = [donor, np.asarray(metadata['arch_receiver_base_position_m'])[:2]]

    def top_radius(center):
        return float(min((np.linalg.norm(center[:2] - base) for base in bases)))
    top_candidates = [top_original[:2].tolist()]
    if top_radius(top_original) > TOP_PICK_HORIZONTAL_RADIUS:
        grid = [[x, y] for y in (-0.1, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16) for x in (-0.28, -0.26, -0.24, -0.22, -0.2, -0.18, -0.16, -0.14, -0.12, -0.1, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.24, 0.26, 0.28)]
        top_candidates += sorted(grid, key=lambda xy: (top_radius(np.r_[xy, top_original[2]]), np.linalg.norm(np.asarray(xy) - top_original[:2])))
    top_tested = []
    for xy in top_candidates:
        center = np.r_[xy, top_original[2]]
        radius = top_radius(center)
        gaps = []
        for (label, obj) in objects.items():
            if label == 'top':
                continue
            other = Rotation.from_quat(np.roll(obj['default_ori'], -1)).as_matrix()
            gaps.append(oriented_box_separation(center, top_rotation, dimensions['top'], np.asarray(obj['default_pos']), other, dimensions[label]))
        unchanged = np.allclose(center, top_original, atol=1e-12, rtol=0)
        red_top_center_gap = float(np.linalg.norm(center[:2] - red_center[:2]))
        passed = radius <= TOP_PICK_HORIZONTAL_RADIUS and red_top_center_gap >= RED_TOP_PICK_CENTER_GAP and (unchanged or min(gaps) >= 0.008)
        top_tested.append(dict(xy_m=xy, minimum_object_gap_m=float(min(gaps)), horizontal_grasp_radius_m=radius, red_top_pickup_center_gap_m=red_top_center_gap, passed=passed))
        if passed:
            top['default_pos'] = center.tolist()
            break
    else:
        raise ValueError('No clear top-piece pickup location in either X5 workspace')
    local_adjustments = LOCAL_PICKUP_ADJUSTMENTS.get(metadata.get('episode_id'), {})
    for (label, delta) in local_adjustments.items():
        obj = objects[label]
        center = np.asarray(obj['default_pos']) + delta
        rotation = Rotation.from_quat(np.roll(obj['default_ori'], -1)).as_matrix()
        for (other_label, other) in objects.items():
            if other_label == label:
                continue
            other_rotation = Rotation.from_quat(np.roll(other['default_ori'], -1)).as_matrix()
            if oriented_box_separation(center, rotation, dimensions[label], np.asarray(other['default_pos']), other_rotation, dimensions[other_label]) < 0.008:
                raise ValueError('Local pickup adjustment leaves less than 8mm object clearance: ' + label)
        obj['default_pos'] = center.tolist()
    pickup_audit = None
    table = layout['Table']
    low = np.asarray(table['default_pos'])[:2] - np.asarray(table['scale'])[:2] / 2
    high = np.asarray(table['default_pos'])[:2] + np.asarray(table['scale'])[:2] / 2
    bounds = {}
    clearance = {}
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    for (label, obj) in objects.items():
        center = np.asarray(obj['default_pos'])
        r = Rotation.from_quat(np.roll(obj['default_ori'], -1)).as_matrix()
        pts = corners * dimensions[label] / 2 @ r.T + center
        if np.any(pts[:, :2].min(0) < low + 0.02) or np.any(pts[:, :2].max(0) > high - 0.02):
            raise ValueError('Shifted object leaves native tabletop: ' + label)
        clearance[label] = float(pts[:, 1].min() + 0.15)
        if clearance[label] < 0.015:
            raise ValueError('Shifted workpiece enters reserved construction zone: ' + label)
        bounds[label] = [pts.min(0).tolist(), pts.max(0).tolist()]
        for (i, key) in enumerate(('xlim', 'ylim', 'zlim')):
            obj[key] = [float(center[i])] * 2
        metadata['requested_positions_m'][label] = center.tolist()
    metadata.update(source_xy_and_orientation_preserved=False, source_orientation_preserved=True)
    metadata['forward_workspace'] = dict(version=VERSION, translation_xyz_m=SOURCE_SHIFT.tolist(), pickup_adjustments_m=pickup_audit['adjustments_m'] if pickup_audit else {}, all_six_pickup_corridors_checked=bool(pickup_audit), local_pickup_adjustments_m={k: v.tolist() for (k, v) in local_adjustments.items()}, tower_center_xy_m=TOWER_CENTER.tolist(), blue_pickup_candidates=tested, blue_pickup_xy_m=blue['default_pos'][:2], source_positions_m=before, red_pickup_xy_m=red['default_pos'][:2], red_pickup_candidates=red_tested, red_pickup_adjustment_xyz_m=(np.asarray(red['default_pos']) - red_original).tolist(), red_donor_horizontal_radius_limit_m=ARCH_DONOR_HORIZONTAL_RADIUS, red_donor_base_xy_m=donor.tolist(), red_donor_workspace_screen_passed=True, workspace_screen_is_full_route_proof=False, top_pickup_xy_m=top['default_pos'][:2], top_pickup_candidates=top_tested, top_pickup_adjustment_xyz_m=(np.asarray(top['default_pos']) - top_original).tolist(), top_pick_horizontal_radius_limit_m=TOP_PICK_HORIZONTAL_RADIUS, red_top_pickup_center_gap_limit_m=RED_TOP_PICK_CENTER_GAP, top_pick_workspace_screen_passed=True, actual_positions_m=metadata['requested_positions_m'], bounds_world_m=bounds, source_objects_clear_of_construction_zone=True, source_layout_files_modified=False, object_geometry_and_physics_unchanged=True)
    return (layout, metadata)
