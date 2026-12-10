"""Project complete object geometry through the actual recording head camera."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.official_environment import CameraProfile, DEFAULT_CAMERA_PROFILE
MARGIN_PX = 12.0

def camera_for_layout(data):
    """Use a layout's recorded head camera when present; preserve old layouts."""
    saved = data.get('recording_camera_profile')
    return CameraProfile(**saved) if saved else DEFAULT_CAMERA_PROFILE

def project_world(points, profile=DEFAULT_CAMERA_PROFILE):
    q = np.asarray(profile.quaternion_wxyz)
    rotation = Rotation.from_quat(np.roll(q, -1)).as_matrix()
    local = (np.asarray(points) - profile.position) @ rotation
    depth = -local[:, 2]
    (width, height) = profile.resolution
    pixels = np.column_stack((width / 2 + width * profile.focal_length_mm / profile.horizontal_aperture_mm * local[:, 0] / depth, height / 2 - height * profile.focal_length_mm / profile.vertical_aperture_mm * local[:, 1] / depth))
    return (pixels, depth)

def pixel_to_plane(pixels, z, profile=DEFAULT_CAMERA_PROFILE):
    pixels = np.atleast_2d(pixels)
    (width, height) = profile.resolution
    rays = np.column_stack(((pixels[:, 0] - width / 2) * profile.horizontal_aperture_mm / width / profile.focal_length_mm, -(pixels[:, 1] - height / 2) * profile.vertical_aperture_mm / height / profile.focal_length_mm, -np.ones(len(pixels))))
    rotation = Rotation.from_quat(np.roll(profile.quaternion_wxyz, -1)).as_matrix()
    rays = rays @ rotation.T
    distances = (z - profile.position[2]) / rays[:, 2]
    if np.any(distances <= 0):
        raise ValueError('Camera ray does not reach the support plane')
    return np.asarray(profile.position) + rays * distances[:, None]

def world_vertices(obj, root):
    from hard_split_policy import _vertices
    from pathlib import Path
    path = (Path(root) / obj['asset_path']).resolve()
    vertices = _vertices(str(path), path.stat().st_mtime_ns)
    rotation = Rotation.from_quat(np.roll(obj['quaternion_wxyz'], -1)).as_matrix()
    return vertices * obj['scale_xyz'] @ rotation.T + obj['position_m']

def object_view(obj, root, margin=MARGIN_PX, profile=DEFAULT_CAMERA_PROFILE):
    (pixels, depth) = project_world(world_vertices(obj, root), profile)
    (low, high) = (pixels.min(0), pixels.max(0))
    (width, height) = profile.resolution
    passed = bool(np.all(depth > profile.clipping_range_m[0]) and np.all(low >= margin) and np.all(high <= [width - margin, height - margin]))
    return dict(instance_id=obj['instance_id'], passed=passed, pixel_bounds_xyxy=np.r_[low, high].tolist(), minimum_depth_m=float(depth.min()))

def framed_motion_offset(vertices, poses, profile, max_shift_m=0.08, *, destination_margin_px=32.0, minimum_margin_px=2.0):
    """Fit a free carrying path by translating its goal, never the camera.

    Poses contain (root position, rotation, fraction of goal translation).
    Perspective frustum constraints are linear in the XY goal translation.
    Grow the buffer from the live 2 px gate to 32 px at the destination,
    leaving room for measured contact pivot and motor tracking error.
    """
    from scipy.optimize import Bounds, LinearConstraint, minimize
    if not minimum_margin_px <= destination_margin_px <= min(profile.resolution) / 2:
        raise ValueError('Destination margin must preserve the live 2 px gate')
    camera_r = Rotation.from_quat(np.roll(profile.quaternion_wxyz, -1)).as_matrix()
    (width, height) = profile.resolution
    fx = width * profile.focal_length_mm / profile.horizontal_aperture_mm
    fy = height * profile.focal_length_mm / profile.vertical_aperture_mm
    (rows, offsets) = ([], [])
    for (position, orientation, fraction) in poses:
        if fraction <= 0:
            continue
        local = (vertices @ orientation.T + position - profile.position) @ camera_r
        depth = -local[:, 2]
        margin = minimum_margin_px + (destination_margin_px - minimum_margin_px) * fraction
        delta = fraction * camera_r[:2].T
        dd = -delta[2]
        for (row, values) in ((fx * delta[0] + (width / 2 - margin) * dd, fx * local[:, 0] + (width / 2 - margin) * depth), (-fx * delta[0] + (width / 2 - margin) * dd, -fx * local[:, 0] + (width / 2 - margin) * depth), (-fy * delta[1] + (height / 2 - margin) * dd, -fy * local[:, 1] + (height / 2 - margin) * depth), (fy * delta[1] + (height / 2 - margin) * dd, fy * local[:, 1] + (height / 2 - margin) * depth), (dd, depth - profile.clipping_range_m[0])):
            rows.append(np.broadcast_to(row, (len(values), 2)))
            offsets.append(values)
    if not rows:
        return np.zeros(3)
    (a, b) = (np.vstack(rows), np.concatenate(offsets))
    if np.min(b) >= 0:
        return np.zeros(3)
    result = minimize(lambda x: float(x @ x), np.zeros(2), jac=lambda x: 2 * x, constraints=LinearConstraint(a, -b, np.inf), bounds=Bounds([-max_shift_m] * 2, [max_shift_m] * 2), method='SLSQP', options=dict(ftol=1e-12, maxiter=80))
    if not result.success or np.min(a @ result.x + b) < -1e-07:
        raise RuntimeError('No bounded free carrying target inside the recording camera')
    return np.r_[result.x, 0.0]

def frame_carry_targets(vertices, profile, p, r, ep, er, targets):
    """Frame the same free-space feature path in preflight and execution.

    Keep the entire cup at least 2 pixels inside the view, rather than using
    a -16 px box margin that could violate the existing 90% visibility gate.
    Mandatory peg alignment/threading goals are never passed to this helper.
    """
    from scipy.spatial.transform import Slerp
    (rel_p, rel_r) = (er.T @ (p - ep), er.T @ r)
    (previous_p, previous_r) = (p, r)
    poses = []
    for (stage, (tool_p, tool_r)) in enumerate(targets):
        (root_p, root_r) = (tool_p + tool_r @ rel_p, tool_r @ rel_r)
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix([previous_r, root_r]))
        for u in np.linspace(0.1, 1.0, 10):
            poses.append((previous_p + u * (root_p - previous_p), slerp(u).as_matrix(), (stage + u) / len(targets)))
        (previous_p, previous_r) = (root_p, root_r)
    offset = framed_motion_offset(vertices, poses, profile, destination_margin_px=12.0, minimum_margin_px=2.0)
    return ([(tool_p + (i + 1) / len(targets) * offset, tool_r) for (i, (tool_p, tool_r)) in enumerate(targets)], offset)

def validate_view(data, root, margin=MARGIN_PX):
    profile = camera_for_layout(data)
    objects = [object_view(obj, root, margin, profile) for obj in data['objects']]
    return dict(version='t02_main_camera_full_mesh_v1', passed=all((o['passed'] for o in objects)), camera_profile=asdict(profile), margin_px=margin, geometry='all visible mesh convex-hull vertices; not object origins', occlusion_checked=False, objects=objects)

def validate_live_view(stage, paths, margin=MARGIN_PX, profile=DEFAULT_CAMERA_PROFILE):
    from pxr import Usd, UsdGeom
    cache = UsdGeom.XformCache()
    results = []
    (width, height) = profile.resolution
    for (name, path) in paths.items():
        root = stage.GetPrimAtPath(path)
        points = []
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh) or 'collision' in str(prim.GetPath()).lower():
                continue
            if UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
                continue
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
            if not len(vertices):
                continue
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            points.append((np.c_[vertices, np.ones(len(vertices))] @ matrix)[:, :3])
        if not points:
            raise ValueError('Missing live visible mesh: ' + name)
        (pixels, depth) = project_world(np.concatenate(points), profile)
        (low, high) = (pixels.min(0), pixels.max(0))
        results.append(dict(instance_id=name, pixel_bounds_xyxy=np.r_[low, high].tolist(), passed=bool(np.all(depth > profile.clipping_range_m[0]) and np.all(low >= margin) and np.all(high <= [width - margin, height - margin]))))
    return dict(version='t02_live_main_camera_mesh_v1', passed=all((x['passed'] for x in results)), margin_px=margin, objects=results, occlusion_checked=False)

def align_reference_view(data, reference, root):
    """Preserve reference image positions through one common image-space mapping.

    Keep complete physical meshes, scales and Z/yaw; only their table XY changes.
    The same affine map is applied to every reference pixel, with letterboxing
    for aspect ratio and a common framing adjustment for the complete meshes.
    """
    from copy import deepcopy
    from hard_split_policy import _transform_goal
    camera = reference['camera']
    calibration = camera['intrinsics']
    inverse = np.linalg.inv(camera['camera_to_sim_world'])
    originals = {o['instance_id']: o for o in reference['objects']}
    reference_pixels = []
    before = deepcopy(data['objects'])
    for obj in before:
        source = originals[obj['instance_id']]
        local = inverse @ np.r_[source['position_m'], 1.0]
        reference_pixels.append([calibration['fx'] * local[0] / local[2] + calibration['ppx'], calibration['fy'] * local[1] / local[2] + calibration['ppy']])
    reference_pixels = np.asarray(reference_pixels)
    (width, height) = DEFAULT_CAMERA_PROFILE.resolution
    fit = min((width - 2 * MARGIN_PX) / calibration['width'], (height - 2 * MARGIN_PX) / calibration['height'])
    offsets = reference_pixels - [calibration['width'] / 2, calibration['height'] / 2]
    center = np.array([width / 2, height / 2], float)
    for step in range(100):
        scale = fit * 0.99 ** step
        targets = offsets * scale + center
        for (obj, old, pixel) in zip(data['objects'], before, targets):
            obj['position_m'] = pixel_to_plane(pixel, old['position_m'][2])[0].tolist()
        report = validate_view(data, root)
        if report['passed']:
            for (old, obj) in zip(before, data['objects']):
                if obj['role'] != 'distractor':
                    _transform_goal(data, old, obj)
            data['reference_image_mapping'] = dict(version='t02_reference_to_main_camera_v1', source_resolution=[calibration['width'], calibration['height']], target_resolution=[width, height], scale=float(scale), source_center_px=[calibration['width'] / 2, calibration['height'] / 2], target_center_px=center.tolist(), preserve_image_position_relations=True, preserve_mesh_scale_z_yaw=True, reference_world_poses_unchanged=False, source_pixels_by_instance={o['instance_id']: p.tolist() for (o, p) in zip(before, reference_pixels)})
            data['main_camera_validation'] = report
            return
        boxes = np.array([o['pixel_bounds_xyxy'] for o in report['objects']])
        (low, high) = (boxes[:, :2].min(0), boxes[:, 2:].max(0))
        center += 0.5 * (np.maximum(MARGIN_PX - low, 0) - np.maximum(high - [width - MARGIN_PX, height - MARGIN_PX], 0))
    raise ValueError('Cannot frame complete reference meshes: ' + data['session'])
HARD_MUG_EDGE_ALLOWANCE_PX = 16.0

def mug_motion_view(vertices, position, orientation, geometry, profile):
    """Permit minor cup-edge cropping while keeping the handle aperture in frame."""
    (position, orientation) = (np.asarray(position), np.asarray(orientation))
    (pixels, depth) = project_world(np.asarray(vertices) @ orientation.T + position, profile)
    (low, high) = (pixels.min(0), pixels.max(0))
    size = np.asarray(profile.resolution, float)
    bounds = np.asarray(geometry['hole_section_bounds_xz_m'])
    center = np.asarray(geometry['hole_center_local_m'])
    aperture = np.array([[x, center[1], z] for x in (bounds[0], bounds[2]) for z in (bounds[1], bounds[3])])
    (hp, hd) = project_world(aperture @ orientation.T + position, profile)
    overflow = np.maximum(np.maximum(-low, high - size), 0.0)
    visible = np.maximum(0.0, np.minimum(high, size) - np.maximum(low, 0.0))
    fraction = float(np.prod(visible) / max(float(np.prod(high - low)), 1e-12))
    handle_visible = bool(np.all(hp >= 2.0) and np.all(hp <= size - 2.0) and np.all(hd > profile.clipping_range_m[0]))
    passed = bool(np.all(depth > profile.clipping_range_m[0]) and np.max(overflow) <= HARD_MUG_EDGE_ALLOWANCE_PX and (fraction >= 0.9) and handle_visible)
    return dict(passed=passed, pixel_bounds_xyxy=np.r_[low, high].tolist(), overflow_px=overflow.tolist(), projected_bbox_visible_fraction=fraction, handle_aperture_in_frame=handle_visible, edge_allowance_px=HARD_MUG_EDGE_ALLOWANCE_PX, policy='hard_minor_edge_crop_v1')
