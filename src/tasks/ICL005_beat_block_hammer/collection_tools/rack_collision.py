"""Conservative tool/held-hammer checks against each physical rack part."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from functools import lru_cache
from pathlib import Path
import numpy as np

def obb_separation(center, axes, half, box_center, box_half):
    """Maximum signed SAT gap; negative means overlapping convex boxes."""
    directions = [*np.eye(3), *axes.T]
    directions += [np.cross(a, b) for a in np.eye(3) for b in axes.T]
    directions = np.array([d / np.linalg.norm(d) for d in directions if np.linalg.norm(d) > 1e-08])
    radii = np.abs(directions @ axes) @ half + np.abs(directions) @ box_half
    return float(np.max(np.abs(directions @ (center - box_center)) - radii))

@lru_cache(maxsize=1)
def hammer_slabs():
    """Union of thin conservative mesh envelopes; preserve the narrow handle."""
    from .manipulation_geometry import hammer_collision_vertices
    hammer_collision_vertices()
    from .t05_assets import HAMMER_VARIANT_DIR
    return np.load(HAMMER_VARIANT_DIR / 'collision_slabs.npy')

@lru_cache(maxsize=1)
def hammer_triangles():
    from .t05_assets import HAMMER_VARIANT_DIR
    mesh = np.load(HAMMER_VARIANT_DIR / 'collision_mesh.npz')
    triangles = mesh['vertices'][mesh['triangles']]
    return (triangles, triangles.min(1), triangles.max(1))

def mesh_box_intersection(hp, hr, center, half):
    """Triangle/box SAT after a conservative local-coordinate broad phase."""
    from itertools import product
    (triangles, low, high) = hammer_triangles()
    corners = np.array(list(product((-1.0, 1.0), repeat=3))) * half + center
    local = (corners - hp) @ hr
    mask = np.all(high >= local.min(0), axis=1) & np.all(low <= local.max(0), axis=1)
    t = triangles[mask] @ hr.T + hp - center
    if not len(t):
        return False
    edges = np.roll(t, -1, axis=1) - t
    normal = np.cross(edges[:, 0], edges[:, 1])
    axes = np.concatenate([np.broadcast_to(np.eye(3), (len(t), 3, 3)), normal[:, None, :], np.cross(edges[:, :, None, :], np.eye(3)[None, None, :, :]).reshape(-1, 9, 3)], axis=1)
    projection = np.einsum('nvc,nac->nva', t, axes)
    radius = np.abs(axes) @ half
    separated = (projection.min(1) > radius + 1e-10) | (projection.max(1) < -radius - 1e-10)
    return bool(np.any(~np.any(separated, axis=1)))

def validate_rack_pose(layout, ep, er, tool, relative, phase):
    if 'rack' not in layout:
        return
    from .manipulation_geometry import rotation_z
    rack = layout['rack']
    origin = np.array(rack['origin_m'])
    rotation = rotation_z(rack['yaw_deg'])
    local_tool = (tool @ er.T + ep - origin) @ rotation
    tool_center = (local_tool.min(0) + local_tool.max(0)) / 2
    tool_half = (local_tool.max(0) - local_tool.min(0)) / 2
    for part in rack['parts']:
        (center, half) = (np.array(part['center']), np.array(part['size']) / 2)
        if obb_separation(tool_center, np.eye(3), tool_half, center, half) < 0.001:
            raise RuntimeError(f"{phase}: tool/rack {part['name']} clearance failed")
    if relative is None:
        return
    (rp, rr) = relative
    (hp, hr) = (ep + er @ rp, er @ rr)
    axes = rotation.T @ hr
    if 'settled_rotation_matrix' in rack:
        from scipy.spatial.transform import Rotation
        expected = np.asarray(rack['settled_rotation_matrix'])
        extraction_angle = Rotation.from_matrix(expected.T @ hr).magnitude()
    elif 'orientation_wxyz' in layout.get('hammer', {}):
        from scipy.spatial.transform import Rotation
        expected = Rotation.from_quat(np.roll(layout['hammer']['orientation_wxyz'], -1)).as_matrix()
        extraction_angle = Rotation.from_matrix(expected.T @ hr).magnitude()
    else:
        extraction_angle = np.arccos(np.clip(hr[:, 1] @ [0.0, 0.0, 1.0], -1.0, 1.0))
    extracting = phase == 'lift_hammer' and extraction_angle < np.deg2rad(10.0)
    tolerance = -0.002 if extracting else 0.0005
    slabs = np.array(hammer_slabs())
    centers = (slabs[:, 0] @ hr.T + hp - origin) @ rotation
    directions = [*np.eye(3), *axes.T]
    directions += [np.cross(a, b) for a in np.eye(3) for b in axes.T]
    directions = np.array([d / np.linalg.norm(d) for d in directions if np.linalg.norm(d) > 1e-08])
    box_centers = np.array([part['center'] for part in rack['parts']])
    box_halves = np.array([part['size'] for part in rack['parts']]) / 2
    distance = np.abs((centers[:, None, :] - box_centers[None, :, :]) @ directions.T)
    radius = slabs[:, 1] @ np.abs(directions @ axes).T
    box_radius = box_halves @ np.abs(directions).T
    gaps = np.max(distance - radius[:, None, :] - box_radius[None, :, :], axis=2)
    for part_index in np.flatnonzero(np.any(gaps < tolerance, axis=0)):
        center = box_centers[part_index]
        half = box_halves[part_index] + tolerance
        if mesh_box_intersection((hp - origin) @ rotation, axes, center, half):
            raise RuntimeError(f"{phase}: held hammer/rack {rack['parts'][part_index]['name']} clearance failed")
