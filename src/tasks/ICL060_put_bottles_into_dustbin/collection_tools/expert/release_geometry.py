"""Object-space release geometry; no simulator state changes or relaxed checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation
HALF_SIZE = np.array([0.035, 0.035, 0.11])
RELEASE_INSET_M = 0.006
FIRST_LANDING_RESERVE_M = 0.004

def upright_rotation(object_r, tool_r):
    axis = np.asarray(object_r)[:, 2]
    up = np.array([0.0, 0.0, 1.0])
    cross = np.cross(axis, up)
    sine = np.linalg.norm(cross)
    angle = float(np.arccos(np.clip(axis @ up, -1.0, 1.0)))
    turn = Rotation.from_rotvec(cross / sine * angle).as_matrix() if sine > 1e-08 else np.eye(3) if axis @ up > 0 else Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_matrix()
    return (turn @ object_r, turn @ tool_r)

def cylinder_half_extents(rotation, bin_rotation, half_size):
    axis = np.asarray(bin_rotation).T @ np.asarray(rotation)[:, 2]
    radius = float(max(np.asarray(half_size)[:2]))
    height = float(half_size[2])
    return radius * np.sqrt(np.maximum(0.0, 1.0 - axis ** 2)) + height * np.abs(axis)

def planning_footprint(rotation, bin_rotation, half_size):
    """Conservative circle around a near-upright projected cylinder."""
    axis = np.asarray(bin_rotation).T @ np.asarray(rotation)[:, 2]
    half = cylinder_half_extents(rotation, bin_rotation, half_size)
    circular = abs(float(axis[2])) > 0.95
    if circular:
        radius = float(max(np.asarray(half_size)[:2]))
        half[:2] = radius + float(half_size[2]) * float(np.linalg.norm(axis[:2]))
    return (half, circular)

def reserved_next_bottle_half(half_size, tilt_degrees=3.0):
    """Reserve for the nominal checked wrist-margin roll, before first release."""
    half = np.asarray(half_size, float).copy()
    half[:2] = max(half[:2]) + half[2] * np.sin(np.radians(tilt_degrees))
    return half

def reserves_next_bottle(local, half, circular, future, scale, inset=RELEASE_INSET_M, *, inner_half_xy=None):
    """Check a proposed first center with bounded landing-envelope growth."""
    guarded_half = np.asarray(half, float).copy()
    guarded_half[:2] += FIRST_LANDING_RESERVE_M
    try:
        interior_targets(future, scale, [(local, guarded_half, circular)], inset=inset, circular=True, inner_half_xy=inner_half_xy)
    except RuntimeError:
        return False
    return True

def select_deposit_orientation(object_r, tool_r, bin_rotation, bin_scale, half_size, occupied=(), inset=RELEASE_INSET_M, *, inner_half_xy=None):
    """Choose a measured-payload pose using the same clearance as its targets."""
    object_r = np.asarray(object_r)
    tool_r = np.asarray(tool_r)
    bin_rotation = np.asarray(bin_rotation)
    axis = bin_rotation.T @ object_r[:, 2]
    yaw = float(np.arctan2(axis[1], axis[0]))
    turns = sorted({float((a - yaw + np.pi) % (2 * np.pi) - np.pi) for a in np.radians([45.0, 135.0, 225.0, 315.0])}, key=abs)
    candidates = [('retain', np.eye(3))] + [('planar', Rotation.from_rotvec(bin_rotation[:, 2] * a).as_matrix()) for a in turns]
    up = bin_rotation[:, 2]
    source = object_r[:, 2]
    cross = np.cross(source, up)
    sine = np.linalg.norm(cross)
    angle = float(np.arccos(np.clip(source @ up, -1.0, 1.0)))
    upright = Rotation.from_rotvec(cross / sine * angle).as_matrix() if sine > 1e-08 else np.eye(3) if source @ up > 0 else Rotation.from_rotvec(bin_rotation[:, 0] * np.pi).as_matrix()
    candidates.append(('upright', upright))
    for (mode, turn) in candidates:
        desired = turn @ object_r
        (half, circular) = planning_footprint(desired, bin_rotation, half_size)
        try:
            interior_targets(half, bin_scale, occupied, inset=inset, circular=circular, reserve_half=reserved_next_bottle_half(half_size) if circular else None, inner_half_xy=inner_half_xy)
        except RuntimeError:
            continue
        return (desired, turn @ tool_r, dict(mode=mode, inset_m=inset, half_extents_m=half.tolist(), measured_payload_half_size_m=np.asarray(half_size).tolist()))
    raise RuntimeError('release geometry: no orientation has safe measured-payload targets')

def opening_geometry(position, rotation, bin_center, bin_rotation, bin_scale, half_size=HALF_SIZE, *, cylindrical=False):
    local = bin_rotation.T @ (np.asarray(position) - bin_center)
    half = cylinder_half_extents(rotation, bin_rotation, half_size) if cylindrical else np.abs(bin_rotation.T @ rotation) @ np.asarray(half_size)
    inner = 0.105 * np.asarray(bin_scale)[:2]
    return (local, half, inner - (np.abs(local[:2]) + half[:2]))

def interior_targets(half, scale, occupied, inset=RELEASE_INSET_M, *, circular=False, reserve_half=None, inner_half_xy=None):
    half = np.asarray(half)
    inner = 0.105 * np.asarray(scale)[:2] if inner_half_xy is None else np.asarray(inner_half_xy, float)
    available = inner - half[:2] - inset
    if np.any(available < 0.0):
        raise RuntimeError('release geometry: upright/alternate grasp required; footprint has no inset clearance')
    candidates = []
    for x in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for y in (-1.0, -0.5, 0.0, 0.5, 1.0):
            xy = available * np.array([x, y])
            gaps = []
            distances = []
            for occupied_item in occupied:
                (center, other_half) = occupied_item[:2]
                other_circular = bool(occupied_item[2]) if len(occupied_item) > 2 else False
                distances.append(float(np.linalg.norm(xy - np.asarray(center)[:2])))
                excess = np.abs(xy - np.asarray(center)[:2]) - (half[:2] + np.asarray(other_half)[:2])
                if circular and other_circular:
                    gaps.append(float(np.linalg.norm(xy - np.asarray(center)[:2])) - half[0] - other_half[0])
                else:
                    gaps.append(float(np.linalg.norm(np.maximum(excess, 0.0))) if np.any(excess > 0.0) else float(np.max(excess)))
            if gaps and min(gaps) < 0.006:
                continue
            margin = float(np.min(inner - half[:2] - np.abs(xy)))
            if not gaps and reserve_half is not None:
                future = np.asarray(reserve_half)[:2]
                future_available = inner - future - inset
                if np.any(future_available < 0.0):
                    continue
                reserve_gap = -float('inf')
                for sx in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    for sy in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        delta = future_available * np.array([sx, sy]) - xy
                        excess = np.abs(delta) - (half[:2] + future)
                        gap = float(np.linalg.norm(delta)) - half[0] - future[0] if circular else float(np.linalg.norm(np.maximum(excess, 0.0))) if np.any(excess > 0.0) else float(np.max(excess))
                        reserve_gap = max(reserve_gap, gap)
                if reserve_gap < inset + FIRST_LANDING_RESERVE_M:
                    continue
            if gaps:
                score = (min(distances), min(gaps), margin)
            elif reserve_half is not None:
                score = (margin, reserve_gap, -float(np.linalg.norm(xy)), -float(xy[1]))
            else:
                score = (-float(np.linalg.norm(xy - np.array([0.0, -available[1]]))), 0.0, 0.0)
            candidates.append((score, xy))
    if not candidates:
        raise RuntimeError('release geometry: no separated interior target for second bottle')
    candidates.sort(key=lambda row: row[0], reverse=True)
    return [xy for (_, xy) in candidates]
