"""Deterministic cube grasp candidates for the policy-free P00 expert.

This module does not execute simulation and does not depend on Isaac Sim.  It
generates object-relative top grasps, ranks them with simple geometry, and uses
RoboDojo's existing IK interface to reject unreachable candidates.  cuRobo is
still responsible for the collision-aware path to the selected pre-grasp.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import dataclass, replace
import math
from typing import Any, Iterable, Sequence
DEFAULT_JAW_YAWS_DEG = (90.0, 0.0, 75.0, 105.0, 15.0, 165.0, 60.0, 120.0, 30.0, 150.0)

@dataclass(frozen=True)
class CubeGraspCandidate:
    """One top-down parallel-jaw grasp expressed at the link6 endpoint."""
    candidate_id: str
    jaw_yaw_rad: float
    orientation_wxyz: tuple[float, float, float, float]
    projected_target_width_m: float
    nearest_neighbor_distance_m: float | None
    neighbor_alignment: float
    geometric_score_m: float
    pregrasp_xyz: tuple[float, float, float]
    grasp_xyz: tuple[float, float, float]
    lift_xyz: tuple[float, float, float]
    ik_status: tuple[tuple[str, str], ...] = ()
    reachable: bool = False

def rotate_wxyz(vector: Sequence[float], quaternion: Sequence[float]) -> list[float]:
    """Rotate a 3D vector by a normalized wxyz quaternion."""
    if len(vector) != 3 or len(quaternion) != 4:
        raise ValueError('rotate_wxyz expects a 3D vector and a wxyz quaternion')
    (qw, qx, qy, qz) = (float(value) for value in quaternion)
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 0.0:
        raise ValueError('quaternion must be non-zero')
    (qw, qx, qy, qz) = (value / norm for value in (qw, qx, qy, qz))
    (vx, vy, vz) = (float(value) for value in vector)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)]

def _matrix_to_wxyz(matrix: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Convert a proper 3x3 rotation matrix to a normalized wxyz quaternion."""
    if len(matrix) != 3 or any((len(row) != 3 for row in matrix)):
        raise ValueError('rotation matrix must be 3x3')
    (m00, m01, m02) = (float(value) for value in matrix[0])
    (m10, m11, m12) = (float(value) for value in matrix[1])
    (m20, m21, m22) = (float(value) for value in matrix[2])
    trace = m00 + m11 + m22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (m21 - m12) / scale
        qy = (m02 - m20) / scale
        qz = (m10 - m01) / scale
    elif m00 > m11 and m00 > m22:
        scale = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / scale
        qx = 0.25 * scale
        qy = (m01 + m10) / scale
        qz = (m02 + m20) / scale
    elif m11 > m22:
        scale = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / scale
        qx = (m01 + m10) / scale
        qy = 0.25 * scale
        qz = (m12 + m21) / scale
    else:
        scale = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / scale
        qx = (m02 + m20) / scale
        qy = (m12 + m21) / scale
        qz = 0.25 * scale
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    quaternion = tuple((value / norm for value in (qw, qx, qy, qz)))
    if quaternion[0] < 0.0:
        quaternion = tuple((-value for value in quaternion))
    return quaternion

def top_down_orientation_wxyz(jaw_yaw_rad: float) -> tuple[float, float, float, float]:
    """Return an orientation with link6 +X down and +Y along the jaw axis."""
    cosine = math.cos(float(jaw_yaw_rad))
    sine = math.sin(float(jaw_yaw_rad))
    return _matrix_to_wxyz(((0.0, cosine, sine), (0.0, sine, -cosine), (-1.0, 0.0, 0.0)))

def jaw_yaw_from_orientation(quaternion: Sequence[float]) -> float:
    """Read the undirected horizontal jaw-axis yaw from a top-down pose."""
    jaw_axis = rotate_wxyz((0.0, 1.0, 0.0), quaternion)
    return math.atan2(jaw_axis[1], jaw_axis[0])

def link6_position_for_gripper_center(gripper_center_xyz: Sequence[float], orientation_wxyz: Sequence[float], gripper_center_in_link6_m: Sequence[float]) -> tuple[float, float, float]:
    """Convert a desired gripper-center point into RoboDojo's link6 target."""
    if len(gripper_center_xyz) != 3 or len(gripper_center_in_link6_m) != 3:
        raise ValueError('gripper center positions and offsets must be 3D')
    offset_world = rotate_wxyz(gripper_center_in_link6_m, orientation_wxyz)
    return tuple((float(gripper_center_xyz[index]) - offset_world[index] for index in range(3)))

def _undirected_angle(angle: float) -> float:
    result = float(angle) % math.pi
    return 0.0 if math.isclose(result, math.pi) else result

def _target_yaw(quaternion: Sequence[float]) -> float:
    object_x = rotate_wxyz((1.0, 0.0, 0.0), quaternion)
    return math.atan2(object_x[1], object_x[0])

def _projected_square_width(size_m: float, jaw_yaw: float, object_yaw: float) -> float:
    relative = jaw_yaw - object_yaw
    return float(size_m) * (abs(math.cos(relative)) + abs(math.sin(relative)))

def _neighbor_geometry(target_xy: Sequence[float], neighbor_xy: Iterable[Sequence[float]], jaw_yaw: float, target_size_m: float) -> tuple[float | None, float, float]:
    axis = (math.cos(jaw_yaw), math.sin(jaw_yaw))
    nearest_distance = None
    worst_alignment = 0.0
    penalty = 0.0
    interaction_radius = 1.5 * float(target_size_m)
    for neighbor in neighbor_xy:
        dx = float(neighbor[0]) - float(target_xy[0])
        dy = float(neighbor[1]) - float(target_xy[1])
        distance = math.hypot(dx, dy)
        if distance <= 1e-09:
            alignment = 1.0
        else:
            alignment = abs((axis[0] * dx + axis[1] * dy) / distance)
        if nearest_distance is None or distance < nearest_distance:
            nearest_distance = distance
        worst_alignment = max(worst_alignment, alignment)
        penalty = max(penalty, alignment * max(0.0, interaction_radius - distance))
    return (nearest_distance, worst_alignment, penalty)

def generate_cube_top_grasps(*, target_pose_xyz_wxyz: Sequence[float], neighbor_xy: Iterable[Sequence[float]], target_size_m: float, gripper_center_in_link6_m: Sequence[float], pregrasp_height_m: float, grasp_height_m: float, lift_height_m: float, candidate_jaw_yaws_rad: Iterable[float] | None=None, target_extents_xy_m: Sequence[float] | None=None, max_opening_m: float | None=None) -> list[CubeGraspCandidate]:
    """Generate and geometrically rank top grasps for one square block."""
    if len(target_pose_xyz_wxyz) != 7:
        raise ValueError('target_pose_xyz_wxyz must contain seven values')
    if target_size_m <= 0.0:
        raise ValueError('target_size_m must be positive')
    target = [float(value) for value in target_pose_xyz_wxyz[:3]]
    object_yaw = _target_yaw(target_pose_xyz_wxyz[3:])
    raw_yaws = [math.radians(value) for value in DEFAULT_JAW_YAWS_DEG] if candidate_jaw_yaws_rad is None else [float(value) for value in candidate_jaw_yaws_rad]
    unique_yaws = []
    for raw_yaw in raw_yaws:
        yaw = _undirected_angle(raw_yaw)
        if not any((abs(yaw - existing) < 1e-06 for existing in unique_yaws)):
            unique_yaws.append(yaw)
    neighbors = [tuple((float(value) for value in item[:2])) for item in neighbor_xy]
    candidates = []
    for yaw in unique_yaws:
        orientation = top_down_orientation_wxyz(yaw)
        projected_width = _projected_square_width(target_size_m, yaw, object_yaw)
        if target_extents_xy_m is not None:
            (dx, dy) = target_extents_xy_m
            if min(dx, dy) <= 0 or not all((math.isfinite(v) for v in (dx, dy))):
                raise ValueError('Target extents must be finite and positive')
            projected_width = abs(math.cos(yaw - object_yaw)) * dx + abs(math.sin(yaw - object_yaw)) * dy
        if max_opening_m is not None and projected_width + 0.006 > max_opening_m:
            continue
        (nearest_distance, alignment, neighbor_penalty) = _neighbor_geometry(target[:2], neighbors, yaw, target_size_m)
        center_points = {'pregrasp': [target[0], target[1], target[2] + pregrasp_height_m], 'grasp': [target[0], target[1], target[2] + grasp_height_m], 'lift': [target[0], target[1], target[2] + lift_height_m]}
        link6_points = {name: link6_position_for_gripper_center(point, orientation, gripper_center_in_link6_m) for (name, point) in center_points.items()}
        yaw_degrees = int(round(math.degrees(yaw))) % 180
        candidates.append(CubeGraspCandidate(candidate_id=f'jaw_yaw_{yaw_degrees:03d}', jaw_yaw_rad=yaw, orientation_wxyz=orientation, projected_target_width_m=projected_width, nearest_neighbor_distance_m=nearest_distance, neighbor_alignment=alignment, geometric_score_m=projected_width + neighbor_penalty, pregrasp_xyz=link6_points['pregrasp'], grasp_xyz=link6_points['grasp'], lift_xyz=link6_points['lift']))
    return sorted(candidates, key=lambda item: (item.geometric_score_m, item.candidate_id))

def screen_cube_grasps_with_ik(candidates: Sequence[CubeGraspCandidate], *, robot_manager: Any, robot: Any, env_idx: int=0) -> tuple[CubeGraspCandidate | None, list[CubeGraspCandidate]]:
    """Run RoboDojo IK for pregrasp, contact and lift, then choose the best."""
    screened = []
    selected = None
    for candidate in candidates:
        statuses = []
        for (name, xyz) in (('pregrasp', candidate.pregrasp_xyz), ('grasp', candidate.grasp_xyz), ('lift', candidate.lift_xyz)):
            pose = [*xyz, *candidate.orientation_wxyz]
            result = robot_manager.solve_ik(target_pose=pose, env_idx=int(env_idx), robot=robot)
            status = result.get('status') if isinstance(result, dict) else None
            statuses.append((name, str(status or type(result).__name__)))
        reachable = all((status == 'Success' for (_, status) in statuses))
        evaluated = replace(candidate, ik_status=tuple(statuses), reachable=reachable)
        screened.append(evaluated)
        if selected is None and reachable:
            selected = evaluated
    return (selected, screened)
__all__ = ['CubeGraspCandidate', 'DEFAULT_JAW_YAWS_DEG', 'generate_cube_top_grasps', 'jaw_yaw_from_orientation', 'link6_position_for_gripper_center', 'rotate_wxyz', 'screen_cube_grasps_with_ik', 'top_down_orientation_wxyz']
