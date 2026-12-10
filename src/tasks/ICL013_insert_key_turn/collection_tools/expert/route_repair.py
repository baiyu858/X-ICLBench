"""Task-local visible transit routes and bounded measured-state replanning."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
from itertools import product
import time
import numpy as np
from scipy.spatial.transform import Rotation

def projected_path_rectangles(world, camera, padding=0.002):
    """Project conservative world AABBs exactly as the runtime view guard does."""
    world = np.asarray(world, float)
    if world.ndim == 2:
        world = world[None]
    (low, high) = (world.min(1) - padding, world.max(1) + padding)
    corners = np.asarray(list(product((0, 1), repeat=3)))
    points = np.where(corners[None], high[:, None], low[:, None])
    local = (points - np.asarray(camera.position)) @ Rotation.from_quat(np.roll(camera.quaternion_wxyz, -1)).as_matrix()
    depth = -local[:, :, 2]
    if not np.isfinite(local).all() or np.any(depth <= camera.clipping_range_m[0]) or np.any(depth >= camera.clipping_range_m[1]):
        raise RuntimeError('Planned payload crosses main camera clipping planes')
    u = 0.5 + local[:, :, 0] / depth * camera.focal_length_mm / camera.horizontal_aperture_mm
    v = 0.5 - local[:, :, 1] / depth * camera.focal_length_mm / camera.vertical_aperture_mm
    return np.column_stack((u.min(1), v.min(1), u.max(1), v.max(1)))

def require_visible_path(env, world, label, phase):
    guard = getattr(env, 'hard_guard', None)
    if guard is None:
        return
    rectangles = projected_path_rectangles(world, guard.camera)
    bad = np.any(rectangles[:, :2] < 0.025, axis=1) | np.any(rectangles[:, 2:] > 0.975, axis=1)
    if np.any(bad):
        knot = int(np.flatnonzero(bad)[0])
        raise RuntimeError(f'{phase}: planned {label} leaves main camera at knot{knot}: {rectangles[knot].tolist()}')

def require_visible_pose(env, position, rotation, label, phase):
    if getattr(env, 'hard_guard', None) is None:
        return
    if label == 'key':
        points = np.asarray(env.key_bbox)
    else:
        from .planning_geometry import slot_collision_points
        points = slot_collision_points(env)
    require_visible_path(env, points @ np.asarray(rotation).T + position, label, phase)

def require_clutter_clear_path(env, world, label, phase, padding=0.003):
    """Use the same rendered AABB rule as Hard acceptance before motion."""
    guard = getattr(env, 'hard_guard', None)
    if guard is None:
        return
    world = np.asarray(world, float)
    (low, high) = (world.min(1) - padding, world.max(1) + padding)
    for (name, (a, b)) in getattr(guard, 'obstacles', []):
        hit = np.all(np.minimum(high, b) - np.maximum(low, a) > 0, axis=1)
        if np.any(hit):
            raise RuntimeError(f'{phase}: rendered {label} enters clutter {name} at knot{int(np.flatnonzero(hit)[0])}')

def hard_clutter_cuboids(env, base, capacity=16):
    """Reserve native world slots before Hard visuals are spawned.

    Hard distractors are visual USD prims outside SceneManager's object list,
    but acceptance forbids the robot entering their rendered world boxes.
    """
    guard = getattr(env, 'hard_guard', None)
    obstacles = getattr(guard, 'obstacles', [])
    if len(obstacles) > capacity:
        raise RuntimeError('Hard clutter exceeds reserved native planner capacity')
    from core.common.curobo_planning import quaternion
    orientation = quaternion(base[:3, :3].T)
    model = {}
    for index in range(capacity):
        if index < len(obstacles):
            (_, (low, high)) = obstacles[index]
            center = base[:3, :3].T @ ((np.asarray(low) + high) / 2 - base[:3, 3])
            dimensions = np.maximum(np.asarray(high) - low, 0.0001) + 0.006
        else:
            center = np.array([100.0 + index, 100.0, 100.0])
            dimensions = np.full(3, 0.001)
        model[f't13_hard_clutter_{index}'] = dict(dims=dimensions.tolist(), pose=center.tolist() + orientation)
    return model

def require_robot_clutter_clear(backend, index, frames, phase):
    guard = getattr(backend.env, 'hard_guard', None)
    if guard is None or not getattr(guard, 'geometry', None):
        return
    cache = getattr(backend, '_rendered_link_points', {})
    if index not in cache:
        from pxr import UsdGeom
        from core.common.native_x5 import robot_root
        root = robot_root(backend.env.manager.robot_key[index], guard.stage)
        actual = backend.frames[index](backend.env.arms[index].robot.get_joint_positions())
        transforms = UsdGeom.XformCache()
        local = {}
        for (path, pieces) in guard.geometry.items():
            if not path.startswith(root + '/'):
                continue
            link = path[len(root) + 1:]
            if link not in actual:
                continue
            world = np.concatenate([(corners @ np.asarray(transforms.GetLocalToWorldTransform(prim)))[:, :3] for (prim, corners) in pieces])
            frame = actual[link]
            local[link] = (world - frame[:3, 3]) @ frame[:3, :3]
        cache[index] = local
        backend._rendered_link_points = cache
    for (link, points) in cache[index].items():
        frame = frames[link]
        world = np.einsum('vj,nij->nvi', points, frame[:, :3, :3]) + frame[:, None, :3, 3]
        require_clutter_clear_path(backend.env, world, link, phase)

def screen_presentation(env, point, rotation):
    """Reject out-of-view prealignment/turn goals before any native solve."""
    if getattr(env, 'hard_guard', None) is None:
        return
    from .geometry import padlock_insertion_goal
    quaternion = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
    require_visible_pose(env, point, rotation, 'slot', 'presentation')
    (inserted, key_r) = padlock_insertion_goal(point, quaternion, env.key_bbox)
    require_visible_pose(env, inserted + key_r[:, 2] * 0.08, key_r, 'key', 'prealignment')
    for degrees in (0, 15, 30, 45, 60, 65, 75, 85):
        turned = key_r @ Rotation.from_euler('z', -degrees, degrees=True).as_matrix()
        require_visible_pose(env, inserted, turned, 'key', 'turn_presentation')

def lift_goal(env, arm, label, position, rotation, height):
    """Lift edge objects diagonally inward instead of out of the head view."""
    goal = np.asarray(position, float) + np.array([0.0, 0.0, height])
    try:
        require_visible_pose(env, goal, rotation, label, 'lift_goal')
        return goal
    except RuntimeError as original:
        anchor = np.array([0.4 * arm.kine.base[0, 3], -0.22])
        for distance in (0.04, 0.08, 0.12, 0.16, 0.2):
            direction = anchor - np.asarray(position)[:2]
            length = float(np.linalg.norm(direction))
            point = goal.copy()
            point[:2] += direction * min(1.0, distance / max(length, 1e-09))
            try:
                require_visible_pose(env, point, rotation, label, 'inward_lift_goal')
                return point
            except RuntimeError:
                continue
        raise original

def transit_waypoints(env, index, current, position, orientation, phase):
    """Two short native-planned alternatives around a blocked direct transit."""
    if not phase.startswith(('approach_', 'cooperative_', 'stage_', 'clear_table_', 'lift_key')):
        return []
    arm = env.arms[index]
    frame = arm.kine.fk(current)
    (start, start_r) = (frame[:3, 3], frame[:3, :3])
    height = max(float(start[2]), float(position[2]), env.table_top_z + 0.16)
    height = min(height + 0.035, env.table_top_z + 0.42)
    raised = start.copy()
    raised[2] = height
    own = (start + np.asarray(position)) / 2
    own[:2] = 0.65 * own[:2] + 0.35 * arm.kine.base[:2, 3]
    own[2] = height
    return [[(raised, start_r), (np.asarray(position), orientation)], [(own, orientation), (np.asarray(position), orientation)]]

@contextmanager
def measured_search_budget(env):
    """Bound post-grasp search too; the physical/video budget remains separate."""
    if not hasattr(env, 'check_planning_budget'):
        yield
        return
    names = ('planning_deadline', 'planning_global_deadline', 'planning_budget_scope', 'planning_stage')
    previous = {name: getattr(env, name, None) for name in names}
    seconds = min(150.0, float(getattr(env.args, 'preflight_timeout', 300.0)) * 0.5)
    deadline = time.monotonic() + seconds
    env.planning_deadline = env.planning_global_deadline = deadline
    env.planning_budget_scope = 'measured_cooperative'
    env.planning_stage = 'measured_cooperative_planning'
    env.result['measured_search_budget_s'] = seconds
    try:
        yield
    finally:
        for (name, value) in previous.items():
            setattr(env, name, value)
