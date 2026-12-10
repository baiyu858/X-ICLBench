"""Bounded measured-scene payload routes; every leg still needs native planning."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial.transform import Rotation

def payload_route_candidates(source, destination, start_rotation, goal_rotation, height, tower_bounds, base_xy):
    """Return endpoint proposals, never interpolated joint or execution paths.

    Preserve the nominal short transfer first. Recovery candidates add 40/80 mm
    clearance, a diagonal escape when a strictly vertical lift is infeasible,
    and routes outside the measured tower footprint. Orient only at the escape
    point, before entering the tower's footprint. Geometry remains an obstacle.
    """
    (source, destination) = (np.asarray(source, float), np.asarray(destination, float))
    (start_rotation, goal_rotation) = (np.asarray(start_rotation), np.asarray(goal_rotation))
    (low, high) = (np.asarray(tower_bounds[0], float), np.asarray(tower_bounds[1], float))
    center = (low + high) / 2
    delta_rotation = Rotation.from_matrix(goal_rotation @ start_rotation.T).as_rotvec()
    directions = []
    for vector in (source[:2] - center, np.asarray(base_xy) - source[:2]):
        if np.linalg.norm(vector) > 1e-06:
            direction = vector / np.linalg.norm(vector)
            if not any((np.dot(direction, old) > 0.98 for old in directions)):
                directions.append(direction)
    if not directions:
        directions.append(np.array([0.0, -1.0]))
    routes = []

    def add(name, z, points):
        routes.append(dict(name=name, height_m=float(z), waypoints=points))

    def waypoint(xy, z, rotation, phase):
        return (np.r_[xy, z], rotation.copy(), phase)
    add('nominal', height, [waypoint(source[:2], height, start_rotation, 'lift_clear'), waypoint(destination[:2], height, goal_rotation, 'transfer_above_tower')])
    for extra in (0.0, 0.04, 0.08):
        z = max(float(height) + extra, float(source[2]))
        lift = waypoint(source[:2], z, start_rotation, 'lift_clear')
        finish = waypoint(destination[:2], z, goal_rotation, 'transfer_above_tower')
        if extra:
            add(f'raise_{round(extra * 1000)}mm', z, [lift, finish])
        for (index, direction) in enumerate(directions):
            escape = source[:2] + direction * 0.05
            first = waypoint(escape, min(z, source[2] + 0.025), start_rotation, 'payload_escape')
            flight = waypoint(escape, z, start_rotation, 'lift_clear')
            add(f'escape_{index}_raise_{round(extra * 1000)}mm', z, [first, flight, finish])
            rotations = [waypoint(escape, z, Rotation.from_rotvec(delta_rotation * fraction).as_matrix() @ start_rotation, 'transfer_reorient') for fraction in (0.5, 1.0)]
            add(f'orient_outside_{index}_raise_{round(extra * 1000)}mm', z, [first, flight, *rotations, finish])
        for axis in (0, 1):
            for (side, edge) in [('low', low[axis]), ('high', high[axis])]:
                (entry, leave) = (source[:2].copy(), destination[:2].copy())
                entry[axis] = leave[axis] = edge
                add(f'side_{axis}_{side}_raise_{round(extra * 1000)}mm', z, [lift, waypoint(entry, z, start_rotation, 'transfer_via'), waypoint(entry, z, goal_rotation, 'transfer_reorient'), waypoint(leave, z, goal_rotation, 'transfer_via'), finish])
    return routes

def validate_combined_travel(paths):
    """Do not bypass the existing winding limit by splitting a long route."""
    if not paths:
        raise RuntimeError('Empty payload route')
    full = np.concatenate([paths[0], *(path[1:] for path in paths[1:])])
    travel = np.abs(np.diff(full, axis=0)).sum(axis=0)
    if np.max(travel) > np.pi + 0.1:
        raise RuntimeError('payload route: cumulative winding route rejected; joint travel ' + str(travel.tolist()))
    return travel
