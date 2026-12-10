"""Search physical contact/attitude/arm alternatives before declaring failure."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time
import numpy as np
from scipy.spatial.transform import Rotation
from push_t_policy import junction_contact

class RouteSearchError(RuntimeError):

    def __init__(self, attempts, reason=None):
        super().__init__(reason or 'No contact route across both arms, wrist attitudes, contact points and stroke lengths')
        self.attempts = attempts

def order_arms(contact, arms, root_positions, *, active=None, preferred=None, handoff_margin=0.03):
    """Prefer the nearer base, retaining contact within a 3 cm distance tie."""
    distances = {a.index: float(np.linalg.norm(np.asarray(contact)[:2] - np.asarray(root_positions[a.index])[:2])) for a in arms}
    return sorted(arms, key=lambda a: (preferred is not None and a is not preferred, distances[a.index] - (handoff_margin if a is active else 0.0)))

def geometric_candidates(proposal, position, rotation):
    """Keep the full stroke on both arms before trying shorter strokes."""
    if proposal.get('optimized_contact'):
        for (index, candidate) in enumerate([proposal] + proposal.get('alternatives', [])):
            yield dict(candidate, contact_variant='preferred' if index == 0 else f'alignment_{index}')
        return
    contacts = [('preferred', proposal['contact'])]
    if proposal.get('coarse'):
        local_direction = rotation[:2, :2].T @ proposal['direction'][:2]
        for offset in (-0.006, 0.006):
            local = junction_contact(local_direction, junction=np.array([-0.025, offset]))
            contacts.append((f'junction_offset_{offset:+.3f}', position + rotation @ np.r_[local, 0.0]))
    lengths = [proposal['travel']]
    for scale in (0.75, 0.5):
        length = proposal['travel'] * scale
        if length >= (0.02 if proposal.get('coarse') else 0.0015):
            lengths.append(length)
    for length in lengths:
        for (contact_name, contact) in contacts:
            yield dict(proposal, contact=np.asarray(contact).copy(), travel=length, contact_variant=contact_name)

def attitude_candidates(proposal, current_rotation):
    variants = []
    for degrees in (0.0, 180.0, 15.0, -15.0):
        rotation = proposal['rotation'] @ Rotation.from_euler('x', degrees, degrees=True).as_matrix()
        distance = Rotation.from_matrix(rotation @ current_rotation.T).magnitude()
        variants.append((distance, degrees, rotation))
    for (_, degrees, rotation) in sorted(variants, key=lambda x: (abs(x[1]) not in (0.0, 180.0), x[0])):
        yield dict(proposal, rotation=rotation, wrist_variant_deg=degrees)
    if proposal.get('allow_wrist_pitch'):
        pitches = (15.0, -15.0, 25.0, -25.0, 35.0, -35.0, 45.0, -45.0) if proposal.get('allow_deep_wrist_pitch') else (15.0, -15.0, 25.0, -25.0)
        for pitch in pitches:
            rotation = proposal['rotation'] @ Rotation.from_euler('y', pitch, degrees=True).as_matrix()
            yield dict(proposal, rotation=rotation, wrist_variant_deg=0.0, wrist_pitch_deg=pitch)

def scheduled_candidates(proposal, position, rotation, arms, arm_pose, hints=()):
    geometries = [dict(g, allow_wrist_pitch=proposal.get('allow_wrist_pitch', False), allow_deep_wrist_pitch=proposal.get('allow_deep_wrist_pitch', False)) for g in geometric_candidates(proposal, position, rotation)]
    variants = [(None, None, None, 1.0)]
    if proposal.get('optimized_contact'):
        variants += [(0.025, 0.012, 0.02, 1.0), (0.085, 0.05, 0.03, 1.0), (0.025, 0.012, 0.02, 0.5)]

    def variant(geometry, values):
        (approach, clearance, backoff, scale) = values
        geometry = dict(geometry)
        if approach is not None:
            geometry.update(approach_height_m=approach, clearance_m=clearance, backoff_m=backoff, travel=max(0.001, geometry['travel'] * scale))
        return geometry
    if not proposal.get('optimized_contact'):
        for geometry in geometries:
            for arm in arms:
                for candidate in attitude_candidates(geometry, arm_pose(arm)[1]):
                    yield (arm, candidate)
        return
    attitudes = {arm.index: arm_pose(arm)[1] for arm in arms}
    for hint in hints[:3]:
        for geometry in geometries:
            local_contact = rotation.T @ (geometry['contact'] - position)
            local_direction = rotation.T @ geometry['direction']
            if np.linalg.norm(local_contact[:2] - hint['local_contact_xy']) > 0.0001 or np.dot(local_direction[:2], hint['local_direction_xy']) < 0.999:
                continue
            for arm in arms:
                if arm.index != hint['arm']:
                    continue
                for candidate in attitude_candidates(geometry, attitudes[arm.index]):
                    if candidate['wrist_variant_deg'] == hint['wrist_variant_deg'] and ('wrist_pitch_deg' not in hint or candidate.get('wrist_pitch_deg', 0) == hint['wrist_pitch_deg']):
                        yield (arm, dict(candidate, history_hint=True))
    faces = {}
    for geometry in geometries:
        faces.setdefault(geometry.get('contact_edge'), []).append(geometry)
    if proposal.get('allow_wrist_pitch'):
        early = [(0.0, None), (-25.0, variants[1]), (25.0, None), (-45.0, variants[1]), (45.0, None), (0.0, variants[1]), (-15.0, None), (15.0, variants[1])]
        if proposal.get('allow_deep_wrist_pitch'):
            early += [(-35.0, variants[1]), (35.0, None)]
        else:
            early = [v for v in early if abs(v[0]) != 45.0]
        groups = list(faces.values())
        for sweep in range(len(early)):
            for (face_index, group) in enumerate(groups):
                (pitch, values) = early[(sweep + face_index) % len(early)]
                geometry = group[0] if values is None else variant(group[0], values)
                for arm in arms:
                    candidates = list(attitude_candidates(geometry, attitudes[arm.index]))
                    candidate = next((c for c in candidates if c.get('wrist_pitch_deg', 0.0) == pitch and c['wrist_variant_deg'] == 0.0))
                    yield (arm, candidate)
    depth_count = max(map(len, faces.values()), default=0)
    wrist_count = len(list(attitude_candidates(geometries[0], attitudes[arms[0].index]))) if geometries else 0
    for diagonal in range(depth_count + wrist_count - 1):
        for wrist_rank in range(min(wrist_count - 1, diagonal), -1, -1):
            depth = diagonal - wrist_rank
            for values in variants:
                for group in faces.values():
                    if depth >= len(group):
                        continue
                    candidate_geometry = variant(group[depth], values)
                    for arm in arms:
                        attitude_rank = ((0, 4, 1, 5, 2, 6, 3, 7) + tuple(range(8, wrist_count)))[wrist_rank] if wrist_count >= 8 else wrist_rank
                        candidate = list(attitude_candidates(candidate_geometry, attitudes[arm.index]))[attitude_rank]
                        yield (arm, candidate)

def search_routes(proposal, position, rotation, arms, *, arm_pose, make_route, plan_route, stopped=lambda : False, timeout_s=60.0, max_attempts=192, reachable=lambda arm, route: True, progress=lambda entry: None, hints=()):
    attempts = []
    planning_attempts = 0
    started = time.monotonic()
    seen = set()
    for (arm, candidate) in scheduled_candidates(proposal, position, rotation, arms, arm_pose, hints):
        if time.monotonic() - started >= timeout_s or planning_attempts >= max_attempts:
            raise RouteSearchError(attempts, 'Contact route search budget exhausted')
        if stopped():
            raise RuntimeError('Route search interrupted by stop request')
        entry = dict(arm=arm.index, travel_m=candidate['travel'], contact_variant=candidate['contact_variant'], wrist_variant_deg=candidate['wrist_variant_deg'], wrist_pitch_deg=candidate.get('wrist_pitch_deg', 0.0), approach_height_m=candidate.get('approach_height_m', 0.055), clearance_m=candidate.get('clearance_m', 0.025), contact_edge=candidate.get('contact_edge'), history_hint=candidate.get('history_hint', False))
        try:
            route = make_route(candidate, arm)
            key = (arm.index, tuple(((phase, np.asarray(point).tobytes(), np.asarray(attitude).tobytes()) for (point, attitude, phase) in route))) if isinstance(route, list) else None
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
            if not reachable(arm, route):
                raise RuntimeError('Geometric reach bound excludes wrist waypoint')
            planning_attempts += 1
            plan_route(arm, route)
        except RuntimeError as exc:
            if str(exc).startswith('Cached identical waypoint failure:'):
                planning_attempts -= 1
            attempts.append(dict(entry, passed=False, failure=str(exc), planning_attempts=planning_attempts))
            progress(dict(attempts[-1], elapsed_s=time.monotonic() - started))
        else:
            attempts.append(dict(entry, passed=True))
            return (arm, route, candidate, attempts)
    raise RouteSearchError(attempts)

class FailedWaypointCache:
    """Cache exact failed waypoint queries only while the physical scene is fixed."""

    def __init__(self, planner):
        self.planner = planner
        self.failures = {}
        self.hits = 0

    def plan(self, arm, current, point, rotation, phase):
        key = (arm, phase, np.asarray(current).tobytes(), np.asarray(point).tobytes(), np.asarray(rotation).tobytes())
        if key in self.failures:
            self.hits += 1
            raise RuntimeError('Cached identical waypoint failure: ' + self.failures[key])
        try:
            return self.planner(arm, current, point, rotation, phase)
        except RuntimeError as exc:
            self.failures[key] = str(exc)
            raise
